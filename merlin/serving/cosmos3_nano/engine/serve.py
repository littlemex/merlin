"""Requests one after another on one chip, with the host work of a clip beside the denoising of another.

A request is prompt encoding and packing (host), 35 steps and the VAE decode (device), then frames and file (host). ``serve`` runs each request in
a thread of its own, but the device belongs to one request from its first transformer call to the end of its decode, in the order of the
requests. So the next prompt is ready when the device is free, and the frames of the last clip are written while the next one is denoised.

All device calls run in the thread that calls ``serve``: the one that built the engine. The output of a request is that of ``pipe(**request)``."""

from __future__ import annotations

import copy
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import torch

from .pipeline import skip_blank_encode


class _Turns:
    """Request n owns the device from ``take(n)`` until ``leave(n)``; n = 0, 1, 2, ..."""

    def __init__(self):
        self.now, self.left, self.cond = 0, set(), threading.Condition()

    def take(self, n: int) -> None:
        with self.cond:
            self.cond.wait_for(lambda: self.now >= n)
            if self.now != n:
                raise RuntimeError(f"request {n} has already given the device back")

    def leave(self, n: int) -> None:
        with self.cond:
            self.left.add(n)
            while self.now in self.left:
                self.left.remove(self.now)
                self.now += 1
            self.cond.notify_all()


def _clone(pipe):
    """The pipeline with its own scheduler and per-call state; models and processors are shared."""
    p = copy.copy(pipe)
    p.scheduler = copy.deepcopy(pipe.scheduler)
    for k in ("prepare_latents", "_encode_video"):  # skip_blank_encode's wrappers hold the state of the original
        p.__dict__.pop(k, None)
    skip_blank_encode(p)
    return p


def serve(pipe, requests: list[dict], finish, host_threads: int = 3) -> list:
    """``finish(n, output)`` for every request, in a host thread; -> its results, in order. The first error of a request is raised at
    the end, after the others have run. No sound, no action and no host VAE: their work would sit between two device calls."""
    turns, me, jobs = _Turns(), threading.local(), queue.Queue()
    shim, vae = pipe.transformer, pipe.vae
    omni, decode = shim.omni, vae.decode

    def on_device(fn, a, k):
        turns.take(me.n)
        f = Future()
        jobs.put((f, fn, a, k))
        return f.result()

    def decode_and_leave(*a, **k):
        try:
            return on_device(decode, a, k)
        finally:
            turns.leave(me.n)

    def one(n, kw):
        me.n = n
        try:
            return finish(n, _clone(pipe)(**kw))
        finally:
            if turns.now <= n:  # an error before the decode must not stop the others
                turns.leave(n)

    shim.omni, vae.decode = lambda *a, **k: on_device(omni, a, k), decode_and_leave
    try:
        with ThreadPoolExecutor(host_threads, thread_name_prefix="request") as pool:
            done = [pool.submit(one, n, kw) for n, kw in enumerate(requests)]
            for d in done:
                d.add_done_callback(lambda _: jobs.put(None))
            left = len(done)
            while left:
                job = jobs.get()
                if job is None:
                    left -= 1
                    continue
                f, fn, a, k = job
                try:
                    with torch.no_grad():  # the pipeline's own no_grad holds in its thread only
                        f.set_result(fn(*a, **k))
                except BaseException as e:  # noqa: BLE001  it belongs to the request
                    f.set_exception(e)
    finally:
        shim.omni, vae.decode = omni, decode
    return [d.result() for d in done]
