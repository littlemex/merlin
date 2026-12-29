"""Rank-0 control plane for ``TPEngine``: broadcast a command, every rank runs it, rank 0 keeps the result.

``DeviceBackbone`` gives ``model.reference.Cosmos3Omni`` the device backbone (same und/gen contract as
``RefBackbone``), so the host-side packing, heads and the diffusers pipeline stay unchanged.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.distributed as dist

from .engine import GEN_ATTN_NKI, KV_SLOTS


def _send(op: str, args: tuple) -> None:
    """Broadcast a command: a small pickled header, then each tensor as raw bytes. Pickling the tensors themselves
    copies them several times per rank (a 93-frame gen call carries ~80 MB of hidden states and mRoPE tables)."""
    head = [("t", tuple(a.shape), a.dtype) if torch.is_tensor(a) else ("o", a) for a in args]
    dist.broadcast_object_list([(op, head)], src=0)
    for a in args:
        if torch.is_tensor(a) and a.numel():
            dist.broadcast(a.detach().contiguous().reshape(-1).view(torch.uint8), src=0)


def _recv() -> tuple[str, tuple]:
    box = [None]
    dist.broadcast_object_list(box, src=0)
    op, head = box[0]
    args = []
    for h in head:
        if h[0] == "o":
            args.append(h[1])
            continue
        t = torch.empty(h[1], dtype=h[2])
        if t.numel():
            dist.broadcast(t.view(-1).view(torch.uint8), src=0)
        args.append(t)
    return op, tuple(args)


class Driver:
    def __init__(self, engine, world: int):
        self.engine, self.world = engine, world

    def call(self, op: str, *args):
        if self.world > 1:
            _send(op, args)
        return getattr(self.engine, op)(*args)

    def stop(self):
        if self.world > 1:
            _send("stop", ())


def follow(engine) -> None:
    """Ranks 1..: run rank 0's commands until it says stop."""
    while True:
        op, args = _recv()
        if op == "stop":
            return
        getattr(engine, op)(*args)


class DeviceBackbone:
    def __init__(self, driver: Driver):
        self.d = driver
        self.n = 0
        self.device_heads = GEN_ATTN_NKI  # the final norm and proj_out of vision-only calls run in the engine
        self.rope: OrderedDict[str, tuple] = OrderedDict()  # handle -> (cos, sin) the engine already holds

    def und(self, x, cos, sin, past=None):
        assert past is None
        handle = f"u{self.n}"
        self.n += 1
        self.d.call("und", handle, x, cos, sin)
        return None, handle

    def gen_pred(self, x, cos, sin, kv) -> torch.Tensor:
        """``gen``, then the final norm and proj_out on the device. -> [N, C] vision prediction rows (host, BF16)."""
        self.gen(x, cos, sin, kv, head=True)
        pred, self.d.engine.pred = self.d.engine.pred, None
        return pred.cpu()[:x.shape[0]]

    def gen(self, x, cos, sin, kv, key_mask=None, head=False):
        assert key_mask is None
        opt = (True,) if head else ()
        # The mRoPE tables of a request are the same in every denoising step: send them once per prompt handle.
        held = self.rope.get(kv)
        if held is not None and torch.equal(held[0], cos) and torch.equal(held[1], sin):
            self.rope.move_to_end(kv)  # same LRU order as the engine's und K/V
            return self.d.call("gen", kv, x, None, None, *opt)
        self.rope.pop(kv, None)
        out = self.d.call("gen", kv, x, cos, sin, *opt)
        self.rope[kv] = (cos.clone(), sin.clone())  # only once the engine holds them
        while len(self.rope) > KV_SLOTS:
            self.rope.popitem(last=False)
        return out


@torch.no_grad()
def greedy(driver: Driver, model, ids: list[int], n: int, ctx: int = 1024, force: list[int] | None = None,
           eos: tuple[int, ...] = (), times: list | None = None):
    """Greedy (or teacher-forced with ``force``) decoding on the device. -> (tokens, per-step logits [n, V]).
    ``times``: appended with the prefill wall time, then each decode step's (seconds)."""
    import time

    x = model.heads.embed[torch.tensor(ids)]
    cos, sin = model.rope(torch.arange(len(ids)))
    t = time.perf_counter()
    lg = driver.call("ar_prefill", x, cos, sin, ctx)
    if times is not None:
        times.append(time.perf_counter() - t)
    toks, logits = [], [lg]
    for i in range(n):
        tok = int(lg.argmax()) if force is None else force[i]
        toks.append(int(lg.argmax()))
        if i == n - 1 or (force is None and tok in eos):
            break
        p = len(ids) + i
        cos, sin = model.rope(torch.tensor([p]))
        t = time.perf_counter()
        lg = driver.call("ar_decode", model.heads.embed[torch.tensor([tok])], cos, sin, p)
        if times is not None:
            times.append(time.perf_counter() - t)
        logits.append(lg)
    return toks, torch.stack(logits)
