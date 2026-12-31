"""``engine/serve.serve`` on a stub pipeline: same output as one request after another, device calls in one thread and in order, host work beside them."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from merlin.serving.cosmos3_nano.engine import serve as S  # noqa: E402


class _Shim:
    def __init__(self, log):
        self.log = log
        self.omni = lambda x, n: (log.append(("omni", n, threading.get_ident(), torch.is_grad_enabled())), x * 2 + n)[1]

    def __call__(self, x, n):
        return self.omni(x, n)


class _Pipe:
    """Keeps per-request state on itself and in its scheduler, as diffusers' pipeline does."""

    def __init__(self, log):
        def decode(z):
            log.append(("decode", int(z[1]), threading.get_ident(), torch.is_grad_enabled()))
            return SimpleNamespace(sample=z + 0.5)

        self.log, self.transformer, self.scheduler = log, _Shim(log), SimpleNamespace(i=0)
        self.vae = SimpleNamespace(decode=decode, config=SimpleNamespace())

    def prepare_latents(self, **kw):
        raise AssertionError

    def _encode_video(self, x):
        raise AssertionError

    def __call__(self, n, steps=4, bad=None):
        self.scheduler.i, self.request = 0, n
        time.sleep(0.02)
        if bad == "before":
            raise ValueError(n)
        x = torch.tensor([float(n), 0.0])
        for _ in range(steps):
            x = self.transformer(x, n)
            self.scheduler.i += 1
            if bad == "during":
                raise ValueError(n)
            assert self.request == n
        assert self.scheduler.i == steps
        y = self.vae.decode(torch.stack([x[0], torch.tensor(float(n))])).sample
        self.log.append(("host", n, threading.get_ident(), None))
        time.sleep(0.05)
        return y


def test_same_output_and_order_as_one_after_another():
    want = [_Pipe([])(n) for n in range(6)]
    log = []
    p = _Pipe(log)
    omni, decode = p.transformer.omni, p.vae.decode
    got = S.serve(p, [dict(n=n) for n in range(6)], lambda n, y: (n, y))
    assert [n for n, _ in got] == list(range(6)) and all(torch.equal(y, w) for (_, y), w in zip(got, want))
    device = [e for e in log if e[0] != "host"]
    assert [(k, n) for k, n, *_ in device] == [(k, n) for n in range(6) for k in ["omni"] * 4 + ["decode"]]
    assert {(t, g) for _, _, t, g in device} == {(threading.get_ident(), False)}
    assert p.transformer.omni is omni and p.vae.decode is decode and p.scheduler.i == 0


@pytest.mark.parametrize("bad", ["before", "during"])
def test_a_failed_request_does_not_stop_the_others(bad):
    done = []
    with pytest.raises(ValueError):
        S.serve(_Pipe([]), [dict(n=n, bad=bad if n == 1 else None) for n in range(5)], lambda n, y: done.append(n))
    assert sorted(done) == [0, 2, 3, 4]


def test_the_next_request_uses_the_device_while_the_last_one_is_finished():
    log = []

    def finish(n, y):
        time.sleep(0.05)
        log.append(("finished", n, None, None))

    S.serve(_Pipe(log), [dict(n=0), dict(n=1)], finish)
    kinds = [(k, n) for k, n, *_ in log]
    assert kinds.index(("omni", 1)) < kinds.index(("finished", 0))
