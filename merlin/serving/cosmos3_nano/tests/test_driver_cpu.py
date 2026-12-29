"""CPU checks of the rank-0 driver: the tensor broadcast over gloo, and which gen calls carry the mRoPE tables."""

from __future__ import annotations

import socket

import pytest

torch = pytest.importorskip("torch")

from merlin.serving.cosmos3_nano.model.config import Cosmos3Config  # noqa: E402
from merlin.serving.cosmos3_nano.neuron import driver as D  # noqa: E402
from merlin.serving.cosmos3_nano.tests.test_reference_cpu import _rand_sd  # noqa: E402


def _args():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 8, generator=g)
    return ("u0", x.bfloat16(), x.t(), x[::2], torch.tensor(3), torch.zeros(0, 4), torch.arange(5) > 2, None, 7)


class _Echo:
    def __init__(self):
        self.got = []

    def op(self, *a):
        self.got.append(a)


def _rank(rank, port, q):
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    e = _Echo()
    if rank == 0:
        drv = D.Driver(e, 2)
        drv.call("op", *_args())
        drv.call("op", "second")
        drv.stop()
    else:
        D.follow(e)
        want = [_args(), ("second",)]
        ok = len(e.got) == 2 and all(
            len(a) == len(b) and all(
                (torch.is_tensor(v) and u.dtype == v.dtype and u.shape == v.shape and torch.equal(u, v))
                if torch.is_tensor(u) else u == v for u, v in zip(a, b)) for a, b in zip(want, e.got))
        q.put(ok)
    dist.destroy_process_group()


def test_broadcast_round_trip():
    import multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_rank, args=(r, port, q)) for r in range(2)]
    for p in ps:
        p.start()
    try:
        assert q.get(timeout=120)
    finally:
        for p in ps:
            p.join(timeout=30)
            p.terminate()


def test_rope_tables_are_sent_once_per_handle_and_again_when_they_change():
    class Eng:
        def __init__(self):
            self.sent = []

        def gen(self, handle, x, cos, sin):
            self.sent.append((handle, cos is not None))

    e = Eng()
    b = D.DeviceBackbone(D.Driver(e, 1))
    x, c, s = torch.zeros(4, 8), torch.randn(4, 2), torch.randn(4, 2)
    b.gen(x, c, s, "u0")
    b.gen(x, c.clone(), s.clone(), "u0")  # equal values, other tensors: held
    b.gen(x, c, s, "u1")
    b.gen(x, c + 1, s, "u0")
    b.gen(x, c + 1, s, "u0")
    assert e.sent == [("u0", True), ("u0", False), ("u1", True), ("u0", True), ("u0", False)]


def test_time_embed_of_repeated_timesteps():
    from merlin.serving.cosmos3_nano.model.reference import Cosmos3Omni

    cfg = Cosmos3Config.tiny()
    m = Cosmos3Omni.from_state_dict(cfg, _rand_sd(cfg, 0), torch.float32)
    t = torch.tensor([700.0, 700.0, 3.0, 700.0, 0.0])
    out = m.time_embed(t)
    each = torch.cat([m.time_embed(v[None]) for v in t])
    assert out.shape == each.shape and torch.allclose(out, each, rtol=1e-5, atol=1e-6)
    assert torch.equal(out[0], out[1]) and torch.equal(out[0], out[3])
