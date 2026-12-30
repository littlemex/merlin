"""FP8 x FP8 linear layers of a token-split long gen call (q / k / v behind the input norm, and o_proj) as one NKI kernel.

``linear(xT, ln, w, s)`` -> yT [out, n] bf16:

    ln [H]:  y = (x * r * ln) @ (w * s), r = 1 / rms(x) of each token   (input RMSNorm and projection)
    ln [1]:  y = x @ (w * s)                                            (o_proj; ln is not read)

xT [H, n] bf16, feature-major like the attention kernel's queries and output, so nothing is transposed around it. w: uint8 bytes of
``pack_linear``'s FP8 weights, one scale s [out] fp32 per output channel. H is a multiple of 256, out of 128 and at least 256, n of 4.

TensorE's double_row mode contracts 256 rows per instruction if both operands are FP8; the rows of an operand must be a multiple of 16
bytes apart. Activations: per token one power-of-two scale A = 2^ceil(log2(max |x ln| / 240)), so nothing saturates
(``model/fp8.quant_rows``), and one rounding, of x * ln / A. One accumulation has no scale inside; A, r and s come in with the
single VectorE pass that empties PSUM.

Two programs, each half of the output blocks, so there are no partial sums. Tokens go in passes of 512, the widest moving side of a matmul;
the weights stream past once per pass. Largest value, norm and quantization of the next pass run behind the matmuls of the current one.

``accumulate`` is set on every matmul, and helpers and constants are nested in the entry function, for the reasons given in
gen_attn_nki.py. Trainium's e4m3 ends at 240.
"""

import nki.isa as nisa
import nki.language as nl

EPS = 1e-6  # the kernel's RMSNorm epsilon; the engine checks it against the config


def pack_linear(q):
    """q [H, out] -> [out, H], same dtype: row 128 b + p holds what partition p needs for output block b."""
    H, F = q.shape
    return q.reshape(H // 128, 128, F // 128, 128).permute(2, 1, 0, 3).reshape(F, H).contiguous()


def unpack_linear(w):
    """``pack_linear`` undone."""
    F, H = w.shape
    return w.reshape(F // 128, 128, H // 128, 128).permute(2, 1, 0, 3).reshape(H, F).contiguous()


def linear(xT, ln, w, s):
    P, TW, EPS_, FP8_MAX = 128, 512, 1e-6, 240.0
    f32, bf16, fp8, i32 = nl.float32, nl.bfloat16, nl.float8_e4m3, nl.int32
    DR = nisa.matmul_perf_mode.double_row

    def _turn(dst, src):
        """dst [128, 128] (PSUM) = src^T, bit exact."""
        nisa.nc_matmul(dst=dst, stationary=src, moving=eye, is_transpose=True, accumulate=False)

    def _prepare(t0, n):
        """(xq [128, nh, n] fp8, back [128, n] fp32, steps): x ln / A, and A (times r) on every partition, once the steps have run in order."""
        x = nl.ndarray((P, nh, n), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=xT.ap(pattern=[[N, P], [P * N, nh], [1, n]], offset=t0))
        np_ = (n + P - 1) // P * P
        top = nl.ndarray((P, np_), dtype=bf16, buffer=nl.sbuf)
        xq = nl.ndarray((P, nh, (n + 15) // 16 * 16), dtype=fp8, buffer=nl.sbuf)
        back, inv = (nl.ndarray((P, np_), dtype=f32, buffer=nl.sbuf) for _ in range(2))
        sq = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf) if norm else None

        def look(h):
            a = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=a, op=nl.abs, data=x[:, h, :], scale=lnc[:, h:h + 1] if norm else 1.0)
            if h == 0:
                nisa.tensor_copy(dst=top[:, 0:n], src=a)
            else:
                nisa.tensor_tensor(dst=top[:, 0:n], data1=top[:, 0:n], data2=a, op=nl.maximum)
            if norm:
                b = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=b, op=nl.square, data=x[:, h, :])
                if h == 0:
                    nisa.tensor_copy(dst=sq, src=b)
                else:
                    nisa.tensor_tensor(dst=sq, data1=sq, data2=b, op=nl.add)

        def scale(c):
            """A and 1 / A of tokens c .. c + 128."""
            if n < c + P:
                nisa.memset(dst=top[:, n:c + P], value=0.0)
            t = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            _turn(t, top[:, c:c + P])
            m, v, f, g, a = (nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf) for _ in range(5))
            nisa.tensor_reduce(dst=m, op=nl.maximum, data=t, axis=1)
            nisa.tensor_scalar(dst=v, data=m, op0=nl.multiply, operand0=1.0 / FP8_MAX, op1=nl.maximum, operand1=1e-30)
            # a = 2^ceil(log2 v): v with its mantissa cleared, doubled if that is smaller
            nisa.tensor_scalar(dst=f.view(i32), data=v.view(i32), op0=nl.bitwise_and, operand0=0x7F800000)
            nisa.tensor_tensor(dst=g, data1=v, data2=f, op=nl.greater)
            nisa.scalar_tensor_tensor(dst=a, data=g, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=f)
            wide = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=wide, src=a.ap(pattern=[[1, P], [0, P]]))
            u = nl.ndarray((P, P), dtype=bf16, buffer=nl.psum)
            _turn(u, wide)
            nisa.tensor_copy(dst=back[:, c:c + P], src=u)
            nisa.reciprocal(dst=inv[:, c:c + P], data=back[:, c:c + P])

        def rms():
            t = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=t, stationary=ones, moving=sq, accumulate=False)
            r = nl.ndarray((P, n), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.rsqrt, data=t, scale=1.0 / H, bias=eps)
            nisa.tensor_tensor(dst=back[:, 0:n], data1=back[:, 0:n], data2=r, op=nl.multiply)

        def quantize(h):
            if norm:
                nisa.scalar_tensor_tensor(dst=xq[:, h, 0:n], data=x[:, h, :], op0=nl.multiply, operand0=lnc[:, h:h + 1],
                                          op1=nl.multiply, operand1=inv[:, 0:n])
            else:
                nisa.tensor_tensor(dst=xq[:, h, 0:n], data1=x[:, h, :], data2=inv[:, 0:n], op=nl.multiply)

        steps = [lambda h=h: look(h) for h in range(nh)] + [lambda c=c: scale(c) for c in range(0, n, P)]
        return xq, back, steps + ([rms] if norm else []) + [lambda h=h: quantize(h) for h in range(nh)]

    def _load(b):
        t = nl.ndarray((P, nh, P), dtype=fp8, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=w[b * P:(b + 1) * P, :])
        return t

    def _block(b, wb, xq, back, t0, n):
        """Output block b of the tokens t0 .. t0 + n."""
        y = nl.ndarray((P, n), dtype=f32, buffer=nl.psum)
        for h in range(0, nh, 2):
            nisa.nc_matmul(dst=y, stationary=wb[:, h:h + 2, :], moving=xq[:, h:h + 2, 0:n], accumulate=(h > 0), perf_mode=DR)
        out = nl.ndarray((P, n), dtype=bf16, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=out, data=y, op0=nl.multiply, operand0=sc[:, b:b + 1], op1=nl.multiply, operand1=back[:, 0:n])
        nisa.dma_copy(dst=yT[b * P:(b + 1) * P, t0:t0 + n], src=out)

    if w.dtype != fp8:
        w = w.view(fp8)  # comes as uint8: the compiler refuses torch's float8_e4m3fn beside it (NCC_EOCP001)
    H, N = xT.shape
    F = w.shape[0]
    nh, nf = H // P, F // P
    norm = ln.shape[0] == H
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    assert nprog <= 2 and H % (2 * P) == 0 and F % P == 0 and F > P and w.shape[1] == H and s.shape[0] == F, (xT.shape, w.shape, s.shape)
    yT = nl.ndarray((F, N), dtype=bf16, buffer=nl.shared_hbm)
    ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    eye = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=eye, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.equal, offset=0)
    sc = nl.ndarray((P, nf), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sc, src=s.ap(pattern=[[1, P], [P, nf]], offset=0))
    if norm:
        eps = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=eps, value=EPS_)
        ln16 = nl.ndarray((P, nh), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=ln16, src=ln.ap(pattern=[[1, P], [P, nh]], offset=0))
        lnc = nl.ndarray((P, nh), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lnc, src=ln16)
    mine = [b for b in range(nf) if b * nprog // nf == pid] if nprog == 2 else list(range(nf))
    passes = [(t0, min(TW, N - t0)) for t0 in range(0, N, TW)]
    xq, back, steps = _prepare(*passes[0])
    for step in steps:
        step()
    wb = _load(mine[0])
    for i, (t0, n) in enumerate(passes):
        last = i + 1 == len(passes)
        xq1, back1, steps = (None, None, []) if last else _prepare(*passes[i + 1])
        done = 0
        for j, b in enumerate(mine):
            nxt = mine[(j + 1) % len(mine)]
            wn = None if last and j + 1 == len(mine) else _load(nxt)
            _block(b, wb, xq, back, t0, n)
            upto = -(-len(steps) * (j + 1) // max(1, len(mine) - 1))  # all done one block before the pass ends
            while done < min(upto, len(steps)):
                steps[done]()
                done += 1
            wb = wn
        xq, back = xq1, back1
    return yT
