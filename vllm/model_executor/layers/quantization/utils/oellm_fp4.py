# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP4 (NVFP4 / MXFP4) weight-only routed experts of oellm_ambitious (OELLM_MOE_FP4).

The experts stay packed FP4 on the GPU (two E2M1 codes per byte, the even K element in
the low nibble) with their block scales; the fused-MoE Triton kernel (fp4_moe_kernel)
up-casts each tile to bf16 before its tensor-core dots (W4A16). The storage formats are
the standard ones; the quantizer is ours:

- nvfp4 / nvfp4m: E2M1, one E4M3 scale per 16 elements, one fp32 global scale per
  expert matrix that is a power of two, 2^ceil(log2(amax / (6 * 448))). Every
  up-cast weight is then exactly a bf16 number, so this kernel, Megatron's QAT fake
  quantization and any other NVFP4 kernel (Marlin W4A16, Blackwell native) use the
  same weights. nvfp4m picks each block scale by a least-squares search over
  NVFP4_SEARCH E4M3 codes around the amax one. 4.5 bits per weight.
- mxfp4 (OCP, 2^(floor(log2 amax) - 2)), mxfp4u (scale rounded up), mxfp4m (search
  over MXFP4_SEARCH): E2M1, one E8M0 scale per 32 elements. 4.25 bits per weight.

The quantizer runs exactly the operations of Megatron's int4_fake_quant.py (fp4_rows;
the superproject's tests/unit/quant/test_fp4_quant.py checks both bit for bit), so a
QAT trainer and these rollouts see the same expert weights.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton

FP4_FORMATS = ("nvfp4", "nvfp4m", "mxfp4", "mxfp4u", "mxfp4m")
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_E4M3_MAX = 448.0
NVFP4_SEARCH = tuple(range(-6, 3))
MXFP4_SEARCH = (-1, 0, 1)


def block_of(fmt: str) -> int:
    if fmt not in FP4_FORMATS:
        raise ValueError(
            f"OELLM_MOE_FP4: unknown format {fmt!r} (one of {FP4_FORMATS})"
        )
    return 16 if fmt.startswith("nvfp4") else 32


# ------------------------------------------------------------------------------------ q


def _e2m1_code(a: torch.Tensor) -> torch.Tensor:
    c = (a > 0.25).to(torch.uint8)
    c += a >= 0.75
    c += a > 1.25
    c += a >= 1.75
    c += a > 2.5
    c += a >= 3.5
    c += a > 5.0
    return c


def _pow2(k: torch.Tensor) -> torch.Tensor:
    return ((k.to(torch.int32).clamp(-126, 127) + 127) << 23).view(torch.float32)


def _ceil_log2(x: torch.Tensor) -> torch.Tensor:
    m, e = torch.frexp(x)
    return torch.where(m == 0.5, e - 1, e)


def nvfp4_global_scale(w: torch.Tensor) -> torch.Tensor:
    amax = w.detach().abs().amax(dim=(-2, -1)).float()
    r = amax / (6.0 * NVFP4_E4M3_MAX)
    return torch.where(
        amax > 0,
        _pow2(_ceil_log2(torch.where(amax > 0, r, torch.ones_like(r)))),
        torch.ones_like(r),
    )


def _sse_seq(d: torch.Tensor) -> torch.Tensor:
    e = d[..., 0] * d[..., 0]
    for i in range(1, d.shape[-1]):
        e = e + d[..., i] * d[..., i]
    return e


def _fp4_codes(xb: torch.Tensor, scale: torch.Tensor):
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    code = _e2m1_code(xb.abs() / safe[..., None])
    code = torch.where((scale > 0)[..., None], code, torch.zeros_like(code))
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=xb.device)
    y = lut[code.long()] * scale[..., None]
    return code, torch.where(xb < 0, -y, y)


def fp4_rows(x: torch.Tensor, fmt: str, g: torch.Tensor | None = None):
    """Rows ``x`` [R, K] (fp32) -> (codes uint8 [R, K] = sign << 3 | magnitude, scale
    bytes [R, K / block],
    fp32 block scales [R, K / block]); ``g`` [R] or scalar: nvfp4 global scale of each
    row's matrix."""
    nv = fmt in ("nvfp4", "nvfp4m")
    if not nv and fmt not in ("mxfp4", "mxfp4u", "mxfp4m"):
        raise ValueError(f"not an FP4 format: {fmt!r}")
    bs = 16 if nv else 32
    xb = x.reshape(x.shape[0], -1, bs)
    amax = xb.abs().amax(-1)
    if nv:
        g = (
            torch.as_tensor(g, dtype=torch.float32, device=x.device).reshape(-1, 1)
            if g is not None
            else torch.ones(1, 1, device=x.device)
        )
        s0 = (
            (amax / 6.0 / g)
            .clamp_(max=NVFP4_E4M3_MAX)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        steps = NVFP4_SEARCH if fmt == "nvfp4m" else (0,)
        cands = [(s0.to(torch.int16) + d).clamp_(0, 126).to(torch.uint8) for d in steps]

        def to_scale(sb):
            return sb.view(torch.float8_e4m3fn).float() * g
    else:
        nz = amax > 0
        safe = torch.where(nz, amax, torch.ones_like(amax))
        # mxfp4u: rounded up (nothing saturates); else OCP: frexp exponent - 3
        k = _ceil_log2(safe / 6.0) if fmt == "mxfp4u" else torch.frexp(safe)[1] - 3
        k = torch.where(nz, k, torch.zeros_like(k))
        steps = MXFP4_SEARCH if fmt == "mxfp4m" else (0,)
        cands = [((k + d).clamp(-126, 127) + 127).to(torch.uint8) for d in steps]

        def to_scale(sb):
            return _pow2(sb.to(torch.int32) - 127)

    sbits = scale = code = err = None
    for sb in cands:
        sc = to_scale(sb)
        cd, y = _fp4_codes(xb, sc)
        if len(cands) == 1:
            sbits, scale, code = sb, sc, cd
            break
        e = _sse_seq(y - xb)
        if err is None:
            sbits, scale, code, err = sb, sc, cd, e
            continue
        m = e < err
        sbits = torch.where(m, sb, sbits)
        scale = torch.where(m, sc, scale)
        code = torch.where(m[..., None], cd, code)
        err = torch.where(m, e, err)
    assert sbits is not None and scale is not None and code is not None
    code = code | ((xb < 0).to(torch.uint8) << 3)
    return code.reshape(x.shape), sbits, scale


@torch.no_grad()
def quantize_experts(w: torch.Tensor, fmt: str, chunk_rows: int = 1 << 15):
    """Expert matrices ``w`` [B, R, K] (any float dtype, on the GPU) -> (packed uint8
    [B, R, K / 2],
    scale bytes uint8 [B, R, K / block], global fp32 [B]; 1 for mxfp4)."""
    b, r, k = w.shape
    bs = block_of(fmt)
    if k % bs or k % 2:
        raise ValueError(f"{fmt}: K = {k} is not a multiple of {bs}")
    if fmt.startswith("nvfp4"):
        g = nvfp4_global_scale(w)
    else:
        g = torch.ones(b, dtype=torch.float32, device=w.device)
    flat = w.reshape(b * r, k)
    g_rows = g.repeat_interleave(r)
    packed = torch.empty(b * r, k // 2, dtype=torch.uint8, device=w.device)
    sbytes = torch.empty(b * r, k // bs, dtype=torch.uint8, device=w.device)
    for s in range(0, b * r, chunk_rows):
        code, sb, _ = fp4_rows(
            flat[s : s + chunk_rows].float(), fmt, g_rows[s : s + chunk_rows]
        )
        packed[s : s + chunk_rows] = code[:, 0::2] | (code[:, 1::2] << 4)
        sbytes[s : s + chunk_rows] = sb
    return packed.view(b, r, k // 2), sbytes.view(b, r, k // bs), g


def dequantize_experts(packed, sbytes, g, fmt: str, dtype=torch.bfloat16):
    """The reference up-cast of ``quantize_experts``' output ([B, R, K] in
    ``dtype``)."""
    b, r, kh = packed.shape
    bs = block_of(fmt)
    lut = torch.tensor(
        E2M1_VALUES + tuple(-v for v in E2M1_VALUES),
        dtype=torch.float32,
        device=packed.device,
    )
    code = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(b, r, 2 * kh)
    v = lut[code.long()]
    if fmt.startswith("nvfp4"):
        scale = sbytes.view(torch.float8_e4m3fn).float() * g.view(b, 1, 1)
    else:
        scale = _pow2(sbytes.to(torch.int32) - 127)
    return (v.view(b, r, -1, bs) * scale[..., None]).view(b, r, 2 * kh).to(dtype)


# ------------------------------------------------------------------------------------ s


@dataclass
class Fp4Weights:
    """One packed expert stack: q [E, N, K / 2] uint8, s [E, N, K / block] uint8, g [E]
    fp32."""

    q: torch.Tensor
    s: torch.Tensor
    g: torch.Tensor
    fmt: str

    @property
    def block(self) -> int:
        return block_of(self.fmt)

    @classmethod
    def empty(cls, e: int, n: int, k: int, fmt: str, device) -> Fp4Weights:
        bs = block_of(fmt)
        return cls(
            torch.zeros(e, n, k // 2, dtype=torch.uint8, device=device),
            torch.zeros(e, n, k // bs, dtype=torch.uint8, device=device),
            torch.ones(e, dtype=torch.float32, device=device),
            fmt,
        )

    @torch.no_grad()
    def write(self, idx: torch.Tensor | list[int], w: torch.Tensor) -> None:
        """Quantize ``w`` [len(idx), N, K] into experts ``idx`` (in place: CUDA graphs
        keep the pointers)."""
        q, s, g = quantize_experts(w.to(self.q.device), self.fmt)
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.q.device)
        self.q.index_copy_(0, idx, q)
        self.s.index_copy_(0, idx, s)
        self.g.index_copy_(0, idx, g)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.q, self.s, self.g))


def make_placeholder(shape, dtype, device) -> torch.Tensor:
    """The FusedMoE parameter of an FP4 stack: its logical [E, N, K] shape as a
    zero-stride view of K
    elements (so the fused-MoE shapes / tile configs stay those of the bf16 path); its
    data_ptr keys the
    packed weights in fused_moe._FP4_W4A16 (register_fp4_w4a16)."""
    e, n, k = shape
    return torch.zeros(k, dtype=dtype, device=device).as_strided((e, n, k), (0, 0, 1))


# ------------------------------------------------------------------------------------ T


@triton.jit
def _e2m1_to_f32(nib):
    """E2M1 nibble (int32 0..15) -> fp32 exactly: as fp16 bits (sign << 15 | code << 9)
    times 2^14."""
    bits = ((nib & 0x8) << 12) | ((nib & 0x7) << 9)
    return bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def fp4_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bs_ptr,
    g_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bse,
    stride_bsk,
    stride_bsn,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    NVFP4: tl.constexpr,
    GROUP: tl.constexpr,
):
    """fused_moe_kernel with packed FP4 B [E, N, K / 2] (even K in the low nibble) and
    its block scales
    [E, N, K / GROUP] (E4M3 x the expert's global for NVFP4, E8M0 for MXFP4): each K
    tile's codes are
    up-cast to fp32, scaled (exact: the products are bf16 numbers) and fed to two bf16
    dots, one over the
    even and one over the odd K of the A tile."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs)
    else:
        offs_token = tl.where(offs == 0, pid_m, num_valid_tokens)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:  # expert on another EP rank
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=compute_type),
            mask=c_mask,
        )
        return

    HALF: tl.constexpr = BLOCK_SIZE_K // 2
    NG: tl.constexpr = BLOCK_SIZE_K // GROUP
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_h = tl.arange(0, HALF)
    offs_g = tl.arange(0, NG)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_h[:, None] * stride_bk
        + offs_bn[None, :] * stride_bn
    )
    s_ptrs = (
        bs_ptr
        + off_experts * stride_bse
        + offs_g[:, None] * stride_bsk
        + offs_bn[None, :] * stride_bsn
    )
    if NVFP4:
        # E4M3 bits -> fp16 bits (exp + 8) times 2^8, the global (a power of two) and
        # 2^14 for the E2M1 decode
        gs = tl.load(g_ptr + off_experts) * (256.0 * 16384.0)
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        kmask_a = offs_k[None, :] < K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & kmask_a, other=0.0)
        b = tl.load(b_ptrs, mask=offs_h[:, None] < (K - k * BLOCK_SIZE_K) // 2, other=0)
        sb = tl.load(
            s_ptrs, mask=offs_g[:, None] < (K - k * BLOCK_SIZE_K) // GROUP, other=0
        ).to(tl.int32)
        if NVFP4:
            sbits = ((sb & 0x80) << 8) | ((sb & 0x7F) << 7)
            s = sbits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * gs
        else:  # E8M0 -> fp32 exponent bits, times 2^14 for the E2M1 decode
            s = (sb << 23).to(tl.float32, bitcast=True) * 16384.0
        # one scale row per GROUP / 2 packed rows
        s = tl.reshape(
            tl.broadcast_to(s[:, None, :], (NG, GROUP // 2, BLOCK_SIZE_N)),
            (HALF, BLOCK_SIZE_N),
        )
        b = b.to(tl.int32)
        lo_bits = ((b & 0x8) << 12) | ((b & 0x7) << 9)
        hi_bits = ((b & 0x80) << 8) | ((b & 0x70) << 5)
        w_lo = (
            lo_bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * s
        ).to(compute_type)
        w_hi = (
            hi_bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * s
        ).to(compute_type)
        a_even, a_odd = tl.split(tl.reshape(a, (BLOCK_SIZE_M, HALF, 2)))
        accumulator = tl.dot(a_even, w_lo, acc=accumulator)
        accumulator = tl.dot(a_odd, w_hi, acc=accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += HALF * stride_bk
        s_ptrs += NG * stride_bsk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]
    tl.store(c_ptrs, accumulator.to(compute_type), mask=c_mask)


def invoke_fp4_moe(
    A: torch.Tensor,
    w: Fp4Weights,
    C: torch.Tensor,
    topk_weights: torch.Tensor | None,
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict,
    compute_type,
) -> None:
    """The launch of ``fp4_moe_kernel`` with invoke_fused_moe_triton_kernel's arguments
    (the bf16 tile
    config; BLOCK_SIZE_K at least 32 and a multiple of the scale block)."""
    M = A.size(0)
    num_tokens = M * top_k
    N, K = w.q.size(1), 2 * w.q.size(2)
    assert A.size(1) == K, (A.shape, w.q.shape)
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(EM, A.size(0) * top_k * config["BLOCK_SIZE_M"])
    else:
        EM = num_tokens * config["BLOCK_SIZE_M"]
    cfg = {
        k: v
        for k, v in config.items()
        if k
        in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "GROUP_SIZE_M", "num_warps", "num_stages")
    }
    if os.environ.get("OELLM_FP4_TILE", "auto") == "auto":
        # the up-cast makes the kernel ALU-bound: narrower N tiles with 4 warps win at
        # every M >= 16 on H100 (fp4_moe_bench --tune, 84B shapes E=90 / 360)
        small = M <= 4
        cfg.update(
            BLOCK_SIZE_N=64,
            num_warps=8 if small else 4,
            num_stages=3 if (small or w.fmt.startswith("nvfp4")) else 4,
        )
        config = {**config, "BLOCK_SIZE_K": 128}
    bk = max(int(config.get("BLOCK_SIZE_K", 128)), 32, w.block)
    bk = (bk // w.block) * w.block
    grid = (triton.cdiv(EM, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    fp4_moe_kernel[grid](
        A,
        w.q,
        C,
        w.s,
        w.g,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        EM,
        num_tokens,
        A.stride(0),
        A.stride(1),
        w.q.stride(0),
        w.q.stride(2),
        w.q.stride(1),
        C.stride(1),
        C.stride(2),
        w.s.stride(0),
        w.s.stride(2),
        w.s.stride(1),
        naive_block_assignment=(sorted_token_ids is None),
        BLOCK_SIZE_K=bk,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        NVFP4=w.fmt.startswith("nvfp4"),
        GROUP=w.block,
        **cfg,
    )
