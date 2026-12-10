# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-token CKDA recurrence for speculative decoding (oellm_ambitious).

The verify step of speculative decoding feeds ``1 + k`` tokens per request (the
last accepted token plus ``k`` drafts) through every layer at once. The CKDA
layer then needs, per request and per token ``t``, the recurrent state after
``t`` so that the next step can resume from whichever prefix the rejection
sampler accepted. vLLM's GDN metadata gives every request ``1 + k`` state slots
(``spec_state_indices_tensor`` ``[N, 1 + k]``) and the number of tokens accepted
in the previous step (``num_accepted_tokens``): the step reads its initial state
from slot ``num_accepted_tokens - 1`` and writes the state after token ``t`` into
slot ``t`` (the convention of vLLM's GDN / KDA spec kernels).

CKDA's decay is signed (``alpha = sign * exp(g)``). The FLA kernels run the
unsigned recurrence in a gauge frame: with ``P_t = prod_{u <= t} sign_u`` (``P``
reset to 1 at the step's start, where the stored state is in the true frame),
``q_t, k_t -> P_t q_t, P_t k_t`` and the true state is ``S_t = Diag(P_t) S~_t``
on the K axis. Every stored state here is converted back to the true frame, so
any slot can start the next step. The products are exact (+-1), so every
token's arithmetic is the one of FLA's one-token ``sign_decode`` kernel: the
outputs and states equal a token-by-token decode bit for bit.

This is a copy of FLA's ``fused_recurrent_kda_fwd_kernel`` (spec-decoding
branch) with the running sign product added; it stays here so the vLLM fork owns
its decode kernels.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["N"])
def _ckda_spec_kernel(
    q,
    k,
    v,
    g,
    beta,
    sign,
    o,
    state,
    cu_seqlens,
    state_indices,
    num_accepted,
    scale: tl.constexpr,
    N,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_state: tl.constexpr,
    stride_idx_seq: tl.constexpr,
    HAS_SIGN: tl.constexpr,
    ALLOW_NEG_EIGVAL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v = pid % NV
    i_nh = pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    if T == 0:
        return
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]  # the state is V-first: [V, K]
    # the initial state: the slot of the last accepted token
    i_a = tl.load(num_accepted + i_n).to(tl.int64) - 1
    slot0 = tl.load(state_indices + i_n * stride_idx_seq + i_a).to(tl.int64)
    p_h = state + slot0 * stride_state + i_h * K * V + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)
    b_p = tl.full([BK], 1.0, dtype=tl.float32)

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_g = g + (bos * H + i_h) * K + o_k
    p_s = sign + (bos * H + i_h) * K + o_k
    p_v = v + (bos * H + i_h) * V + o_v
    p_o = o + (bos * H + i_h) * V + o_v
    p_b = beta + bos * H + i_h
    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        if HAS_SIGN:
            b_p = b_p * tl.load(p_s, mask=mask_k, other=1).to(tl.float32)
            b_q = b_q * b_p
            b_k = b_k * b_p
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(p_g, mask=mask_k, other=0).to(tl.float32)
        b_h *= tl.exp(b_g[None, :])
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_beta = tl.sigmoid(tl.load(p_b).to(tl.float32))
        if ALLOW_NEG_EIGVAL:
            b_beta = b_beta * 2
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
        # the state after token t, in the true frame, into slot t
        slot = tl.load(state_indices + i_n * stride_idx_seq + i_t).to(tl.int64)
        p_ht = (
            state + slot * stride_state + i_h * K * V + o_v[:, None] * K + o_k[None, :]
        )
        if HAS_SIGN:
            b_hs = b_h * b_p[None, :]
            tl.store(p_ht, b_hs.to(p_ht.dtype.element_ty), mask=mask_h)
        else:
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        p_q += H * K
        p_k += H * K
        p_g += H * K
        p_s += H * K
        p_v += H * V
        p_o += H * V
        p_b += H


def ckda_spec_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    sign: torch.Tensor | None,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    scale: float,
    allow_neg_eigval: bool,
) -> torch.Tensor:
    """Speculative-decode CKDA recurrence over ragged token runs.

    ``q, k, g, sign`` ``[1, T, H, K]`` (``g`` the log-magnitude of the decay, ``sign``
    int8 +-1 or None), ``v`` ``[1, T, H, V]``, ``beta`` ``[1, T, H]`` (logits: the
    kernel applies the sigmoid, times 2 with ``allow_neg_eigval``), ``state`` the
    layer's recurrent cache ``[slots, H, V, K]`` fp32 (V-first), ``cu_seqlens``
    ``[N + 1]``, ``state_indices`` ``[N, >= max run]``, ``num_accepted`` ``[N]``.
    q and k are l2-normalised in the kernel. Returns ``o`` ``[1, T, H, V]``; ``state``
    is updated in place (slot ``t`` of each run = the state after its token ``t``).
    """
    _, T, H, K = k.shape
    V = v.shape[-1]
    assert state.dim() == 4 and state.shape[1:] == (H, V, K), (state.shape, H, V, K)
    assert state.stride(-1) == 1 and state.stride(-2) == K and state.stride(-3) == K * V
    N = cu_seqlens.numel() - 1
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    sign = sign.contiguous() if sign is not None else q  # unread without HAS_SIGN
    o = torch.empty_like(v)
    BK = triton.next_power_of_2(K)
    BV = 32
    grid = (triton.cdiv(V, BV) * N * H,)
    _ckda_spec_kernel[grid](
        q,
        k,
        v,
        g,
        beta,
        sign,
        o,
        state,
        cu_seqlens,
        state_indices,
        num_accepted,
        scale=scale,
        N=N,
        H=H,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_state=state.stride(0),
        stride_idx_seq=state_indices.stride(0),
        HAS_SIGN=sign is not q,
        ALLOW_NEG_EIGVAL=allow_neg_eigval,
        num_warps=4,
        num_stages=2,
    )
    return o
