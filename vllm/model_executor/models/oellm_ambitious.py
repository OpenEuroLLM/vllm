# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenEuroLLM "ambitious" hybrid (Megatron HybridModel) for vLLM.

The HF export ``oellm_ambitious`` (oellm-autoexp ``oellm_autoexp/hf_export``) is the
reference: one layer per Megatron pattern symbol (``block_types``), each wrapped by
the residual read / write of mHC (``residual="mhc"``) or the Linear Depth Memory
(``residual="ldm"``):

* ``attention``: NoPE softmax attention with qk-norm, exclusive self attention (XSA)
  and the sigmoid output gate (vLLM ``Attention``, paged KV cache).
* ``ckda``: the FLA ComplexKimiDeltaAttention layer (signed gate) on the FLA
  kernels; its short-conv and recurrent states live in the mamba cache (GDN
  metadata).
* ``moe``: sigmoid router with expert-bias or quantile-balancing selection,
  clamped SwiGLU experts with the optional bounded post-activation norm, an
  ungated shared expert; experts sharded over the TP ranks.
* ``engram``: hashed n-gram tables (rows sharded over the TP ranks), the gate, the
  dilated causal conv; the last ``max(orders) - 1`` token ids and the conv window
  live in the mamba cache (short-conv metadata).

mHC and LDM are per token (no state across tokens). Optional local decode CUDA
graph islands exclude host lookups and collectives. Speculative decoding (ngram, or
any proposer) verifies 1 + k tokens per request: CKDA through the rolling conv update
and the multi-token recurrence of ``oellm_ckda_spec`` (state slots per draft token),
Engram through per-token id / conv states in the same slots. Prefix caching works
through vLLM's mamba_cache_mode "align" (the default when prefix caching is on): the
CKDA recurrent + conv states and the Engram id history + conv window are checkpointed
at block-aligned positions (block 544 on the 84B) and restored on a hit; a hit
recomputes the tokens after the last checkpoint (exact, see
docs/nucleus_hybrid_posttraining/prefix_caching.md in the autoexp repo).
"""

from __future__ import annotations

import copy
import json
import mmap
import os
import struct
from collections.abc import Callable, Iterable
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers import oellm_decode_kernels as decode_kernels
from vllm.model_executor.layers import oellm_routing_replay
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.oellm_graph import DecodeGraph
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

from .interfaces import EagleModelMixin, HasInnerState, IsHybrid, SupportsEagle3
from .utils import make_empty_intermediate_tensors_factory


def _tp() -> tuple[int, int]:
    return get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()


def _register(prefix: str, layer: nn.Module) -> None:
    ctx = get_current_vllm_config().compilation_config.static_forward_context
    if prefix in ctx:
        raise ValueError(f"Duplicate layer name: {prefix}")
    ctx[prefix] = layer


def _tp_shard_loader(param: torch.Tensor, loaded: torch.Tensor) -> None:
    """The rank's contiguous slice of a vector sharded by heads."""
    tp, rank = _tp()
    size = param.shape[0]
    param.data.copy_(loaded[rank * size : (rank + 1) * size])


def _layer_metadata(prefix: str):
    raw = get_forward_context().attn_metadata
    if raw is None:
        return None
    assert isinstance(raw, dict)
    return raw.get(prefix)


def _decode_graph_enabled():
    return (
        is_forward_context_available()
        and get_forward_context().additional_kwargs.get("oellm_decode_graph", False)
    )


# OELLM_CKDA_SPLIT=1: mixed steps run the decode tokens through the in-place recurrent
# kernel and only the prefills through the chunk kernel (default off: the decode tokens'
# rounding differs from the chunk kernel's)
_CKDA_SPLIT = os.environ.get("OELLM_CKDA_SPLIT", "0") == "1"
# prefill n-gram hashes through the Triton decode hash kernel when the decode kernels
# are on (the same integer arithmetic as _rows); OELLM_ENGRAM_HASH_PREFILL=0 keeps the
# per-order torch path, OELLM_ENGRAM_HASH_PREFILL_CHECK=1 compares both once per worker
# and logs the result
_ENGRAM_HASH_PREFILL = os.environ.get("OELLM_ENGRAM_HASH_PREFILL", "1") == "1"
_ENGRAM_HASH_PREFILL_CHECK = [
    os.environ.get("OELLM_ENGRAM_HASH_PREFILL_CHECK", "0") == "1"
]
# The CKDA prefill passes one int64 cu_seqlens object per step to all its layers, so
# FLA's identity-keyed tensor_cache (prepare_chunk_indices, offsets, ...) computes, and
# syncs, once per step instead of once per layer
_CU_LONG: list = [None, None]


def _cu_long(cu: torch.Tensor) -> torch.Tensor:
    if _CU_LONG[0] is not cu:
        _CU_LONG[0], _CU_LONG[1] = cu, cu.long()
    return _CU_LONG[1]


class OellmRMSNorm(nn.Module):
    """fp32 reductions, ``(w * x_hat).to(dtype)``; ``zero_centered``: the weight
    holds gamma - 1."""

    def __init__(self, size: int, eps: float, zero_centered: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(size) if zero_centered else torch.ones(size)
        )
        self.eps, self.zero_centered = eps, zero_centered
        self.fused = os.environ.get("OELLM_FUSION_IMPL", "reference") == "triton"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused and x.is_cuda and not torch.is_grad_enabled():
            from vllm.model_executor.layers.oellm_fusion import rms_norm

            return rms_norm(x, self.weight, self.eps, self.zero_centered)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        w = self.weight.float() + (1.0 if self.zero_centered else 0.0)
        return (w * xf).to(x.dtype)


# ----------------------------------------------------------------------- residuals
def _sinkhorn(logits: torch.Tensor, iters: int) -> torch.Tensor:
    if (
        os.environ.get("OELLM_MHC_IMPL", "reference") == "triton"
        and logits.is_cuda
        and logits.shape[-2:] == (4, 4)
        and not logits.requires_grad
    ):
        from vllm.model_executor.layers.oellm_mhc import sinkhorn4

        return sinkhorn4(logits, iters)
    x = logits.float()
    for _ in range(iters):
        x = x - torch.logsumexp(x, dim=-2, keepdim=True)
        x = x - torch.logsumexp(x, dim=-1, keepdim=True)
    return torch.exp(x)


class OellmMHC(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        n, h = config.mhc_expansion_rate, config.hidden_size
        self.n, self.iters, self.eps = n, config.mhc_sinkhorn_iters, config.mhc_eps
        self.fused = os.environ.get("OELLM_FUSION_IMPL", "reference") == "triton"
        self.phi = nn.Parameter(torch.zeros(n * h, 2 * n + n * n))
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.b_res = nn.Parameter(torch.zeros(n, n))
        self.alpha_pre = nn.Parameter(torch.zeros(1))
        self.alpha_post = nn.Parameter(torch.zeros(1))
        self.alpha_res = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def refresh_derived(self) -> bool:
        phi_t = getattr(self, "_phi_t", None)
        if phi_t is None:
            return False
        phi_t.copy_(self.phi.detach().t().to(phi_t.dtype))
        return True

    def read(self, streams: torch.Tensor):
        if (
            self.fused
            and self.n == 4
            and streams.is_cuda
            and not torch.is_grad_enabled()
        ):
            from vllm.model_executor.layers.oellm_fusion import mhc_read

            split = decode_kernels.enabled("mhc_split")
            coeffs = decode_kernels.enabled("mhc_coeffs")
            if coeffs and getattr(self, "_phi_t", None) is None:
                self._phi_t = self.phi.detach().t().to(streams.dtype).contiguous()
            return mhc_read(
                streams,
                self.phi,
                self.alpha_pre,
                self.alpha_post,
                self.alpha_res,
                self.b_pre,
                self.b_post,
                self.b_res,
                self.eps,
                self.iters,
                split=split,
                phi_t=self._phi_t if coeffs else None,
            )
        t, n, h = streams.shape
        flat = streams.reshape(t, n * h)
        r = (
            torch.linalg.vector_norm(flat, dim=-1, keepdim=True).float()
            / (n * h) ** 0.5
        )
        coeffs = torch.matmul(flat, self.phi.to(flat.dtype)).float() / r.clamp(
            min=self.eps
        )
        pre, post, res = torch.split(coeffs, [n, n, n * n], dim=-1)
        h_pre = torch.sigmoid(self.alpha_pre.float() * pre + self.b_pre.float())
        h_post = 2.0 * torch.sigmoid(
            self.alpha_post.float() * post + self.b_post.float()
        )
        h_res = _sinkhorn(
            self.alpha_res.float() * res.view(t, n, n) + self.b_res.float(), self.iters
        )
        x = (h_pre.to(streams.dtype).unsqueeze(-1) * streams).sum(dim=-2)
        return x, (h_post, h_res)

    def write_streams(
        self, streams: torch.Tensor, outs: torch.Tensor, pending
    ) -> torch.Tensor:
        """``write`` with one output per stream (``outs`` ``[t, n, h]``, Engram's
        per-stream gates):
        ``h_res @ streams + h_post_m * outs_m`` (Megatron ``_mhc_write_streams``)."""
        if len(pending) == 3:  # the side-stream Sinkhorn of a split read
            torch.cuda.current_stream().wait_event(pending[2])
        h_post, h_res = (p.to(streams.dtype) for p in pending[:2])
        mixed = (h_res.unsqueeze(-1) * streams.unsqueeze(-3)).sum(dim=-2)
        return mixed + h_post.unsqueeze(-1) * outs.to(streams.dtype)

    def write(self, streams: torch.Tensor, out: torch.Tensor, pending) -> torch.Tensor:
        if (
            self.fused
            and self.n == 4
            and streams.is_cuda
            and not torch.is_grad_enabled()
        ):
            from vllm.model_executor.layers.oellm_fusion import mhc_write

            return mhc_write(streams, out, pending)
        h_post, h_res = (p.to(streams.dtype) for p in pending)
        mixed = (h_res.unsqueeze(-1) * streams.unsqueeze(-3)).sum(dim=-2)
        return mixed + h_post.unsqueeze(-1) * out.unsqueeze(-2)


class OellmLDMNet(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        h, hid = config.hidden_size, config.ldm_hidden_dim
        self.groups, self.key_dim, self.eps = (
            config.ldm_groups,
            config.ldm_key_dim,
            config.rms_norm_eps,
        )
        self.norm_weight = nn.Parameter(torch.ones(h))
        self.w1 = nn.Linear(h, hid)
        self.address = nn.Linear(hid, self.groups * self.key_dim)
        self.gate = nn.Linear(hid, self.groups)

    def forward(self, x: torch.Tensor):
        xf = x.float()
        w1 = self.w1.weight
        xn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)).to(
            w1.dtype
        )
        hidden = F.silu(F.linear(xn, w1 * self.norm_weight.to(w1.dtype), self.w1.bias))
        shape = (*x.shape[:-1], self.groups, self.key_dim)
        address = F.normalize(
            self.address(hidden).float().view(shape), dim=-1, eps=1e-6
        )
        return address, 2.0 * torch.sigmoid(self.gate(hidden).float())


class OellmLDMWrite(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.net = OellmLDMNet(config)
        self.forget_logit = nn.Parameter(torch.zeros(config.ldm_groups))


class OellmLDMRead(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.net = OellmLDMNet(config)
        self.read_gain = nn.Parameter(torch.ones(config.ldm_groups))

    def query(self, x: torch.Tensor) -> torch.Tensor:
        q, gate = self.net(x)
        return q * (gate * self.read_gain.float()).unsqueeze(-1)


def ldm_step(write, read, x, value, memory, covariance):
    key, weight = write.net(x)
    g = key.shape[-2]
    scale = weight.clamp_min(1e-6).sqrt()
    kbar = key * scale.unsqueeze(-1)
    vbar = value.float().reshape(*value.shape[:-1], g, value.shape[-1] // g)
    vbar = vbar * scale.unsqueeze(-1)
    lam = torch.sigmoid(write.forget_logit.float()).clamp_min(1e-6)
    pk = torch.einsum("...gij,...gj->...gi", covariance, kbar)
    kappa = pk / (lam + (kbar * pk).sum(-1)).unsqueeze(-1)
    u = vbar - torch.einsum("...gkd,...gk->...gd", memory, kbar)
    kp = torch.einsum("...gi,...gij->...gj", kbar, covariance)
    memory = memory + kappa.unsqueeze(-1) * u.unsqueeze(-2)
    covariance = (covariance - kappa.unsqueeze(-1) * kp.unsqueeze(-2)) / lam[
        :, None, None
    ]
    r = torch.einsum("...gkd,...gk->...gd", memory, read.query(x))
    return r.reshape(x.shape).to(x.dtype), memory, covariance


class OellmLDMMixer(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.write_site = OellmLDMWrite(config)
        self.next_query = OellmLDMRead(config)


class OellmLDMBoundary(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.groups, self.key_dim, self.alpha = (
            config.ldm_groups,
            config.ldm_key_dim,
            config.ldm_alpha,
        )
        self.embed_write = OellmLDMWrite(config)
        self.first_query = OellmLDMRead(config)

    def enter(self, x: torch.Tensor):
        g, k = self.groups, self.key_dim
        memory = x.new_zeros((x.shape[0], g, k, x.shape[-1] // g), dtype=torch.float32)
        eye = torch.eye(k, device=x.device, dtype=torch.float32) * self.alpha
        covariance = eye.expand(x.shape[0], g, k, k)
        r, memory, covariance = ldm_step(
            self.embed_write, self.first_query, x, x, memory, covariance
        )
        return x, r, memory, covariance


# ----------------------------------------------------------------------- attention
class OellmXSAAttention(nn.Module):
    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        tp, _ = _tp()
        h, d = config.hidden_size, config.head_dim
        self.total_heads, self.total_kv = (
            config.num_attention_heads,
            config.num_key_value_heads,
        )
        assert self.total_heads % tp == 0
        self.nh = self.total_heads // tp
        self.nkv = max(1, self.total_kv // tp)
        self.d = d
        self.rep = self.nh // self.nkv
        self.xsa, self.xsa_eps = config.exclusive_self_attention, config.xsa_eps
        # recall-surgery diagnostics (default off): OELLM_ATTN_NO_XSA drops XSA,
        # OELLM_ATTN_LOGIT_SCALE multiplies the softmax scale (sharper / flatter)
        if os.environ.get("OELLM_ATTN_NO_XSA") == "1":
            self.xsa = False
        logit_scale = float(os.environ.get("OELLM_ATTN_LOGIT_SCALE", "1"))
        # OELLM_ATTN_ZERO_LAYERS: comma list of block indices whose attention output is
        # zeroed (per-layer ablation; the KV cache is still written)
        zero = os.environ.get("OELLM_ATTN_ZERO_LAYERS", "").strip()
        parts = prefix.split(".")
        idx = next((int(x) for x in reversed(parts) if x.isdigit()), -1)
        self.zero_out = bool(zero) and idx in {int(x) for x in zero.split(",")}
        self.qkv_proj = QKVParallelLinear(
            h,
            d,
            self.total_heads,
            self.total_kv,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.gate_proj = (
            ColumnParallelLinear(
                h, self.total_heads * d, bias=False, prefix=f"{prefix}.gate_proj"
            )
            if config.attention_output_gate
            else None
        )
        self.o_proj = RowParallelLinear(
            self.total_heads * d, h, bias=False, prefix=f"{prefix}.o_proj"
        )
        zcg = config.layernorm_zero_centered_gamma
        self.q_norm = (
            OellmRMSNorm(d, config.rms_norm_eps, zcg) if config.qk_layernorm else None
        )
        self.k_norm = (
            OellmRMSNorm(d, config.rms_norm_eps, zcg) if config.qk_layernorm else None
        )
        self.attn = Attention(
            self.nh,
            d,
            d**-0.5 * logit_scale,
            num_kv_heads=self.nkv,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
        )
        # a kvshare source (OellmAmbitiousModel sets keep_v): the step's values, for the
        # kvshare layers' XSA (their keys / values come from this layer's KV cache)
        self.keep_v = False
        self.last_v: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split(
            [self.nh * self.d, self.nkv * self.d, self.nkv * self.d], dim=-1
        )
        if self.keep_v:
            self.last_v = v
        if self.q_norm is not None:
            assert self.k_norm is not None
            q = self.q_norm(q.view(t, self.nh, self.d)).view(t, -1)
            k = self.k_norm(k.view(t, self.nkv, self.d)).view(t, -1)
        o = self.attn(q, k, v).view(t, self.nh, self.d)
        gate = None
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)[0].view(t, self.nh, self.d).float())
        if self.xsa:
            vf = v.view(t, self.nkv, self.d).float()
            if self.rep > 1:
                vf = vf.repeat_interleave(self.rep, dim=1)
            of = o.float()
            c = (of * vf).sum(-1, keepdim=True) / (
                vf.pow(2).sum(-1, keepdim=True) + self.xsa_eps
            )
            of = of - c * vf
            if gate is not None:
                of = of * gate
            o = of.to(x.dtype)
        elif gate is not None:
            o = (o.float() * gate).to(x.dtype)
        out, _ = self.o_proj(o.reshape(t, self.nh * self.d))
        if self.zero_out:
            out = torch.zeros_like(out)
        return out


class OellmKVShareAttention(nn.Module):
    """A ckda_branch kvshare attention past its hand-over (the export's ``kvshare``
    blocks): q (+ sigmoid output gate), q-norm and ``o_proj`` of its own; the keys /
    values are the source attention layer's (``kv_share_sources``), read from its KV
    cache (``kv_sharing_target_layer_name``: no cache of its own), XSA against the
    source's value of each token (the source's ``last_v`` of this step)."""

    def __init__(
        self, config, vllm_config: VllmConfig, prefix: str, source_prefix: str
    ) -> None:
        super().__init__()
        tp, _ = _tp()
        h, d = config.hidden_size, config.head_dim
        self.total_heads, self.total_kv = (
            config.num_attention_heads,
            config.num_key_value_heads,
        )
        assert self.total_heads % tp == 0
        self.nh = self.total_heads // tp
        self.nkv = max(1, self.total_kv // tp)
        self.d = d
        self.rep = self.nh // self.nkv
        self.xsa, self.xsa_eps = config.exclusive_self_attention, config.xsa_eps
        self.q_proj = ColumnParallelLinear(
            h, self.total_heads * d, bias=False, prefix=f"{prefix}.q_proj"
        )
        self.gate_proj = (
            ColumnParallelLinear(
                h, self.total_heads * d, bias=False, prefix=f"{prefix}.gate_proj"
            )
            if config.attention_output_gate
            else None
        )
        self.o_proj = RowParallelLinear(
            self.total_heads * d, h, bias=False, prefix=f"{prefix}.o_proj"
        )
        zcg = config.layernorm_zero_centered_gamma
        self.q_norm = (
            OellmRMSNorm(d, config.rms_norm_eps, zcg) if config.qk_layernorm else None
        )
        self.attn = Attention(
            self.nh,
            d,
            d**-0.5,
            num_kv_heads=self.nkv,
            cache_config=vllm_config.cache_config,
            prefix=f"{prefix}.attn",
            kv_sharing_target_layer_name=f"{source_prefix}.attn",
        )
        # the source OellmXSAAttention (set by the model; not a submodule)
        self._source: list[OellmXSAAttention] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        q, _ = self.q_proj(x)
        if self.q_norm is not None:
            q = self.q_norm(q.view(t, self.nh, self.d)).view(t, -1)
        o = self.attn(q, None, None).view(t, self.nh, self.d)
        gate = None
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)[0].view(t, self.nh, self.d).float())
        if self.xsa:
            v = self._source[0].last_v
            assert v is not None and v.shape[0] == t, "kvshare: the source's values"
            vf = v.view(t, self.nkv, self.d).float()
            if self.rep > 1:
                vf = vf.repeat_interleave(self.rep, dim=1)
            of = o.float()
            c = (of * vf).sum(-1, keepdim=True) / (
                vf.pow(2).sum(-1, keepdim=True) + self.xsa_eps
            )
            of = of - c * vf
            if gate is not None:
                of = of * gate
            o = of.to(x.dtype)
        elif gate is not None:
            o = (o.float() * gate).to(x.dtype)
        out, _ = self.o_proj(o.reshape(t, self.nh * self.d))
        return out


# ----------------------------------------------------------------------- CKDA
class OellmCKDA(MambaBase, nn.Module):
    """FLA ``ComplexKimiDeltaAttention`` (``fla.layers.complex_kda_layer``) on the
    FLA kernels, heads sharded over the TP ranks. Parameter names follow the FLA
    layer (``mixer.layer.*`` in the export)."""

    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        from fla.layers.complex_kda_layer import is_signed, safe_gate_ok

        kw = dict(config.fla_layer["kwargs"])
        self.tp, self.tp_rank = _tp()
        h = config.hidden_size
        self.head_dim = kw.get("head_dim", 128)
        self.num_heads = kw.get("num_heads", 16)
        self.num_v_heads = kw.get("num_v_heads") or self.num_heads
        expand_v = kw.get("expand_v", 1)
        self.head_v_dim = int(self.head_dim * expand_v)
        assert self.num_heads % self.tp == 0 and self.num_v_heads == self.num_heads, (
            "GVA / uneven head shards are not supported"
        )
        assert self.head_v_dim == self.head_dim, "expand_v != 1 is not supported"
        self.nh = self.num_heads // self.tp
        self.key_dim, self.value_dim = (
            self.num_heads * self.head_dim,
            self.num_v_heads * self.head_v_dim,
        )
        self.lk, self.lv = self.key_dim // self.tp, self.value_dim // self.tp
        self.gate = kw.get("gate", "signed_sigmoid2")
        self.signed = is_signed(self.gate)
        self.safe_gate = safe_gate_ok(self.gate)
        self.lower_bound = kw.get("lower_bound", -5.0)
        self.forget_offset = float(kw.get("forget_offset", 0.0))
        self.allow_neg_eigval = kw.get("allow_neg_eigval", False)
        # recall-surgery diagnostics (default off): OELLM_CKDA_BETA_CAP1 caps beta
        # at 1 (logits <= 0 under allow_neg_eigval), OELLM_CKDA_NO_SIGN drops the
        # signed-decay gauge (no negative / rotating eigenvalues), both from layer
        # OELLM_CKDA_DIAG_FROM_LAYER on (the first CKDA layers can stay untouched)
        parts = prefix.split(".")
        layer_no = next(
            (int(b) for a, b in zip(parts, parts[1:]) if a == "layers" and b.isdigit()),
            None,
        )
        first = int(os.environ.get("OELLM_CKDA_DIAG_FROM_LAYER", "0"))
        diag_on = layer_no is not None and layer_no >= first
        self.diag_beta_cap1 = diag_on and os.environ.get("OELLM_CKDA_BETA_CAP1") == "1"
        self.diag_no_sign = diag_on and os.environ.get("OELLM_CKDA_NO_SIGN") == "1"
        self.conv_size = kw.get("conv_size", 4)
        assert kw.get("use_short_conv", True) and not kw.get("conv_bias", False)
        drop_silu = kw.get("drop_silu", False)
        conv_silu = "" if drop_silu else kw.get("conv_silu", "qkv")
        if kw.get("drop_key_silu", False):
            conv_silu = conv_silu.replace("k", "")
        self.conv_act = {c: ("silu" if c in conv_silu else None) for c in "qkv"}
        self.xsa = kw.get("xsa", False)
        self.output_gate = kw.get("output_gate", "lowrank")

        self.q_proj = ColumnParallelLinear(
            h, self.key_dim, bias=False, prefix=f"{prefix}.q_proj"
        )
        self.k_proj = ColumnParallelLinear(
            h, self.key_dim, bias=False, prefix=f"{prefix}.k_proj"
        )
        self.v_proj = ColumnParallelLinear(
            h, self.value_dim, bias=False, prefix=f"{prefix}.v_proj"
        )
        for name, dim in (
            ("q", self.key_dim),
            ("k", self.key_dim),
            ("v", self.value_dim),
        ):
            conv = ColumnParallelLinear(
                self.conv_size, dim, bias=False, prefix=f"{prefix}.{name}_conv1d"
            )
            conv.weight.data = conv.weight.data.unsqueeze(1)  # [dim, 1, K] as nn.Conv1d
            setattr(self, f"{name}_conv1d", conv)
        self.f_proj0 = ReplicatedLinear(
            h, self.head_v_dim, bias=False, prefix=f"{prefix}.f_proj.0"
        )
        self.f_proj1 = ColumnParallelLinear(
            self.head_v_dim,
            self.num_v_heads * self.head_dim,
            bias=False,
            prefix=f"{prefix}.f_proj.1",
        )
        self.b_proj = ColumnParallelLinear(
            h,
            self.num_v_heads,
            bias=kw.get("beta_init_style", "standard") == "spread",
            prefix=f"{prefix}.b_proj",
        )
        self.A_log = nn.Parameter(torch.zeros(self.nh, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.zeros(self.nh * self.head_dim, dtype=torch.float32)
        )
        self.A_log.weight_loader = _tp_shard_loader
        self.dt_bias.weight_loader = _tp_shard_loader
        if self.output_gate == "lowrank":
            self.g_proj0 = ReplicatedLinear(
                h, self.head_v_dim, bias=False, prefix=f"{prefix}.g_proj.0"
            )
            self.g_proj1 = ColumnParallelLinear(
                self.head_v_dim, self.value_dim, bias=True, prefix=f"{prefix}.g_proj.1"
            )
        else:
            self.g_proj = ColumnParallelLinear(
                h, self.value_dim, bias=True, prefix=f"{prefix}.g_proj"
            )
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_v_dim))
        self.o_norm_eps = kw.get("norm_eps", 1e-5)
        self.o_proj = RowParallelLinear(
            self.value_dim, h, bias=False, prefix=f"{prefix}.o_proj"
        )

        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.num_spec = vllm_config.num_speculative_tokens
        self.prefix = prefix
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        _register(prefix, self)

    # -- mamba state
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self):
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype, "float32"
        )

    def get_state_shape(self):
        # speculative decoding: the conv window keeps num_spec more columns (vLLM's
        # rolling spec layout, causal_conv1d_update num_accepted_tokens); the
        # recurrent state gets 1 + num_spec slots per request (MambaSpec blocks)
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    # -- forward
    def _gate_out(self, x: torch.Tensor) -> torch.Tensor:
        if self.output_gate == "lowrank":
            return self.g_proj1(self.g_proj0(x)[0])[0]
        return self.g_proj(x)[0]

    def _in_proj(self, x: torch.Tensor):
        """q, k, v, f_proj.0, b, g_proj.0 (lowrank output gate) as one GEMM: the six
        weights become views of one [sum, h] weight (OELLM_DECODE_KERNELS=triton)."""
        mods = [self.q_proj, self.k_proj, self.v_proj, self.f_proj0, self.b_proj]
        if self.output_gate == "lowrank":
            mods.append(self.g_proj0)
        if getattr(self, "_in_w", None) is None:
            ws = [m.weight.data for m in mods]
            merged = torch.cat(ws)
            a = 0
            for m, w in zip(mods, ws):
                m.weight.data = merged[a : a + w.shape[0]]
                a += w.shape[0]
            self._in_w = merged
            self._in_split = [w.shape[0] for w in ws]
        parts = list(F.linear(x, self._in_w).split(self._in_split, dim=-1))
        if self.b_proj.bias is not None:
            parts[4] = parts[4] + self.b_proj.bias
        if self.output_gate == "lowrank":
            gate_out = self.g_proj1(parts[5])[0]
        else:
            gate_out = self.g_proj(x)[0]
        return (
            parts[0],
            parts[1],
            parts[2],
            self.f_proj1(parts[3])[0],
            parts[4],
            gate_out,
        )

    def _o_norm(self, o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if decode_kernels.enabled("o_norm") and o.is_cuda:
            return decode_kernels.rms_gate(o, gate, self.o_norm_weight, self.o_norm_eps)
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.o_norm_eps)
        return (of * self.o_norm_weight.float() * torch.sigmoid(gate.float())).to(
            o.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from fla.layers.complex_kda_layer import compute_gate
        from fla.ops.kda import chunk_kda, fused_recurrent_kda

        t = x.shape[0]
        m = _layer_metadata(self.prefix)
        if decode_kernels.enabled("ckda_proj") and x.is_cuda and self.tp == 1:
            q, k, v, g, beta, gate_out = self._in_proj(x)
        else:
            q, k, v = self.q_proj(x)[0], self.k_proj(x)[0], self.v_proj(x)[0]
            g = self.f_proj1(self.f_proj0(x)[0])[0]
            beta = self.b_proj(x)[0]
            gate_out = self._gate_out(x)
        if m is None:  # profile run
            o = v.view(t, self.nh, self.head_v_dim)
            return self.o_proj(self._o_norm(o, gate_out.view_as(o)).reshape(t, -1))[0]

        n = m.num_actual_tokens
        q, k, v, g, beta, gate_out = (z[:n] for z in (q, k, v, g, beta, gate_out))
        conv_state, rec_state = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        cs = dict(zip("qkv", conv_state.split([self.lk, self.lk, self.lv], dim=-2)))
        if m.spec_sequence_masks is not None:
            return self._forward_spec(
                q, k, v, g, beta, gate_out, m, conv_state, rec_state, n, t
            )
        idx = m.non_spec_state_indices_tensor
        prefill = m.num_prefills > 0
        outs = []
        for name, z in (("q", q), ("k", k), ("v", v)):
            w = getattr(self, f"{name}_conv1d").weight
            w = w.view(w.size(0), w.size(2))
            if prefill:
                z = causal_conv1d_fn(
                    z.transpose(0, 1),
                    w,
                    None,
                    conv_states=cs[name],
                    query_start_loc=m.non_spec_query_start_loc,
                    cache_indices=idx,
                    has_initial_state=m.has_initial_state,
                    activation=self.conv_act[name],
                    metadata=m,
                ).transpose(0, 1)
            else:
                z = causal_conv1d_update(
                    z.contiguous(),
                    cs[name],
                    w,
                    None,
                    activation=self.conv_act[name],
                    conv_state_indices=idx[:n],
                )
            outs.append(z)
        q, k, v = (z.reshape(1, n, self.nh, -1) for z in outs)
        g = g.reshape(1, n, self.nh, self.head_dim)
        beta = beta.reshape(1, n, self.nh)
        sign, g = compute_gate(self.gate, g, self.A_log, self.dt_bias, self.lower_bound)
        if self.diag_beta_cap1 and self.allow_neg_eigval:
            beta = beta.clamp_max(0.0)  # 2 sigmoid(b) <= 1
        if self.diag_no_sign:
            sign = None
        if self.forget_offset:
            g = g - self.forget_offset
            if self.safe_gate:
                g = g.clamp_min(self.lower_bound)

        if not prefill and decode_kernels.enabled("ckda_inplace") and x.is_cuda:
            # decode: the state read / written in place by slot, the sign gauge in the
            # kernel (FLA fused_recurrent_kda_fwd sign_decode; bit-exact to the
            # reference path below)
            from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

            # the kernel indexes its inputs as contiguous (the public FLA op's
            # input_guard does this; beta / g can be strided slices of merged GEMMs)
            o, _ = fused_recurrent_kda_fwd(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=beta.contiguous(),
                scale=self.head_dim**-0.5,
                initial_state=rec_state,
                inplace_final_state=True,
                state_v_first=True,
                cu_seqlens=self._decode_cu(n, x.device),
                ssm_state_indices=idx[:n],
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                sign_decode=None if sign is None else sign.contiguous(),
            )
            return self._finish(o, v, gate_out, n, t)
        if (
            prefill
            and _CKDA_SPLIT
            and m.num_decodes > 0
            and decode_kernels.enabled("ckda_inplace")
            and x.is_cuda
        ):
            # mixed step: the decode tokens (the front slice, as the GDN metadata orders
            # them) run the in-place recurrent decode kernel by state slot, and only the
            # prefill sequences go through the chunk kernel, so only their states are
            # gathered and written back
            from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

            nd = m.num_decode_tokens
            o_d, _ = fused_recurrent_kda_fwd(
                q=q[:, :nd].contiguous(),
                k=k[:, :nd].contiguous(),
                v=v[:, :nd].contiguous(),
                g=g[:, :nd].contiguous(),
                beta=beta[:, :nd].contiguous(),
                scale=self.head_dim**-0.5,
                initial_state=rec_state,
                inplace_final_state=True,
                state_v_first=True,
                cu_seqlens=self._decode_cu(nd, x.device),
                ssm_state_indices=idx[:nd],
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                sign_decode=None if sign is None else sign[:, :nd].contiguous(),
            )
            pidx = m.prefill_state_indices
            init = rec_state[pidx]
            keep = m.prefill_has_initial_state.view(-1, *([1] * (init.dim() - 1)))
            init = torch.where(keep, init, torch.zeros_like(init))
            o_p, final = chunk_kda(
                q=q[:, nd:],
                k=k[:, nd:],
                v=v[:, nd:],
                g=g[:, nd:],
                beta=beta[:, nd:],
                sign=None if sign is None else sign[:, nd:],
                scale=self.head_dim**-0.5,
                initial_state=init,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                state_v_first=True,
                cu_seqlens=_cu_long(m.prefill_query_start_loc),
                safe_gate=self.safe_gate,
            )
            rec_state[pidx[: final.shape[0]]] = final.to(rec_state.dtype)
            o = torch.cat([o_d, o_p], dim=1)
            return self._finish(o, v, gate_out, n, t)
        if prefill:
            cu = m.non_spec_query_start_loc
            init = rec_state[idx]
            # torch.where instead of a boolean-mask write (index_put needs nonzero(): a
            # host sync)
            keep = m.has_initial_state.view(-1, *([1] * (init.dim() - 1)))
            init = torch.where(keep, init, torch.zeros_like(init))
        else:
            cu = torch.arange(n + 1, device=x.device, dtype=torch.int32)
            init = rec_state[idx[:n]].clone()
        kernel = chunk_kda if prefill else fused_recurrent_kda
        extra = {"safe_gate": self.safe_gate} if prefill else {}
        o, final = kernel(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            sign=sign,
            scale=self.head_dim**-0.5,
            initial_state=init,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=self.allow_neg_eigval,
            lower_bound=self.lower_bound,
            state_v_first=True,
            cu_seqlens=_cu_long(cu) if prefill else cu.long(),
            **extra,
        )
        rec_state[idx[: final.shape[0]]] = final.to(rec_state.dtype)
        return self._finish(o, v, gate_out, n, t)

    def _forward_spec(self, q, k, v, g, beta, gate_out, m, conv_state, rec_state, n, t):
        """A step with speculative-decode requests (GDN metadata spec_* fields): their
        1 + k tokens run the rolling conv update (num_accepted_tokens) and the
        multi-token recurrence (oellm_ckda_spec: initial state from slot
        num_accepted - 1, the state after token i into slot i); the other requests of
        the step (prefills only: vLLM reclassifies plain decodes as prefills next to
        spec decodes) take the chunk path. Outputs are merged in token order."""
        from fla.layers.complex_kda_layer import compute_gate
        from fla.ops.kda import chunk_kda

        from vllm.model_executor.layers.oellm_ckda_spec import ckda_spec_recurrent

        if self.diag_beta_cap1 or self.diag_no_sign or self.forget_offset:
            raise NotImplementedError("speculative decoding with the CKDA diagnostics")
        cs = dict(zip("qkv", conv_state.split([self.lk, self.lk, self.lv], dim=-2)))
        g = g.reshape(1, n, self.nh, self.head_dim)
        sign, g = compute_gate(self.gate, g, self.A_log, self.dt_bias, self.lower_bound)
        beta = beta.reshape(1, n, self.nh)
        all_spec = m.num_prefills == 0 and m.num_decodes == 0
        si, ni = m.spec_token_indx, m.non_spec_token_indx

        def take(z, ix, dim=0):
            return z if all_spec else z.index_select(dim, ix)

        sidx = m.spec_state_indices_tensor
        conv_idx = sidx[:, 0]
        outs_s = []
        for name, z in (("q", q), ("k", k), ("v", v)):
            w = getattr(self, f"{name}_conv1d").weight
            w = w.view(w.size(0), w.size(2))
            outs_s.append(
                causal_conv1d_update(
                    take(z, si).contiguous(),
                    cs[name],
                    w,
                    None,
                    activation=self.conv_act[name],
                    conv_state_indices=conv_idx,
                    num_accepted_tokens=m.num_accepted_tokens,
                    query_start_loc=m.spec_query_start_loc,
                    max_query_len=sidx.size(-1),
                    validate_data=False,
                )
            )
        ns = outs_s[0].shape[0]
        qs, ks, vs = (z.reshape(1, ns, self.nh, -1) for z in outs_s)
        o_s = ckda_spec_recurrent(
            qs,
            ks,
            vs,
            take(g, si, 1),
            take(beta, si, 1),
            None if sign is None else take(sign, si, 1),
            rec_state,
            m.spec_query_start_loc,
            sidx,
            m.num_accepted_tokens,
            scale=self.head_dim**-0.5,
            allow_neg_eigval=self.allow_neg_eigval,
        )
        if all_spec:
            return self._finish(o_s, vs, gate_out, n, t)

        # the prefills of the step (non-spec rows)
        idx = m.non_spec_state_indices_tensor
        cu = m.non_spec_query_start_loc
        outs_p = []
        for name, z in (("q", q), ("k", k), ("v", v)):
            w = getattr(self, f"{name}_conv1d").weight
            w = w.view(w.size(0), w.size(2))
            outs_p.append(
                causal_conv1d_fn(
                    z.index_select(0, ni).transpose(0, 1),
                    w,
                    None,
                    conv_states=cs[name],
                    query_start_loc=cu,
                    cache_indices=idx,
                    has_initial_state=m.has_initial_state,
                    activation=self.conv_act[name],
                    metadata=m,
                ).transpose(0, 1)
            )
        npf = outs_p[0].shape[0]
        qp, kp, vp = (z.reshape(1, npf, self.nh, -1) for z in outs_p)
        init = rec_state[idx]
        keep = m.has_initial_state.view(-1, *([1] * (init.dim() - 1)))
        init = torch.where(keep, init, torch.zeros_like(init))
        o_p, final = chunk_kda(
            q=qp,
            k=kp,
            v=vp,
            g=g.index_select(1, ni),
            beta=beta.index_select(1, ni),
            sign=None if sign is None else sign.index_select(1, ni),
            scale=self.head_dim**-0.5,
            initial_state=init,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=self.allow_neg_eigval,
            lower_bound=self.lower_bound,
            state_v_first=True,
            cu_seqlens=_cu_long(cu),
            safe_gate=self.safe_gate,
        )
        rec_state[idx[: final.shape[0]]] = final.to(rec_state.dtype)
        o = o_s.new_empty(1, n, self.nh, self.head_v_dim)
        o.index_copy_(1, si, o_s)
        o.index_copy_(1, ni, o_p.to(o.dtype))
        vv = vs.new_empty(1, n, self.nh, self.head_v_dim)
        vv.index_copy_(1, si, vs)
        vv.index_copy_(1, ni, vp)
        return self._finish(o, vv, gate_out, n, t)

    def _decode_cu(self, n: int, device) -> torch.Tensor:
        cache = self.__dict__.setdefault("_cu_cache", {})
        if n not in cache:
            cache[n] = torch.arange(n + 1, device=device, dtype=torch.long)
        return cache[n]

    def _finish(self, o, v, gate_out, n: int, t: int) -> torch.Tensor:
        if self.xsa:
            from fla.modules.xsa import exclusive_self_attention

            o = exclusive_self_attention(
                o.reshape(-1, *o.shape[-2:]), v.reshape(-1, *v.shape[-2:])
            ).view_as(o)
        o = self._o_norm(
            o.reshape(n, self.nh, self.head_v_dim),
            gate_out.view(n, self.nh, self.head_v_dim),
        )
        out = self.o_proj(o.reshape(n, -1))[0]
        if n < t:
            out = torch.cat([out, out.new_zeros(t - n, out.shape[-1])])
        return out


# ----------------------------------------------------------------------- KronLSTM
class OellmCkdaAttn(nn.Module):
    """An ADDITIVE ckda_branch layer (the export's ``ckda_attn`` blocks): the CKDA
    mixer (its state slot) and a parallel attention branch of the stack's kind (its
    KV cache) on the same normalised input; the output is their sum (the branch's
    weight is folded into ``attn.o_proj``)."""

    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        self.ckda = OellmCKDA(config, vllm_config, f"{prefix}.ckda")
        self.attn = OellmXSAAttention(config, vllm_config, f"{prefix}.attn")
        self.serial = bool(getattr(config, "ckda_branch_serial", False))
        self.hidden_size = config.hidden_size
        self.norm_eps = config.rms_norm_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ckda(x)
        attn_x = (
            F.layer_norm(y, (self.hidden_size,), eps=self.norm_eps)
            if self.serial
            else x
        )
        return y + self.attn(attn_x)


class OellmCkdaKVShare(nn.Module):
    """An ADDITIVE kvshare ckda_branch layer (the export's ``ckda_kvshare`` blocks):
    the CKDA mixer (its state slot) and a kvshare attention branch -- q (+ output
    gate) / q-norm / ``o_proj`` of its own over the source attention layer's keys /
    values (``kv_share_sources``; no KV cache of its own) -- on the same normalised
    input; the output is their sum (the branch's weight is folded into
    ``attn.o_proj``)."""

    def __init__(
        self, config, vllm_config: VllmConfig, prefix: str, source_prefix: str
    ) -> None:
        super().__init__()
        self.ckda = OellmCKDA(config, vllm_config, f"{prefix}.ckda")
        self.attn = OellmKVShareAttention(
            config, vllm_config, f"{prefix}.attn", source_prefix
        )
        self.serial = bool(getattr(config, "ckda_branch_serial", False))
        self.hidden_size = config.hidden_size
        self.norm_eps = config.rms_norm_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ckda(x)
        attn_x = (
            F.layer_norm(y, (self.hidden_size,), eps=self.norm_eps)
            if self.serial
            else x
        )
        return y + self.attn(attn_x)


class OellmKronLSTM(MambaBase, nn.Module):
    """FLA ``KronLSTM`` (``fla.layers.kronlstm``) on the FLA kernels: a ckda_branch
    KronLSTM past its hand-over (Megatron megatron/core/ssm/ckda_branch.py; the HF
    export's ``kronlstm`` blocks), heads sharded over the TP ranks. Same state slots
    as the CKDA layers (state [H, K, V] fp32 with K = V, conv state over q | k | v);
    the export's ``qkv_proj`` / ``qkv_conv1d`` load into q / k / v.

    One step: y = k^T Diag(f) S v, the write s (c - beta y) with decouple_erase
    (s = 2 under allow_neg_eigval), S' = Diag(f) S + u k v^T, o = scale q^T S';
    q, k (and v with normalize_v) L2-normalized per head, the signed gate's sign
    as a gauge on q / k (the kernels return the un-gauged state, so the cached
    state continues exactly across calls)."""

    def __init__(self, config, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        from fla.layers.complex_kda_layer import is_signed

        kw = dict(config.fla_layer_kronlstm["kwargs"])
        unsupported = [k for k in ("forget_angle", "erase_angle") if kw.get(k)]
        if unsupported:
            raise NotImplementedError(f"KronLSTM {unsupported} is not ported")
        if kw.get("decay_gate", "vector") != "vector":
            raise NotImplementedError("KronLSTM decay_gate='scalar' is not ported")
        self.tp, self.tp_rank = _tp()
        h = config.hidden_size
        self.head_dim = kw.get("k_head_dim", 128)
        self.head_v_dim = kw.get("v_head_dim", self.head_dim)
        self.num_heads = kw.get("num_k_heads", 16)
        assert kw.get("num_v_heads", self.num_heads) == self.num_heads
        assert self.num_heads % self.tp == 0 and self.head_v_dim == self.head_dim
        ckda = (
            dict(config.fla_layer["kwargs"])
            if getattr(config, "fla_layer", None)
            else {}
        )
        # the shared mamba state slots are shaped from the CKDA layers' kwargs
        assert (
            ckda.get("num_heads", self.num_heads),
            ckda.get("head_dim", self.head_dim),
            ckda.get("conv_size", 4),
        ) == (self.num_heads, self.head_dim, kw.get("conv_size", 4)), (
            "KronLSTM and CKDA layers must share the state shape"
        )
        self.nh = self.num_heads // self.tp
        self.key_dim = self.value_dim = self.num_heads * self.head_dim
        self.lk = self.lv = self.key_dim // self.tp
        self.gate = kw.get("gate", "softplus")
        self.signed = is_signed(self.gate)
        self.lower_bound = kw.get("lower_bound", -5.0)
        self.forget_offset = float(kw.get("forget_offset", 0.0))
        self.allow_neg_eigval = bool(kw.get("allow_neg_eigval", False)) and kw.get(
            "use_beta", True
        )
        self.normalize_v = kw.get("normalize_v", True)
        self.use_target_gate = kw.get("use_target_gate", True)
        self.decouple_erase = kw.get("decouple_erase", True)
        self.signed_write = kw.get("signed_write", False)
        self.unit_write = (
            kw.get("unit_write", False)
            and self.allow_neg_eigval
            and self.use_target_gate
        )
        self.conv_size = kw.get("conv_size", 4)
        assert kw.get("use_short_conv", True) and not kw.get("conv_bias", False)
        act = None if kw.get("drop_silu", False) else "silu"
        self.conv_act = {c: act for c in "qkv"}
        self.output_gate = kw.get("output_gate_rank", "full")
        assert kw.get("use_output_gate", True), (
            "KronLSTM without the output gate is not ported"
        )

        self.q_proj = ColumnParallelLinear(
            h, self.key_dim, bias=False, prefix=f"{prefix}.q_proj"
        )
        self.k_proj = ColumnParallelLinear(
            h, self.key_dim, bias=False, prefix=f"{prefix}.k_proj"
        )
        self.v_proj = ColumnParallelLinear(
            h, self.value_dim, bias=False, prefix=f"{prefix}.v_proj"
        )
        for name, dim in (
            ("q", self.key_dim),
            ("k", self.key_dim),
            ("v", self.value_dim),
        ):
            conv = ColumnParallelLinear(
                self.conv_size, dim, bias=False, prefix=f"{prefix}.{name}_conv1d"
            )
            conv.weight.data = conv.weight.data.unsqueeze(1)  # [dim, 1, K] as nn.Conv1d
            setattr(self, f"{name}_conv1d", conv)
        self.b_proj = ColumnParallelLinear(
            h,
            self.num_heads,
            bias=bool(kw.get("neg_eigval_init_bias")) and self.allow_neg_eigval,
            prefix=f"{prefix}.b_proj",
        )
        if self.use_target_gate:
            self.c_proj = ColumnParallelLinear(
                h, self.num_heads, bias=self.signed_write, prefix=f"{prefix}.c_proj"
            )
        self.f_proj0 = ReplicatedLinear(
            h, self.head_v_dim, bias=False, prefix=f"{prefix}.f_proj.0"
        )
        self.f_proj1 = ColumnParallelLinear(
            self.head_v_dim, self.key_dim, bias=False, prefix=f"{prefix}.f_proj.1"
        )
        self.A_log = nn.Parameter(torch.zeros(self.nh, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.zeros(self.nh * self.head_dim, dtype=torch.float32)
        )
        self.A_log.weight_loader = _tp_shard_loader
        self.dt_bias.weight_loader = _tp_shard_loader
        if self.output_gate == "lowrank":
            self.g_proj0 = ReplicatedLinear(
                h, self.head_v_dim, bias=False, prefix=f"{prefix}.g_proj.0"
            )
            self.g_proj1 = ColumnParallelLinear(
                self.head_v_dim, self.value_dim, bias=True, prefix=f"{prefix}.g_proj.1"
            )
        else:
            self.g_proj = ColumnParallelLinear(
                h, self.value_dim, bias=True, prefix=f"{prefix}.g_proj"
            )
        self.o_norm_weight = nn.Parameter(torch.ones(self.head_v_dim))
        self.o_norm_eps = kw.get("norm_eps", 1e-5)
        self.o_proj = RowParallelLinear(
            self.value_dim, h, bias=False, prefix=f"{prefix}.o_proj"
        )

        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.prefix = prefix
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        _register(prefix, self)

    # -- mamba state (the CKDA layers' layout and size)
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_state_dtype(self):
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype, "float32"
        )

    def get_state_shape(self):
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp, self.num_heads, self.head_dim, conv_kernel_size=self.conv_size
        )

    def _gate_out(self, x: torch.Tensor) -> torch.Tensor:
        if self.output_gate == "lowrank":
            return self.g_proj1(self.g_proj0(x)[0])[0]
        return self.g_proj(x)[0]

    def _o_norm(self, o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.o_norm_eps)
        return (of * self.o_norm_weight.float() * torch.sigmoid(gate.float())).to(
            o.dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from fla.layers.complex_kda_layer import compute_gate
        from fla.ops.kronlstm import chunk_kronlstm, fused_recurrent_kronlstm

        t = x.shape[0]
        m = _layer_metadata(self.prefix)
        q, k, v = self.q_proj(x)[0], self.k_proj(x)[0], self.v_proj(x)[0]
        z = self.f_proj1(self.f_proj0(x)[0])[0]
        beta_logit = self.b_proj(x)[0]
        c_logit = self.c_proj(x)[0] if self.use_target_gate else None
        gate_out = self._gate_out(x)
        if m is None:  # profile run
            o = v.view(t, self.nh, self.head_v_dim)
            return self.o_proj(self._o_norm(o, gate_out.view_as(o)).reshape(t, -1))[0]

        n = m.num_actual_tokens
        q, k, v, z, beta_logit, gate_out = (
            y[:n] for y in (q, k, v, z, beta_logit, gate_out)
        )
        if c_logit is not None:
            c_logit = c_logit[:n]
        conv_state, rec_state = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        cs = dict(zip("qkv", conv_state.split([self.lk, self.lk, self.lv], dim=-2)))
        assert m.spec_sequence_masks is None, "KronLSTM: no speculative decoding"
        idx = m.non_spec_state_indices_tensor
        prefill = m.num_prefills > 0
        outs = []
        for name, y in (("q", q), ("k", k), ("v", v)):
            w = getattr(self, f"{name}_conv1d").weight
            w = w.view(w.size(0), w.size(2))
            if prefill:
                y = causal_conv1d_fn(
                    y.transpose(0, 1),
                    w,
                    None,
                    conv_states=cs[name],
                    query_start_loc=m.non_spec_query_start_loc,
                    cache_indices=idx,
                    has_initial_state=m.has_initial_state,
                    activation=self.conv_act[name],
                    metadata=m,
                ).transpose(0, 1)
            else:
                y = causal_conv1d_update(
                    y.contiguous(),
                    cs[name],
                    w,
                    None,
                    activation=self.conv_act[name],
                    conv_state_indices=idx[:n],
                )
            outs.append(y)
        q, k, v = (y.reshape(1, n, self.nh, -1) for y in outs)
        # as fla.layers.kronlstm: the norms back in the projection dtype, gates in fp32
        q, k = (F.normalize(y, dim=-1).to(y.dtype) for y in (q, k))
        if self.normalize_v:
            v = F.normalize(v, dim=-1).to(v.dtype)
        beta = beta_logit.reshape(1, n, self.nh).sigmoid()
        z = z.reshape(1, n, self.nh, self.head_dim)
        sign = None
        if self.gate != "softplus":
            sign, g = compute_gate(
                self.gate, z, self.A_log, self.dt_bias, self.lower_bound
            )
        else:
            g = torch.nn.functional.softplus(
                z.float() + self.dt_bias.view(self.nh, self.head_dim)
            )
            g = -self.A_log.float().exp().unsqueeze(-1) * g
        if self.forget_offset:
            g = g - self.forget_offset
        target_gate = None
        if c_logit is not None:
            target_gate = c_logit.reshape(1, n, self.nh).float().sigmoid()
            if self.signed_write:
                target_gate = 2.0 * target_gate - 1.0
            if self.unit_write:
                target_gate = target_gate * 0.5
        if prefill:
            cu = m.non_spec_query_start_loc
            init = rec_state[idx]
            # torch.where instead of a boolean-mask write (index_put needs nonzero(): a
            # host sync)
            keep = m.has_initial_state.view(-1, *([1] * (init.dim() - 1)))
            init = torch.where(keep, init, torch.zeros_like(init))
            kernel = chunk_kronlstm
        else:
            cu = torch.arange(n + 1, device=x.device, dtype=torch.int32)
            init = rec_state[idx[:n]].clone()
            kernel = fused_recurrent_kronlstm
        o, final = kernel(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=init.float(),
            output_final_state=True,
            allow_neg_eigval=self.allow_neg_eigval,
            target_gate=target_gate,
            decouple_erase=self.decouple_erase,
            cu_seqlens=cu.long(),
            sign=sign,
        )
        rec_state[idx[: final.shape[0]]] = final.to(rec_state.dtype)
        o = self._o_norm(
            o.reshape(n, self.nh, self.head_v_dim).to(x.dtype),
            gate_out.view(n, self.nh, self.head_v_dim),
        )
        out = self.o_proj(o.reshape(n, -1))[0]
        if n < t:
            out = torch.cat([out, out.new_zeros(t - n, out.shape[-1])])
        return out


# ----------------------------------------------------------------------- MoE
def _swiglu(gate, up, limit, norm=None):
    if decode_kernels.enabled("swiglu") and gate.is_cuda:
        return decode_kernels.swiglu_post_act_norm(
            gate.contiguous(), up.contiguous(), limit, norm
        )
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
    if norm is None:
        return F.silu(gate) * up
    eps, floor, smooth = norm
    act = F.silu(gate.float()) * up.float()
    ms = act.square().mean(-1, keepdim=True)
    if smooth:
        scale = torch.rsqrt(1.0 + ms / (floor * floor))
    else:
        scale = torch.rsqrt((ms + eps).clamp(min=floor * floor))
    return (act * scale).to(gate.dtype)


class _Fp8Experts:
    """Stacked fp8 expert weights [E, rows, cols] (uint8 E4M3 bytes + fp32 scales [E,
    rows, cols /
    block]), indexed like the bf16 stack: [e] / [e, a:b] dequantize that slice to
    bf16."""

    def __init__(
        self,
        q: torch.Tensor,
        scale: torch.Tensor,
        block: int,
        device: torch.device | None = None,
        experts: list[int] | None = None,
    ) -> None:
        # ``experts`` (this rank's, under EP) and ``device``: only those experts' bytes
        # and scales, moved once, so the slices dequantize on the GPU. On the CPU, one
        # expert at a time, the dequantization made most of a 13 min engine start.
        self.pos = None
        if experts is not None:
            # on the stacks' device: a refit pushes them on the GPU (NCCL)
            sel = torch.tensor(experts, dtype=torch.long, device=q.device)
            q, scale = q.index_select(0, sel), scale.index_select(0, sel)
            self.pos = {e: i for i, e in enumerate(experts)}
        if device is not None:
            q, scale = q.to(device), scale.to(device)
        self.q, self.scale, self.block = q, scale, block

    def __getitem__(self, idx) -> torch.Tensor:
        if self.pos is not None:  # global expert id -> row of the selected experts
            idx = (
                (self.pos[idx[0]], *idx[1:])
                if isinstance(idx, tuple)
                else self.pos[idx]
            )
        q = self.q[idx].view(torch.float8_e4m3fn).float()
        s = self.scale[idx].float()
        return (
            (q.view(*q.shape[:-1], -1, self.block) * s[..., None])
            .view(q.shape)
            .to(torch.bfloat16)
        )


class OellmMoE(nn.Module):
    """Sigmoid router (fp32 logits) with expert-bias (top-k on scores + bias) or
    quantile
    balancing (top-k on logits - qb_beta) selection; weights = the unbiased scores
    renormalised, times the scaling factor. Routed experts on vLLM's FusedMoE (TP / EP,
    fused
    kernels) with the SwiGLU clamp (``swiglu_limit``) and the post-activation bound
    (``post_act_norm``); ``OELLM_MOE=naive`` keeps a per-expert loop over TP-sharded
    experts.
    The ungated shared expert is replicated."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        self.tp, self.tp_rank = _tp()
        h, e, i = config.hidden_size, config.num_experts, config.moe_intermediate_size
        self.num_experts, self.inter = e, i
        self.route_graph = DecodeGraph()
        self.shared_graph = DecodeGraph()
        self.top_k, self.scaling = (
            config.num_experts_per_tok,
            config.router_scaling_factor,
        )
        self.limit = config.activation_clamp_value
        pab = (
            config.rms_norm_eps,
            config.post_act_norm_floor,
            config.post_act_norm_smooth,
        )
        self.expert_norm = pab if config.moe_expert_post_act_norm else None
        self.shared_norm = pab if config.mlp_post_act_norm else None
        self.quantile = config.router_balancing == "quantile"
        self.gate = nn.Parameter(torch.zeros(e, h))
        bias_name = "qb_beta" if self.quantile else "e_score_correction_bias"
        self.register_buffer(bias_name, torch.zeros(e, dtype=torch.float32))
        self.fp8 = config.expert_weight_dtype == "fp8"
        self.block = int(config.expert_scale_block)
        # OELLM_MOE_FP8=w8a16: the routed experts stay E4M3 on the GPU (half the bytes);
        # the Triton MoE kernel dequantizes each tile to bf16 before its dot, as the
        # loader does (bit-exact to the bf16 weights; checked at conversion)
        self.fp8_w8a16 = self.fp8 and os.environ.get("OELLM_MOE_FP8", "") == "w8a16"
        self._fp8_done = False
        # OELLM_MOE_FP8_DIRECT=1 (with w8a16): the routed expert params are E4M3 from
        # the start and the export's E4M3 bytes are copied in unchanged, so the bf16
        # stacks (twice the bytes) never exist: no bf16 peak at load, in vLLM's memory
        # profile or under the KV cache; they dequantize to the bf16 weights of the
        # default path, as _to_fp8 checks
        self.fp8_direct = (
            self.fp8_w8a16 and os.environ.get("OELLM_MOE_FP8_DIRECT", "0") == "1"
        )
        # OELLM_MOE_FP4=nvfp4|nvfp4m|mxfp4|mxfp4u|mxfp4m: the routed experts are stored
        # packed FP4 on
        # the GPU (quantization/utils/oellm_fp4.py, the quantizer of Megatron's
        # --qat-format of the same
        # name), quantized at load / refit from the export's bf16 or fp8 weights; the
        # fused-MoE kernel
        # up-casts each tile to bf16 (W4A16). Overrides the fp8 w8a16 path.
        self.fp4 = os.environ.get("OELLM_MOE_FP4", "") or None
        if self.fp4 is not None:
            self.fp8_w8a16 = self.fp8_direct = False
        self.impl = os.environ.get("OELLM_MOE", "fused")
        assert self.impl in ("fused", "naive"), self.impl
        self.local_expert_ids = None
        if self.impl == "fused":
            from vllm.model_executor.layers.fused_moe import FusedMoEFactory

            # the bound is an RMS over each expert's whole intermediate row: under plain
            # TP
            # FusedMoE splits that row over the ranks (each would bound its slice),
            # under EP
            # every rank holds whole experts
            pc = get_current_vllm_config().parallel_config
            if (
                self.expert_norm is not None
                and self.tp > 1
                and not pc.enable_expert_parallel
            ):
                raise ValueError(
                    "the post-activation bound needs whole experts per rank: run with "
                    "--enable-expert-parallel (or OELLM_MOE=naive) "
                    "under tensor parallelism"
                )

            self.experts = FusedMoEFactory(
                num_experts=e,
                top_k=self.top_k,
                hidden_size=h,
                intermediate_size=i,
                renormalize=True,
                custom_routing_function=self._route,
                scoring_func="sigmoid",
                activation="silu",
                swiglu_limit=self.limit,
                post_act_norm=self.expert_norm,
                reduce_results=True,
                prefix=f"{prefix}.experts",
            )
            if os.environ.get("OELLM_LOCAL_EXPERT_LOAD", "0") == "1":
                from vllm.model_executor.model_loader.ep_weight_filter import (
                    compute_local_expert_ids,
                )

                group = get_ep_group()
                self.local_expert_ids = compute_local_expert_ids(
                    e,
                    group.world_size,
                    group.rank_in_group,
                    pc.expert_placement_strategy,
                )
            if self.fp8_direct:
                for n, p in self.experts.named_parameters():
                    if n.endswith("w13_weight") or n.endswith("w2_weight"):
                        p.data = torch.empty(
                            p.shape, dtype=torch.float8_e4m3fn, device=p.device
                        )
            if self.fp4 is not None:
                self._init_fp4()
        else:
            assert e % self.tp == 0, f"{e} experts do not divide over {self.tp} ranks"
            self.local = e // self.tp
            self.first = self.tp_rank * self.local
            self.gate_up_proj = nn.Parameter(torch.zeros(self.local, 2 * i, h))
            self.down_proj = nn.Parameter(torch.zeros(self.local, h, i))
            for p in (self.gate_up_proj, self.down_proj):
                p.weight_loader = self._expert_loader
        si = config.shared_expert_intermediate_size
        self.shared = bool(si)
        if self.shared:
            self.shared_gate_proj = nn.Linear(h, si, bias=False)
            self.shared_up_proj = nn.Linear(h, si, bias=False)
            self.shared_down_proj = nn.Linear(si, h, bias=False)

    def _init_fp4(self) -> None:
        """Packed FP4 storage for the local experts; the FusedMoE parameters become
        placeholders."""
        from vllm.model_executor.layers.fused_moe.fused_moe import register_fp4_w4a16
        from vllm.model_executor.layers.quantization.utils.oellm_fp4 import (
            Fp4Weights,
            block_of,
            make_placeholder,
        )

        if self.impl != "fused":
            raise ValueError("OELLM_MOE_FP4 needs OELLM_MOE=fused")
        fmt = self.fp4
        assert fmt is not None
        block_of(fmt)  # validates the format
        self._fp4 = {}
        for n, p in self.experts.named_parameters():
            for name, suffix in (
                ("gate_up_proj", "w13_weight"),
                ("down_proj", "w2_weight"),
            ):
                if n.endswith(suffix):
                    e, rows, cols = p.shape
                    w = Fp4Weights.empty(e, rows, cols, fmt, p.device)
                    p.data = make_placeholder(p.shape, p.dtype, p.device)
                    register_fp4_w4a16(p.data, w)
                    self._fp4[name] = w
                    # buffers (not parameters): checkpoints / refits never name them
                    self.register_buffer(f"_fp4_{name}_q", w.q, persistent=False)
                    self.register_buffer(f"_fp4_{name}_s", w.s, persistent=False)
                    self.register_buffer(f"_fp4_{name}_g", w.g, persistent=False)
        assert set(self._fp4) == {"gate_up_proj", "down_proj"}, sorted(self._fp4)

    def _check_fp4(self) -> None:
        """The FusedMoE parameters must still be the registered placeholders (a backend
        that rebinds or copies them would silently run on zeros)."""
        from vllm.model_executor.layers.fused_moe.fused_moe import _FP4_W4A16

        for n, p in self.experts.named_parameters():
            if (n.endswith("w13_weight") or n.endswith("w2_weight")) and (
                p.data_ptr() not in _FP4_W4A16 or p.stride(0) != 0
            ):
                raise RuntimeError(
                    f"OELLM_MOE_FP4: {n} is no longer the FP4 placeholder "
                    f"(stride {p.stride()}): the MoE backend rebound it"
                )
        self._fp4_checked = True

    def _fp4_pairs(self) -> list[tuple[int, int]]:
        """(global, local) ids of this rank's experts."""
        mapping = getattr(
            self.experts, "_map_global_expert_id_to_local_expert_id", None
        )
        pairs = []
        for ex in range(self.num_experts):
            li = mapping(ex) if mapping is not None else ex
            if li is not None and li >= 0:
                pairs.append((ex, int(li)))
        return pairs

    @torch.no_grad()
    def _load_fp4(self, name: str, w) -> None:
        """Quantize this rank's experts of an export stack (bf16 tensor, or (E4M3
        bytes, scales) of an fp8
        export, dequantized on the GPU) into the packed storage, in place (load and
        refit alike), a few
        experts at a time."""
        store = self._fp4[name]
        pairs = self._fp4_pairs()
        dev = store.q.device
        if isinstance(w, tuple):  # fp8: only this rank's experts are moved to the GPU
            q8, sc8 = w
            w = _Fp8Experts(
                q8, sc8, self.block, device=dev, experts=[ex for ex, _ in pairs]
            )
        for s in range(0, len(pairs), 8):
            chunk = pairs[s : s + 8]
            stack = torch.stack([w[ex].to(dev) for ex, _ in chunk])
            store.write([li for _, li in chunk], stack)

    # -- routing (both implementations)
    def _route(self, hidden_states, gating_output, topk, renormalize):
        oellm_routing_replay.note_margin(self, gating_output, topk)  # RL routing replay
        if _decode_graph_enabled():
            return self.route_graph(
                lambda logits: self._route_impl(logits, topk), gating_output, key=topk
            )
        return self._route_impl(gating_output, topk)

    def _route_impl(self, gating_output, topk):
        if decode_kernels.enabled("route") and gating_output.is_cuda:
            bias = self.qb_beta if self.quantile else self.e_score_correction_bias
            return decode_kernels.sigmoid_topk_route(
                gating_output, bias.float(), topk, self.scaling, self.quantile
            )
        logits = gating_output.float()
        scores = torch.sigmoid(logits)
        if self.quantile:
            _, idx = torch.topk(logits - self.qb_beta.float(), topk, dim=-1)
        else:
            _, idx = torch.topk(
                scores + self.e_score_correction_bias.float(), topk, dim=-1
            )
        w = scores.gather(-1, idx)
        if topk > 1:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        return w * self.scaling, idx

    # -- weights: the export stacks [E, 2I, h] (gate | up) and [E, h, I]; with
    # expert_weight_dtype
    # fp8 as E4M3 bytes (uint8) + fp32 scales per 128 elements of a row (<name>_scale),
    # dequantized
    # here as Megatron's fsdp_fp8_param_gather does (E4M3 -> fp32, times the scale, one
    # bf16
    # rounding): the experts hold exactly the weights the run's forward used
    def load_stacked(self, name: str, w: torch.Tensor, refit: bool = False) -> None:
        if self.fp8:
            pending = self.__dict__.setdefault("_fp8_pending", {})
            pending[name] = w
            base = name.removesuffix("_scale")
            if base not in pending or base + "_scale" not in pending:
                return
            q, sc = pending.pop(base), pending.pop(base + "_scale")
            if self.fp4 is not None:
                self._load_fp4(base, (q, sc))
                return
            if refit and self._refit_fp8(base, q, sc):
                return
            if self.fp8_w8a16:  # the scales for the weight-only FP8 kernel (_to_fp8)
                self.__dict__.setdefault("_fp8_scales", {})[base] = sc
            if self.fp8_direct:
                w = q.view(torch.float8_e4m3fn)
            elif self.impl == "naive":
                w = _Fp8Experts(q, sc, self.block)
            else:  # this rank's experts, dequantized on the GPU of the FusedMoE weights
                dev = next(self.experts.parameters()).device
                local = (
                    sorted(self.local_expert_ids)
                    if self.local_expert_ids is not None
                    else None
                )
                w = _Fp8Experts(q, sc, self.block, device=dev, experts=local)
            name = base
        if self.impl == "naive":
            param = getattr(self, name)
            param.data.copy_(w[self.first : self.first + self.local])
            return
        if self.fp4 is not None:
            self._load_fp4(name, w)
            return
        params = dict(self.experts.named_parameters())
        expert_ids = (
            sorted(self.local_expert_ids)
            if self.local_expert_ids is not None
            else range(self.num_experts)
        )
        if name == "gate_up_proj":
            ((pname, param),) = [
                (n, p) for n, p in params.items() if n.endswith("w13_weight")
            ]
            for ex in expert_ids:
                param.weight_loader(
                    param, w[ex, : self.inter], pname, shard_id="w1", expert_id=ex
                )
                param.weight_loader(
                    param, w[ex, self.inter :], pname, shard_id="w3", expert_id=ex
                )
        else:
            ((pname, param),) = [
                (n, p) for n, p in params.items() if n.endswith("w2_weight")
            ]
            for ex in expert_ids:
                param.weight_loader(param, w[ex], pname, shard_id="w2", expert_id=ex)

    def _expert_loader(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        param.data.copy_(loaded[self.first : self.first + self.local])

    def _refit_fp8(self, base: str, q: torch.Tensor, sc: torch.Tensor) -> bool:
        """Refit of experts that are E4M3 on the GPU already (OELLM_MOE_FP8_DIRECT, or
        w8a16 after its first forward): the trainer's E4M3 bytes go into the expert
        storage and its scales into the registered scale tensor, both in place. False
        while the experts are still bf16 (the load path dequantizes them as at
        startup)."""
        if self.impl != "fused":
            raise ValueError("fp8 expert refit needs OELLM_MOE=fused")
        from vllm.model_executor.layers.fused_moe.fused_moe import _FP8_W8A16

        suffix = "w13_weight" if base == "gate_up_proj" else "w2_weight"
        params = dict(self.experts.named_parameters())
        ((pname, param),) = [(n, p) for n, p in params.items() if n.endswith(suffix)]
        if param.dtype != torch.float8_e4m3fn:
            return False
        ids = (
            sorted(self.local_expert_ids)
            if self.local_expert_ids is not None
            else list(range(self.num_experts))
        )
        w = q.view(torch.float8_e4m3fn)
        if base == "gate_up_proj":
            for ex in ids:
                param.weight_loader(
                    param, w[ex, : self.inter], pname, shard_id="w1", expert_id=ex
                )
                param.weight_loader(
                    param, w[ex, self.inter :], pname, shard_id="w3", expert_id=ex
                )
        else:
            for ex in ids:
                param.weight_loader(param, w[ex], pname, shard_id="w2", expert_id=ex)
        entry = _FP8_W8A16.get(param.data_ptr())
        if entry is None:
            # not registered yet (no forward since startup): _to_fp8 registers these
            self.__dict__.setdefault("_fp8_scales", {})[base] = sc
            return True
        scale, _ = entry
        new = sc[torch.tensor(ids)].to(scale.device, torch.float32)
        with torch.inference_mode():  # registered by a forward: an inference tensor
            scale.copy_(new)
        return True

    @torch.no_grad()
    def refresh_derived(self) -> bool:
        gate32 = getattr(self, "_gate_f32", None)
        if gate32 is None:
            return False
        gate32.copy_(self.gate.detach().float())
        return True

    def _to_fp8(self) -> None:
        """The loaded bf16 expert stacks -> E4M3 + the export's scales (local experts),
        accepted only if they dequantize to exactly the loaded bf16 weights."""
        from vllm.model_executor.layers.fused_moe.fused_moe import register_fp8_w8a16

        self._fp8_done = True
        scales = self.__dict__.pop("_fp8_scales", {})
        params = dict(self.experts.named_parameters())
        if self.fp8_direct:
            ids = (
                sorted(self.local_expert_ids)
                if self.local_expert_ids is not None
                else list(range(self.num_experts))
            )
            for name, suffix in (
                ("gate_up_proj", "w13_weight"),
                ("down_proj", "w2_weight"),
            ):
                ((_, param),) = [
                    (n, p) for n, p in params.items() if n.endswith(suffix)
                ]
                assert param.dtype == torch.float8_e4m3fn, param.dtype
                sc = (
                    scales[name][torch.tensor(ids)]
                    .to(param.device, torch.float32)
                    .contiguous()
                )
                register_fp8_w8a16(param.data, sc, self.block)
            return
        for name, suffix in (
            ("gate_up_proj", "w13_weight"),
            ("down_proj", "w2_weight"),
        ):
            ((_, param),) = [(n, p) for n, p in params.items() if n.endswith(suffix)]
            w = param.data
            e, rows, cols = w.shape
            ids = (
                sorted(self.local_expert_ids)
                if self.local_expert_ids is not None
                else list(range(self.num_experts))
            )
            sc = scales[name]
            if len(ids) != e or w.dtype != torch.bfloat16 or cols % self.block:
                raise ValueError(f"fp8 w8a16: unexpected expert stack {tuple(w.shape)}")
            sc = sc[torch.tensor(ids)].to(w.device, torch.float32).contiguous()
            groups = (e, rows, cols // self.block, self.block)
            q = (w.float().view(groups) / sc[..., None]).to(torch.float8_e4m3fn)
            back = (q.float() * sc[..., None]).view(w.shape).to(torch.bfloat16)
            if not torch.equal(back, w):
                raise ValueError(
                    f"fp8 w8a16: {name} does not round-trip (expert placement?)"
                )
            del back
            param.data = q.view(w.shape)
            register_fp8_w8a16(param.data, sc, self.block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        oellm_routing_replay.install(self)
        if self.fp8_w8a16 and not self._fp8_done:
            self._to_fp8()
        if self.fp4 is not None and not self.__dict__.get("_fp4_checked"):
            self._check_fp4()
        gate = self.gate
        if decode_kernels.enabled() and gate.dtype != torch.float32:
            if getattr(self, "_gate_f32", None) is None:
                self._gate_f32 = gate.detach().float()
            gate = self._gate_f32
        logits = F.linear(x.float(), gate.float())
        if self.impl == "fused":
            out = self.experts(hidden_states=x, router_logits=logits)
        else:
            out = self._naive(x, logits)
        if self.shared:
            if _decode_graph_enabled():
                shared = self.shared_graph(self._shared_forward, x)
            else:
                shared = self._shared_forward(x)
            out = out + shared
        return out

    def _shared_forward(self, x):
        return self.shared_down_proj(
            _swiglu(
                self.shared_gate_proj(x),
                self.shared_up_proj(x),
                self.limit,
                self.shared_norm,
            )
        )

    def _naive(self, x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        w, idx = self._route(x, logits, self.top_k, True)
        w = w.to(x.dtype)
        out = torch.zeros_like(x)
        local = idx - self.first
        mine = (local >= 0) & (local < self.local)
        tok, slot = torch.nonzero(mine, as_tuple=True)
        if tok.numel():
            ex = local[tok, slot]
            order = torch.argsort(ex, stable=True)
            tok, slot, ex = tok[order], slot[order], ex[order]
            counts = torch.bincount(ex, minlength=self.local).tolist()
            start = 0
            for e, c in enumerate(counts):
                if c == 0:
                    continue
                tk, sl = tok[start : start + c], slot[start : start + c]
                start += c
                gt, up = F.linear(x[tk], self.gate_up_proj[e]).chunk(2, dim=-1)
                y = F.linear(
                    _swiglu(gt, up, self.limit, self.expert_norm), self.down_proj[e]
                )
                out.index_add_(0, tk, (y * w[tk, sl, None]).to(out.dtype))
        if self.tp > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out


# ----------------------------------------------------------------------- Engram
_ST_DTYPES = {
    "BF16": (np.uint16, torch.bfloat16),
    "F16": (np.uint16, torch.float16),
    "F32": (np.float32, torch.float32),
}


def _safetensors_location(model_dir: str, name: str) -> tuple[str, int, dict]:
    """(shard path, data offset, header entry) of ``name`` in an exported checkpoint."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as stream:
            fname = json.load(stream)["weight_map"][name]
    else:
        fname = "model.safetensors"
    path = os.path.join(model_dir, fname)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))[name]
    return path, 8 + n + meta["data_offsets"][0], meta


def _safetensors_memmap(model_dir: str, name: str) -> torch.Tensor:
    """A tensor of an exported checkpoint mapped from its safetensors shard
    (copy-on-write, so
    no copy is made and the page cache is shared by every process on the node)."""
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as stream:
            fname = json.load(stream)["weight_map"][name]
    else:
        fname = "model.safetensors"
    path = os.path.join(model_dir, fname)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))[name]
    np_dtype, dtype = _ST_DTYPES[meta["dtype"]]
    start, _ = meta["data_offsets"]
    arr = np.memmap(
        path, dtype=np_dtype, mode="c", offset=8 + n + start, shape=tuple(meta["shape"])
    )
    advice = os.environ.get("OELLM_ENGRAM_MADVISE", "normal")
    if advice == "random":
        arr._mmap.madvise(mmap.MADV_RANDOM)
    elif advice != "normal":
        raise ValueError(f"Unknown OELLM_ENGRAM_MADVISE: {advice}")
    return torch.from_numpy(arr).view(dtype)


class OellmEngram(MambaBase, nn.Module):
    """Megatron ``EngramLayer`` (the export's ``OellmEngramV2``). State per request:
    the depthwise conv window ``[h, (kernel - 1) * dilation]`` and the last
    ``max(orders) - 1`` shifted token ids (short-conv metadata)."""

    def __init__(
        self, config, layer_idx: int, vllm_config: VllmConfig, prefix: str
    ) -> None:
        super().__init__()
        h = config.hidden_size
        self.h = h
        self.orders = list(config.engram_ngram_orders)
        self.num_heads = config.engram_num_heads
        self.sizes = list(config.engram_table_sizes)
        self.kernel_size = config.engram_conv_kernel_size
        self.dilation = max(self.orders)
        self.pad = (self.kernel_size - 1) * self.dilation
        self.hist = max(self.orders) - 1
        self.rows_graph = DecodeGraph(max_entries=16)
        self.offsets = [0]
        for n in self.sizes[:-1]:
            self.offsets.append(self.offsets[-1] + n)
        self.hash_mult = [
            [int(a) for a in r] for r in config.engram_hash_multipliers[str(layer_idx)]
        ]
        self.use_token_map = bool(config.engram_token_map)
        if self.use_token_map:
            self.register_buffer(
                "token_map", torch.zeros(config.vocab_size, dtype=torch.long)
            )
        table_dtype = getattr(config, "engram_table_dtype", None) or "bf16"
        assert table_dtype in ("bf16", "fp32"), (
            f"engram_table_dtype {table_dtype} not supported"
        )
        self.dim = config.engram_embed_dim
        # OELLM_ENGRAM_TABLES: "mmap" (default: the export's shard mapped, rows read
        # through the
        # page cache, shared by the node's ranks), "ram" (the same, read once at load:
        # resident),
        # "gpu" (rows sharded over the TP ranks in GPU memory, an all-reduce per lookup)
        # "uva": a node-shared pinned host copy read by a GPU gather kernel (no host
        # sync: CUDA-graph capturable, see oellm_uva_table)
        self.table_mode = os.environ.get("OELLM_ENGRAM_TABLES", "mmap")
        assert self.table_mode in ("mmap", "ram", "gpu", "uva"), self.table_mode
        self.uva_table: Any = None
        self.model_dir = os.environ.get(
            "OELLM_ENGRAM_MODEL_DIR", vllm_config.model_config.model
        )
        self.lookup_mode = os.environ.get("OELLM_ENGRAM_LOOKUP", "replicated")
        if self.lookup_mode not in ("replicated", "leader"):
            raise ValueError(f"Unknown OELLM_ENGRAM_LOOKUP: {self.lookup_mode}")
        decode_impl = os.environ.get("OELLM_ENGRAM_DECODE_IMPL", "reference")
        if decode_impl not in ("reference", "batched"):
            raise ValueError(f"Unknown OELLM_ENGRAM_DECODE_IMPL: {decode_impl}")
        self.batched_decode = decode_impl == "batched"
        # speculative decoding: the decode rows (1 + k tokens each) take _spec_decode,
        # batched by construction; every request has 1 + num_spec state slots
        # (MambaSpec blocks): the step starts from slot num_accepted - 1 and writes the
        # state after its token i into slot i (the GDN convention)
        self.num_spec = vllm_config.num_speculative_tokens
        self.host_table: torch.Tensor | None = None
        if self.table_mode != "gpu":
            from vllm.model_executor.model_loader.ep_weight_filter import (
                skip_weight_name,
            )

            skip_weight_name(
                f"{prefix}.table"
            )  # mapped from the shard, never read by the loader
        if self.table_mode == "gpu":
            self.table = VocabParallelEmbedding(
                sum(self.sizes),
                self.dim,
                params_dtype=torch.float32 if table_dtype == "fp32" else None,
                prefix=f"{prefix}.table",
            )
        self.sign_hash = bool(getattr(config, "engram_sign_hash", False))
        if self.sign_hash:
            self.sign_mult = [
                [int(a) for a in r]
                for r in config.engram_sign_multipliers[str(layer_idx)]
            ]
            self.sign_size = int(config.engram_sign_table_size)
            self.register_buffer("sign_table", torch.ones(self.sign_size, self.dim))
        mem = self.dim * len(self.sizes)
        self.key_proj = nn.Linear(mem, h, bias=False)
        self.value_proj = nn.Linear(mem, h, bias=False)
        # engram_gate_query_eps: the query norm's eps (the per-stream gate trial:
        # 1e-12, scale-invariant)
        eps_q = getattr(config, "engram_gate_query_eps", None)
        eps_q = config.rms_norm_eps if eps_q is None else float(eps_q)
        self.hidden_norm = OellmRMSNorm(h, eps_q)
        self.key_norm = OellmRMSNorm(h, config.rms_norm_eps)
        self.signed_sqrt = config.engram_gate_signed_sqrt
        # engram_branch_gates: one gate per mHC stream (stream m > 0:
        # key_proj_extra.<m-1>, key_norm_extra, hidden_norm_extra), the query the
        # read / the stream / read + query_mix (stream - read); one output per stream,
        # the conv over the streams as separate channels (state [n * h, pad])
        self.branch_gates = bool(getattr(config, "engram_branch_gates", False))
        self.branch_query = getattr(config, "engram_branch_query", "read")
        self.n_gates = int(config.mhc_expansion_rate) if self.branch_gates else 1
        if self.branch_gates:
            if config.residual != "mhc":
                raise ValueError("engram_branch_gates needs the mHC residual")
            self.key_proj_extra = nn.ModuleList(
                nn.Linear(mem, h, bias=False) for _ in range(self.n_gates - 1)
            )
            self.key_norm_extra = nn.ModuleList(
                OellmRMSNorm(h, config.rms_norm_eps) for _ in range(self.n_gates - 1)
            )
            self.hidden_norm_extra = nn.ModuleList(
                OellmRMSNorm(h, eps_q) for _ in range(self.n_gates - 1)
            )
        self.gate_terms = None
        learned = self.branch_gates and self.branch_query == "learned"
        logit_scale = bool(getattr(config, "engram_gate_logit_scale", False))
        if learned or logit_scale:
            self.gate_terms = nn.Module()
            self.gate_terms.query_mix = (
                nn.Parameter(torch.zeros(self.n_gates)) if learned else None
            )
            self.gate_terms.logit_scale = (
                nn.Parameter(torch.ones(self.n_gates)) if logit_scale else None
            )
        # OELLM_ENGRAM_OUT_SCALE: multiplies the Engram layer's output (diagnostic:
        # how much the hashed n-gram path drives a behaviour; 1 = as trained)
        self.out_scale = float(os.environ.get("OELLM_ENGRAM_OUT_SCALE", "1"))
        # OELLM_ENGRAM_SCALE_LAYERS: comma list of the Engram layer indices the scale
        # applies to (default: every Engram layer)
        only = os.environ.get("OELLM_ENGRAM_SCALE_LAYERS", "").strip()
        if only and layer_idx not in {int(x) for x in only.split(",")}:
            self.out_scale = 1.0
        self.conv_norm = (
            OellmRMSNorm(h, config.rms_norm_eps) if config.engram_conv_prenorm else None
        )
        self.conv1d = nn.Conv1d(
            h, h, self.kernel_size, groups=h, bias=False, dilation=self.dilation
        )

        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.prefix = prefix
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        _register(prefix, self)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_state_dtype(self):
        return (self.model_config.dtype, torch.int64)

    def get_state_shape(self):
        return ((self.h * self.n_gates, self.pad), (self.hist,))

    def _host(self) -> torch.Tensor:
        if self.host_table is None:
            t = _safetensors_memmap(self.model_dir, f"{self.prefix}.table")
            assert t.shape == (sum(self.sizes), self.dim), (tuple(t.shape), self.prefix)
            if self.table_mode == "ram":  # read through once: the page cache holds it
                step = max(1, (1 << 28) // (self.dim * t.element_size()))
                for a in range(0, t.shape[0], step):
                    t[a : a + step].sum()
            self.host_table = t
        return self.host_table

    def _lookup(self, rows: torch.Tensor) -> torch.Tensor:
        """Table rows ``[..., L]`` -> ``[..., L, dim]``."""
        if self.table_mode == "gpu":
            return self.table(rows)
        if self.table_mode == "uva":
            if self.uva_table is None:
                from vllm.model_executor.layers.oellm_uva_table import UvaTable

                name = f"{self.prefix}.table"
                src = _safetensors_memmap(self.model_dir, name)
                path, offset, _ = _safetensors_location(self.model_dir, name)
                self.uva_table = UvaTable(
                    src, (path, offset), f"{os.path.realpath(path)}:{name}"
                )
            return self.uva_table(rows)
        group = get_tp_group()
        if self.lookup_mode == "leader" and group.world_size > 1:
            if group.rank_in_group == 0:
                result = self._lookup_host(rows)
            else:
                result = torch.empty(
                    (*rows.shape, self.dim),
                    dtype=self._host().dtype,
                    device=rows.device,
                )
            return group.broadcast(result, src=0)
        return self._lookup_host(rows)

    def _lookup_host(self, rows: torch.Tensor) -> torch.Tensor:
        uniq, inv = torch.unique(rows.flatten().cpu(), return_inverse=True)
        got = self._host()[uniq].to(rows.device, non_blocking=True)
        return got[inv.to(rows.device)].view(*rows.shape, self.dim)

    def _rows(
        self, shifted: torch.Tensor, s: int, mult, sizes, offsets
    ) -> torch.Tensor:
        p = self.hist
        history = [shifted[p - i : p - i + s] for i in range(max(self.orders))]
        out, lookup = [], 0
        for n in self.orders:
            for _ in range(self.num_heads):
                hsh = torch.zeros_like(history[0])
                for i in range(n):
                    hsh = hsh ^ (history[i] * mult[lookup][i])
                out.append(torch.remainder(hsh, sizes[lookup]) + offsets[lookup])
                lookup += 1
        return torch.stack(out, dim=-1)

    def _seq_rows(self, ids: torch.Tensor, id_state: torch.Tensor):
        """Ids [s] (one request), id_state [hist] -> (rows [s, L], sign rows, new id
        state)."""
        shifted = torch.cat([id_state, ids.long() + 1])
        s = ids.shape[0]
        if (
            _ENGRAM_HASH_PREFILL
            and decode_kernels.enabled("engram_hash")
            and shifted.is_cuda
        ):
            # one window [id_state.., id] per token, hashed by the decode Triton kernel:
            # the same integer arithmetic as _rows without ~orders x heads x n small
            # kernels per request
            win = shifted.unfold(0, self.hist + 1, 1)
            n = len(self.sizes)
            rows = self._rows_decode(win, self.hash_mult, self.sizes, self.offsets)
            signs = (
                self._rows_decode(win, self.sign_mult, [self.sign_size] * n, [0] * n)
                if self.sign_hash
                else None
            )
            if _ENGRAM_HASH_PREFILL_CHECK[0]:
                _ENGRAM_HASH_PREFILL_CHECK[0] = False
                ref = self._rows(shifted, s, self.hash_mult, self.sizes, self.offsets)
                same = bool(torch.equal(rows, ref))
                if self.sign_hash:
                    refs = self._rows(
                        shifted, s, self.sign_mult, [self.sign_size] * n, [0] * n
                    )
                    same = same and bool(torch.equal(signs, refs))
                import logging

                logging.getLogger("vllm").warning(
                    "OELLM_ENGRAM_HASH_PREFILL check: %d tokens, same as _rows: %s",
                    s,
                    same,
                )
            return rows, signs, shifted[shifted.shape[0] - self.hist :]
        rows = self._rows(shifted, s, self.hash_mult, self.sizes, self.offsets)
        signs = None
        if self.sign_hash:
            n = len(self.sizes)
            signs = self._rows(
                shifted, s, self.sign_mult, [self.sign_size] * n, [0] * n
            )
        return rows, signs, shifted[shifted.shape[0] - self.hist :]

    def _rows_decode(self, shifted: torch.Tensor, mult, sizes, offsets) -> torch.Tensor:
        if decode_kernels.enabled("engram_hash") and shifted.is_cuda:
            hid = id(mult)
            hashes = self.__dict__.setdefault("_hash_kernels", {})
            if hid not in hashes:
                per = [n for n in self.orders for _ in range(self.num_heads)]
                hashes[hid] = decode_kernels.EngramHash(
                    per, mult, sizes, offsets, shifted.device
                )
            return hashes[hid](shifted)
        if _decode_graph_enabled():
            key = (tuple(tuple(row) for row in mult), tuple(sizes), tuple(offsets))
            return self.rows_graph(
                lambda value: self._rows_decode_impl(value, mult, sizes, offsets),
                shifted,
                key=key,
            )
        return self._rows_decode_impl(shifted, mult, sizes, offsets)

    def _rows_decode_impl(self, shifted, mult, sizes, offsets):
        history = [shifted[:, self.hist - i] for i in range(max(self.orders))]
        out, lookup = [], 0
        for n in self.orders:
            for _ in range(self.num_heads):
                hsh = torch.zeros_like(history[0])
                for i in range(n):
                    hsh = hsh ^ (history[i] * mult[lookup][i])
                out.append(torch.remainder(hsh, sizes[lookup]) + offsets[lookup])
                lookup += 1
        return torch.stack(out, dim=-1)

    def _conv_weight(self) -> torch.Tensor:
        """The depthwise conv weight over ``n_gates * h`` channels (the streams'
        copies of the same
        filter with per-stream gates; ``h`` channels otherwise)."""
        w = self.conv1d.weight
        if self.n_gates == 1:
            return w
        hit = self.__dict__.get("_conv_w")
        if hit is None or hit[0] != (w.data_ptr(), w._version):
            hit = ((w.data_ptr(), w._version), w.repeat(self.n_gates, 1, 1))
            self.__dict__["_conv_w"] = hit
        return hit[1]

    def _conv(self, v: torch.Tensor, state: torch.Tensor):
        """V [s, c], state [c, pad] -> (conv [s, c], new state); c = n_gates * h."""
        padded = torch.cat([state.to(v.dtype), v.transpose(0, 1)], dim=-1)
        conv = F.conv1d(
            padded.unsqueeze(0),
            self._conv_weight(),
            groups=v.shape[-1],
            dilation=self.dilation,
        )
        return conv[0].transpose(0, 1), padded[:, padded.shape[-1] - self.pad :]

    def _conv_decode(self, v: torch.Tensor, state: torch.Tensor):
        padded = torch.cat([state.to(v.dtype), v.unsqueeze(-1)], dim=-1)
        conv = F.conv1d(
            padded, self._conv_weight(), groups=v.shape[-1], dilation=self.dilation
        )
        return conv[:, :, 0], padded[:, :, padded.shape[-1] - self.pad :]

    def _branch_queries(
        self, read: torch.Tensor, streams: torch.Tensor
    ) -> torch.Tensor:
        """The gate queries ``[t, n, h]`` (Megatron ``EngramLayer._branch_queries``)."""
        read = read.unsqueeze(-2)
        if self.branch_query == "read":
            return read.expand(-1, self.n_gates, -1)
        streams = streams.to(read.dtype)
        if self.branch_query == "stream":
            return streams
        assert self.gate_terms is not None and self.gate_terms.query_mix is not None
        lam = self.gate_terms.query_mix.to(read.dtype).view(-1, 1)
        return read + lam * (streams - read)

    @torch.no_grad()
    def refresh_derived(self) -> bool:
        done = False
        cached = getattr(self, "_gate_params_cache", None)
        if cached is not None:
            key, weight, w = cached
            self._gate_params_cache = None
            new_weight, new_w = self._gate_params(key[1])
            weight.copy_(new_weight)
            w.copy_(new_w)
            # keep the tensors the decode graphs read, under the rebuilt key
            new_key = self._gate_params_cache[0]  # type: ignore[index]
            self._gate_params_cache = (new_key, weight, w)
            done = True
        hit = self.__dict__.get("_conv_w")
        if hit is not None:
            c = self.conv1d.weight
            hit[1].copy_(c.repeat(self.n_gates, 1, 1))
            self.__dict__["_conv_w"] = ((c.data_ptr(), c._version), hit[1])
            done = True
        return done

    def _gate_params(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The concatenated key projection and the stacked norm products.

        Both depend only on the parameters, so they are built once and reused: the
        concatenation and the stack were a per-step allocation in the forward path,
        and an op that keeps the surrounding region out of CUDA-graph capture.
        The cache is keyed on the parameters' storage pointers, so a weight
        reload (a new tensor) rebuilds it.
        """
        params = [
            self.key_proj.weight,
            *[p.weight for p in self.key_proj_extra],
            self.hidden_norm.weight,
            *[p.weight for p in self.hidden_norm_extra],
            self.key_norm.weight,
            *[p.weight for p in self.key_norm_extra],
        ]
        key = (tuple(p.data_ptr() for p in params), dtype, self.key_proj.weight.device)
        cached = getattr(self, "_gate_params_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        weight = torch.cat(
            [self.key_proj.weight] + [p.weight for p in self.key_proj_extra]
        ).to(dtype)
        w = torch.stack(
            [
                hn.weight.float() * kn.weight.float()
                for hn, kn in zip(
                    [self.hidden_norm, *self.hidden_norm_extra],
                    [self.key_norm, *self.key_norm_extra],
                )
            ]
        ).to(dtype)
        self._gate_params_cache = (key, weight, w)
        return weight, w

    def _branch_gate_logits(self, q: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """``<RMSNorm_m(q_m), RMSNorm_m(k_m)>`` per stream, ``[t, n, 1]`` fp32 (Megatron
        ``EngramLayer._branch_gate_logits``)."""
        weight, w = self._gate_params(e.dtype)
        k = F.linear(e, weight).unflatten(-1, (self.n_gates, -1))
        dot = ((q * w.to(q.dtype)) * k).sum(-1, keepdim=True, dtype=torch.float32)
        dim = q.shape[-1]

        def inv_rms(x, eps):
            ms = (
                torch.linalg.vector_norm(
                    x, dim=-1, keepdim=True, dtype=torch.float32
                ).square()
                / dim
            )
            return torch.rsqrt(ms + eps)

        return dot * inv_rms(q, self.hidden_norm.eps) * inv_rms(k, self.key_norm.eps)

    # -- speculative decoding: per-token states in the request's 1 + k slots
    def _spec_layout(self, m, nd: int, device) -> dict:
        """Token -> (request row r, position p) for the step's nd decode tokens
        (graph-safe: no host sync; the tokens past the real ones go to a dummy row R
        and write the null slot)."""
        sd = m.state_indices_tensor_d  # [R, 1 + k]
        R, L = sd.shape
        qsl = m.query_start_loc_d[: R + 1]
        acc = m.num_accepted_tokens[:R].long()
        j = torch.arange(nd, device=device)
        valid = j < qsl[R]
        r = torch.bucketize(j, qsl[1:], right=True).clamp_(max=R - 1)
        p = (j - qsl[r]).clamp_(0, L - 1)
        init_slot = sd.gather(1, (acc - 1).clamp_(0, L - 1).unsqueeze(1)).squeeze(1)
        target = torch.where(valid, sd[r, p], torch.zeros_like(sd[r, p]))
        return {
            "R": R,
            "L": L,
            "r": r,
            "p": p,
            "r_put": torch.where(valid, r, torch.full_like(r, R)),
            "init_slot": init_slot,
            "target": target,
        }

    def _spec_rows(self, spec: dict, ids: torch.Tensor, id_state: torch.Tensor):
        """Table rows / sign rows of the decode tokens; writes their id states."""
        R, L, r, p = spec["R"], spec["L"], spec["r"], spec["p"]
        pad_ids = ids.new_zeros(R + 1, L, dtype=torch.long)
        pad_ids[spec["r_put"], p] = ids.long() + 1
        hist = id_state[spec["init_slot"]][:, : self.hist].long()
        full = torch.cat([hist, pad_ids[:R]], dim=1)  # [R, hist + L]
        win = full.unfold(1, self.hist + 1, 1)  # [R, L, hist + 1]: token p's window
        flat = win.reshape(R * L, self.hist + 1)
        tok = r * L + p
        rows = self._rows_decode(flat, self.hash_mult, self.sizes, self.offsets)[tok]
        signs = None
        if self.sign_hash:
            n = len(self.sizes)
            signs = self._rows_decode(
                flat, self.sign_mult, [self.sign_size] * n, [0] * n
            )[tok]
        # the id state after token p: the last hist ids up to and including it
        after = full.unfold(1, self.hist, 1)[r, p + 1]  # [nd, hist]
        id_state[spec["target"], : self.hist] = after.to(id_state.dtype)
        return rows, signs

    def _spec_conv(
        self, spec: dict, v: torch.Tensor, conv_state: torch.Tensor
    ) -> torch.Tensor:
        """The dilated causal conv of the decode tokens ``v`` [nd, c]; writes the conv
        window after each token into its slot."""
        R, L, r, p = spec["R"], spec["L"], spec["r"], spec["p"]
        c = v.shape[-1]
        pad_v = v.new_zeros(R + 1, L, c)
        pad_v[spec["r_put"], p] = v
        st = conv_state[spec["init_slot"]][:, :, : self.pad].to(v.dtype)  # [R, c, pad]
        full = torch.cat([st, pad_v[:R].transpose(1, 2)], dim=-1)  # [R, c, pad + L]
        conv = F.conv1d(full, self._conv_weight(), groups=c, dilation=self.dilation)
        out = conv[r, :, p]  # [nd, c]
        after = full.unfold(2, self.pad, 1)[r, :, p + 1]  # [nd, c, pad]
        conv_state[spec["target"], :, : self.pad] = after.to(conv_state.dtype)
        return out

    def _norm_gated(self, v: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """``conv_norm(alpha_m * v)`` for ``v`` [t, 1, h], ``alpha`` [t, n, 1] (Megatron
        ``EngramLayer._norm_gated``)."""
        assert self.conv_norm is not None
        ms = v.float().pow(2).mean(-1, keepdim=True)
        a = alpha.float()
        beta = a * torch.rsqrt(a.square() * ms + self.conv_norm.eps)
        return (v * self.conv_norm.weight.to(v.dtype)) * beta.to(v.dtype)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        streams: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` the mHC read ``[t, h]``; with ``engram_branch_gates`` also the
        ``streams`` ``[t, n, h]``,
        and the output is one per stream, ``[t, n, h]``."""
        t = x.shape[0]
        m = _layer_metadata(self.prefix)
        ids = self.token_map[input_ids] if self.use_token_map else input_ids
        decode_slots = None
        spec = None
        nd = 0
        if m is None:  # profile run: one request without history
            spans = [(0, t, None, False)]
            conv_state = id_state = None
        else:
            conv_state, id_state = self.kv_cache
            spans = []
            nd = m.num_decode_tokens
            if nd and self.num_spec:
                spec = self._spec_layout(m, nd, ids.device)
            elif nd:
                sd = m.state_indices_tensor_d.flatten()
                if self.batched_decode:
                    decode_slots = sd[:nd]
                else:
                    for j in range(nd):
                        spans.append((j, j + 1, sd[j], True))
            if m.num_prefills:
                qsl = (m.query_start_loc_p + nd).tolist()
                init = m.has_initial_states_p.tolist()
                sp = m.state_indices_tensor_p.flatten()
                for j in range(m.num_prefills):
                    spans.append((qsl[j], qsl[j + 1], sp[j], bool(init[j])))
        n = spans[-1][1] if spans else nd
        rows, signs, new_ids = [], [], []
        if spec is not None:
            assert id_state is not None
            r_dec, s_dec = self._spec_rows(spec, ids[:nd], id_state)
            rows.append(r_dec)
            signs.append(s_dec)
        if decode_slots is not None:
            assert id_state is not None
            shifted = torch.cat(
                [id_state[decode_slots], ids[:nd, None].long() + 1], dim=1
            )
            rows.append(
                self._rows_decode(shifted, self.hash_mult, self.sizes, self.offsets)
            )
            if self.sign_hash:
                signs.append(
                    self._rows_decode(
                        shifted,
                        self.sign_mult,
                        [self.sign_size] * len(self.sizes),
                        [0] * len(self.sizes),
                    )
                )
            decode_ids = shifted[:, -self.hist :]
        zero_ids = ids.new_zeros(self.hist, dtype=torch.long)
        for a, b, slot, has_init in spans:
            st = id_state[slot] if (slot is not None and has_init) else zero_ids
            r, sg, nid = self._seq_rows(ids[a:b], st)
            rows.append(r)
            signs.append(sg)
            new_ids.append(nid)
        rows = torch.cat(rows)
        e = self._lookup(rows).to(x.dtype)
        if self.sign_hash:
            e = e * self.sign_table[torch.cat(signs)].to(e.dtype)
        e = e.reshape(n, -1)
        xs = x[:n]
        logit_scale = None if self.gate_terms is None else self.gate_terms.logit_scale
        if self.branch_gates:
            assert streams is not None, (
                "engram_branch_gates: the layer needs the mHC streams"
            )
            q = self._branch_queries(xs, streams[:n])
            gate = self._branch_gate_logits(q, e) / self.h**0.5  # [n, G, 1]
            vv = self.value_proj(e)
        else:
            kk, vv = self.key_proj(e), self.value_proj(e)
            gate = (self.hidden_norm(xs).float() * self.key_norm(kk).float()).sum(
                -1, keepdim=True
            ) / self.h**0.5
        if (
            logit_scale is not None
        ):  # [G, 1] onto [n, G, 1] (per stream) or [n, 1] (G = 1)
            gate = gate * logit_scale.to(gate.dtype).view(-1, 1)
        if self.signed_sqrt:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        if self.branch_gates:
            alpha = torch.sigmoid(gate).to(vv.dtype)
            v1 = vv.unsqueeze(-2)  # [n, 1, h], gated per stream
            conv_in = (
                alpha * v1 if self.conv_norm is None else self._norm_gated(v1, alpha)
            )
            vv = (alpha * v1).reshape(n, -1)  # [n, G * h]
            conv_in = conv_in.reshape(n, -1)
        else:
            vv = torch.sigmoid(gate).to(vv.dtype) * vv
            conv_in = vv if self.conv_norm is None else self.conv_norm(vv)
        outs = []
        if spec is not None:
            assert conv_state is not None
            outs.append(self._spec_conv(spec, conv_in[:nd], conv_state))
        if decode_slots is not None:
            assert conv_state is not None and id_state is not None
            c, nst = self._conv_decode(conv_in[:nd], conv_state[decode_slots])
            outs.append(c)
            conv_state[decode_slots] = nst.to(conv_state.dtype)
            id_state[decode_slots] = decode_ids
        zero_conv = conv_in.new_zeros(conv_in.shape[-1], self.pad)
        for (a, b, slot, has_init), nid in zip(spans, new_ids):
            st = conv_state[slot] if (slot is not None and has_init) else zero_conv
            c, nst = self._conv(conv_in[a:b], st)
            outs.append(c)
            if slot is not None:
                conv_state[slot] = nst.to(conv_state.dtype)
                id_state[slot] = nid
        y = F.silu(torch.cat(outs)) + vv
        if self.out_scale != 1.0:
            y = y * self.out_scale
        if n < t:
            y = torch.cat([y, y.new_zeros(t - n, y.shape[-1])])
        if self.branch_gates:
            y = y.view(t, self.n_gates, self.h)
        return y


# ----------------------------------------------------------------------- layers
class OellmAmbitiousLayer(nn.Module):
    def __init__(
        self, config, layer_idx: int, vllm_config: VllmConfig, prefix: str
    ) -> None:
        super().__init__()
        self.kind = config.block_types[layer_idx]
        # v_block_learnable_gate: an inserted V layer's learned residual gate rho
        # (g_v is already folded into o_proj at export). None for every other layer
        # and for a checkpoint without the gates.
        self.res_gate = None
        # the identity of _gated, cached per (n, device, dtype): _gated runs inside the
        # decode graph
        # (_mhc_post), so it must not allocate a fresh eye on every call
        self._eyes: dict[tuple, torch.Tensor] = {}
        if self.kind == "kvshare":
            gate = (getattr(config, "kv_share_res_gate", None) or {}).get(
                str(layer_idx)
            )
            self.res_gate = None if gate is None else float(gate)
            if gate is not None:
                # rho as a buffer, not a Python float: the decode graphs read it by
                # address, so an RL refit (model.layers.<i>.v_res_gate) updates it
                self.register_buffer(
                    "v_res_gate", torch.tensor(float(gate), dtype=torch.float32)
                )
        self.pre_graph = DecodeGraph()
        self.post_graph = DecodeGraph()
        self.ckda_graph = DecodeGraph()
        self.ldm = config.residual == "ldm"
        if self.ldm:
            self.ldm_mixer = OellmLDMMixer(config)
        else:
            self.mhc = OellmMHC(config)
        zcg = config.layernorm_zero_centered_gamma
        # Engram normalises internally; a pre-§22.18 V layer (kv_share_input_norm
        # False) has no input norm either (docs/recall_surgery_ambitious.md §22.18)
        # -- Identity keeps the two call sites below plain
        if self.kind == "engram" or (
            self.kind == "kvshare" and not getattr(config, "kv_share_input_norm", True)
        ):
            self.input_layernorm = nn.Identity()
        else:
            self.input_layernorm = OellmRMSNorm(
                config.hidden_size, config.rms_norm_eps, zcg
            )
        if self.kind == "attention":
            self.mixer = OellmXSAAttention(config, vllm_config, f"{prefix}.mixer")
        elif self.kind == "kvshare":
            src = int(config.kv_share_sources[str(layer_idx)])
            self.mixer = OellmKVShareAttention(
                config,
                vllm_config,
                f"{prefix}.mixer",
                f"{prefix.rsplit('.', 1)[0]}.{src}.mixer",
            )
        elif self.kind == "ckda":
            self.mixer = OellmCKDA(config, vllm_config, f"{prefix}.mixer")
        elif self.kind == "kronlstm":
            self.mixer = OellmKronLSTM(config, vllm_config, f"{prefix}.mixer")
        elif self.kind == "ckda_attn":
            self.mixer = OellmCkdaAttn(config, vllm_config, f"{prefix}.mixer")
        elif self.kind == "ckda_kvshare":
            src = int(config.kv_share_sources[str(layer_idx)])
            self.mixer = OellmCkdaKVShare(
                config,
                vllm_config,
                f"{prefix}.mixer",
                f"{prefix.rsplit('.', 1)[0]}.{src}.mixer",
            )
        elif self.kind == "moe":
            self.mixer = OellmMoE(config, f"{prefix}.mixer")
        else:
            self.mixer = OellmEngram(config, layer_idx, vllm_config, f"{prefix}.mixer")

    def _sublayer(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.kind == "engram":
            return self.mixer(x, input_ids)
        return self.mixer(self.input_layernorm(x))

    def forward(self, streams, input_ids: torch.Tensor):
        if self.ldm:
            x, r, memory, covariance = streams
            out = self._sublayer(x + r, input_ids)
            x = x + out
            r, memory, covariance = ldm_step(
                self.ldm_mixer.write_site,
                self.ldm_mixer.next_query,
                x,
                out,
                memory,
                covariance,
            )
            return x, r, memory, covariance
        graph = _decode_graph_enabled()
        if graph and self.kind == "ckda" and _tp()[0] == 1:
            meta = _layer_metadata(self.mixer.prefix)
            if meta is None:
                return self.ckda_graph(
                    lambda value: self._mhc_forward(value, input_ids),
                    streams,
                    key="dummy",
                )
            if meta.num_prefills == 0 and meta.spec_sequence_masks is None:
                idx = meta.non_spec_state_indices_tensor

                def call(value, slots):
                    raw = cast(dict[str, Any], get_forward_context().attn_metadata)
                    previous = raw[self.mixer.prefix]
                    staged = copy.copy(meta)
                    staged.non_spec_state_indices_tensor = slots
                    raw[self.mixer.prefix] = staged
                    try:
                        return self._mhc_forward(value, input_ids)
                    finally:
                        raw[self.mixer.prefix] = previous

                key = (
                    meta.num_actual_tokens,
                    tuple(t.data_ptr() for t in self.mixer.kv_cache),
                )
                return self.ckda_graph(call, streams, idx, key=key)
        if graph and self.kind not in (
            "ckda",
            "engram",
            "kronlstm",
            "ckda_attn",
            "ckda_kvshare",
        ):
            x, post, res = self.pre_graph(self._mhc_pre, streams)
            out = self.mixer(x)
            return self.post_graph(self._mhc_post, streams, out, post, res)
        return self._mhc_forward(streams, input_ids)

    def _mhc_pre(self, streams):
        x, (post, res) = self.mhc.read(streams)
        return self.input_layernorm(x), post, res

    def _gated(self, res: torch.Tensor) -> torch.Tensor:
        """The learnable residual gate of an inserted V layer.

        rho pulls the stream mixer toward the identity:
        streams' = (1 - rho) streams + rho (h_res @ streams) + h_post^T out
        (docs/v4b_plan.md)."""
        if self.res_gate is None:
            return res
        key = (res.shape[-1], res.device, res.dtype)
        eye = self._eyes.get(key)
        if eye is None:
            eye = self._eyes[key] = torch.eye(
                res.shape[-1], dtype=res.dtype, device=res.device
            )
        return torch.lerp(eye, res, self.v_res_gate.to(res.dtype))

    def _mhc_post(self, streams, out, post, res):
        return self.mhc.write(streams, out, (post, self._gated(res)))

    def _mhc_forward(self, streams, input_ids):
        if self.kind == "engram" and self.mixer.branch_gates:  # one output per stream
            x, pending = self.mhc.read(streams)
            return self.mhc.write_streams(
                streams, self.mixer(x, input_ids, streams), pending
            )
        x, pending = self.mhc.read(streams)
        if self.res_gate is not None:
            # a split read (OELLM_DECODE_KERNELS mhc_split) returns (post, res, event):
            # the side-stream Sinkhorn must finish before rho touches h_res
            if len(pending) == 3:
                torch.cuda.current_stream().wait_event(pending[2])
            pending = (pending[0], self._gated(pending[1]))
        return self.mhc.write(streams, self._sublayer(x, input_ids), pending)


class OellmEmbedNorm(nn.Module):
    """Megatron's embedding_norm: an fp32 RMSNorm of the embedding output with a
    learnable gain
    (the export's model.embed_norm.weight)."""

    def __init__(self, hidden: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(
            x.dtype
        )


class OellmAmbitiousModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        # EAGLE-3 / DFlash drafters (and extract_hidden_states): the residual stream
        # entering these layers (mHC: the streams' mean; LDM: x + r) as aux outputs
        self.start_layer = 0
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        self.graph_max_rows = vllm_config.scheduler_config.max_num_seqs
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        # the export's embedding output: x * embedding_multiplier, then (embedding_norm)
        # an fp32
        # RMSNorm with a learnable gain (Megatron LanguageModelEmbedding)
        self.embed_scale = float(config.embedding_multiplier)
        self.embed_norm = (
            OellmEmbedNorm(config.hidden_size, config.rms_norm_eps)
            if config.embedding_norm
            else None
        )
        self.ldm = config.residual == "ldm"
        self.ldm_boundary = OellmLDMBoundary(config) if self.ldm else None
        self.layers = nn.ModuleList(
            OellmAmbitiousLayer(config, i, vllm_config, f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        )
        # kvshare layers read their source attention layer's values of the step (XSA)
        for i, src in (config.kv_share_sources or {}).items():
            source = self.layers[int(src)].mixer
            assert isinstance(source, OellmXSAAttention) and int(src) < int(i)
            source.keep_v = True
            mixer = self.layers[int(i)].mixer
            # ckda_kvshare: the branch (attn) of the additive layer reads the source
            if isinstance(mixer, OellmCkdaKVShare):
                mixer = mixer.attn
            mixer._source.append(source)
        self.norm = OellmRMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            config.layernorm_zero_centered_gamma,
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        assert get_pp_group().world_size == 1, "pipeline parallelism is not supported"
        assert input_ids is not None, "the Engram layers need input_ids"
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        if self.ldm:
            assert self.ldm_boundary is not None
            streams = self.ldm_boundary.enter(x)
        else:
            n = self.config.mhc_expansion_rate
            streams = x.unsqueeze(-2).expand(x.shape[0], n, x.shape[-1]).contiguous()
        ctx = get_forward_context()
        meta = next(
            (
                _layer_metadata(layer.mixer.prefix)
                for layer in self.layers
                if layer.kind == "engram"
            ),
            None,
        )
        ctx.additional_kwargs["oellm_decode_graph"] = (
            os.environ.get("OELLM_DECODE_GRAPHS", "0") == "1"
            and not torch.is_grad_enabled()
            and x.is_cuda
            and x.shape[0] > 0
            and (x.shape[0] & (x.shape[0] - 1)) == 0
            and x.shape[0]
            <= min(
                self.graph_max_rows, int(os.environ.get("OELLM_GRAPH_MAX_ROWS", "256"))
            )
            and (
                meta is None or (meta.num_prefills == 0 and meta.num_decode_tokens > 0)
            )
        )
        aux: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            if i in self.aux_hidden_state_layers:
                aux.append(
                    streams[0] + streams[1] if self.ldm else streams.mean(dim=-2)
                )
            streams = layer(streams, input_ids)
        h = streams[0] + streams[1] if self.ldm else streams.mean(dim=-2)
        if len(self.layers) in self.aux_hidden_state_layers:
            aux.append(h)
        if aux:
            return self.norm(h), aux
        return self.norm(h)


# Fields later exports added, with the defaults of the export's config class: an older
# export's
# bundled configuration file does not define them.
_CONFIG_DEFAULTS: dict[str, Any] = {
    "residual": "mhc",
    "fla_layer_kronlstm": None,
    "kv_share_sources": {},
    "kv_share_input_norm": True,
    "kv_share_res_gate": {},
    "ldm_groups": 16,
    "ldm_key_dim": 8,
    "ldm_hidden_dim": 32,
    "ldm_alpha": 1.0,
    "layernorm_zero_centered_gamma": False,
    "router_balancing": "expert_bias",
    "moe_expert_post_act_norm": False,
    "mlp_post_act_norm": False,
    "post_act_norm_floor": 0.0,
    "post_act_norm_smooth": False,
    "engram_sign_hash": False,
    "engram_table_dtype": "bf16",
    "embedding_multiplier": 1.0,
    "embedding_norm": False,
    "expert_weight_dtype": "bf16",
    "expert_scale_block": 128,
}


class OellmAmbitiousForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        for key, value in _CONFIG_DEFAULTS.items():
            if getattr(config, key, None) is None:
                setattr(config, key, value)
        self.config = config
        self.vllm_config = vllm_config
        self.model = OellmAmbitiousModel(vllm_config=vllm_config, prefix="model")
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix="lm_head"
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def _ckda_kwargs(cls, vllm_config):
        return dict(vllm_config.model_config.hf_config.fla_layer["kwargs"])

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            "float32",
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        kw = cls._ckda_kwargs(vllm_config)
        return MambaStateShapeCalculator.kda_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            kw.get("num_heads", 16),
            kw.get("head_dim", 128),
            conv_kernel_size=kw.get("conv_size", 4),
            num_spec=vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    # -- weights: the export's names, mapped onto the TP-sharded modules
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # mtp.*: the MTP drafter's tensors (oellm_ambitious_mtp loads them)
        loaded = self._load(
            ((n, w) for n, w in weights if not n.startswith("mtp.")), refit=False
        )
        params = dict(self.named_parameters())
        missing = sorted(set(params) - loaded)
        if missing:
            raise ValueError(f"parameters not in the checkpoint: {missing[:10]} ...")
        return loaded

    # -- in-place weight refit (RL): the trainer streams the export's names, any subset
    # in any number of calls, between begin_refit and finish_refit. Every tensor is
    # copied into the storage the parameter already has: CUDA graphs captured the
    # storage addresses, and some weights are views of a fused buffer (_in_proj). The
    # derived copies the forward builds once (fp32 router / phi copies, the Engram gate
    # products, the repeated conv filter, the fp8 scales) are rebuilt in place by
    # finish_refit for the same reason. The Engram tables are frozen in RL: a host
    # table is refused, a table on the GPU is copied like any weight.
    _refit_ptrs: dict[str, tuple[int, torch.dtype, tuple[int, ...]]] | None = None

    @torch.no_grad()
    def begin_refit(self) -> None:
        self._refit_ptrs = {
            n: (p.data_ptr(), p.dtype, tuple(p.shape))
            for n, p in self.named_parameters()
        }
        self._refit_loaded: set[str] = set()

    @torch.no_grad()
    def refit_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if getattr(self, "_refit_ptrs", None) is None:
            self.begin_refit()
        loaded = self._load(weights, refit=True)
        self._refit_loaded |= loaded
        return loaded

    @torch.no_grad()
    def finish_refit(self) -> dict[str, int]:
        before = getattr(self, "_refit_ptrs", None)
        if before is None:
            raise RuntimeError("finish_refit without begin_refit / refit_weights")
        moved = [
            n
            for n, p in self.named_parameters()
            if before.get(n) != (p.data_ptr(), p.dtype, tuple(p.shape))
        ]
        if moved:
            raise RuntimeError(
                f"refit rebound parameter storage (CUDA graphs would read stale "
                f"weights): {moved[:10]}"
            )
        pending = [
            (n, sorted(m.__dict__["_fp8_pending"]))
            for n, m in self.named_modules()
            if m.__dict__.get("_fp8_pending")
        ]
        if pending:
            raise RuntimeError(
                f"fp8 experts without their scales (or vice versa): {pending[:4]}"
            )
        refreshed = 0
        # the derived copies were built by a forward under inference mode (inference
        # tensors): they can only be updated in place inside it
        with torch.inference_mode():
            for module in self.modules():
                refresh = getattr(module, "refresh_derived", None)
                if refresh is not None:
                    refreshed += int(refresh())
        loaded = len(self._refit_loaded)
        self._refit_ptrs = None
        self._refit_loaded = set()
        return {"loaded": loaded, "refreshed": refreshed}

    def _load(
        self, weights: Iterable[tuple[str, torch.Tensor]], refit: bool
    ) -> set[str]:
        params = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        loaded: set[str] = set()
        modules = dict(self.named_modules())
        for name, w in weights:
            target, shard = self._map(name)
            if shard == "moe_stacked":
                mod, pname = target.rsplit(".", 1)
                modules[mod].load_stacked(pname, w, refit=refit)
                loaded.update(
                    n for n in params if n.startswith(mod + ".experts.") or n == target
                )
                continue
            if (
                shard == "split_qkv"
            ):  # KronLSTM's [q; k; v] projection / conv -> its q / k / v modules
                head = target.rsplit(".", 2)[0]  # <layer>.mixer
                kind_name = "conv1d" if "conv1d" in target else "proj"
                assert w.shape[0] % 3 == 0, f"{name}: q | k | v of equal width expected"
                for part, piece in zip("qkv", torch.split(w, w.shape[0] // 3, dim=0)):
                    pn = f"{head}.{part}_{kind_name}.weight"
                    p = params[pn]
                    getattr(p, "weight_loader", default_weight_loader)(
                        p, piece.contiguous()
                    )
                    loaded.add(pn)
                continue
            if shard == "host_table":
                if (
                    target not in params
                ):  # OELLM_ENGRAM_TABLES mmap / ram: mapped from the shard
                    if refit:
                        raise ValueError(
                            f"{name}: the Engram tables live in host memory and are "
                            "frozen in RL; the trainer must not send them"
                        )
                    continue
                shard = None
            if target in params:
                p = params[target]
                loader: Callable = getattr(p, "weight_loader", default_weight_loader)
                if shard is not None:
                    loader(p, w, shard)
                else:
                    loader(p, w)
                loaded.add(target)
            elif target in buffers:
                buffers[target].copy_(w.to(buffers[target].dtype))
                loaded.add(target)
            else:
                raise KeyError(
                    f"no parameter for checkpoint tensor {name} (-> {target})"
                )
        return loaded

    def _map(self, name: str) -> tuple[str, str | None]:
        if ".mixer." in name:
            head, tail = name.split(".mixer.", 1)
            kind = self.config.block_types[int(head.rsplit(".", 1)[-1])]
            pre = f"{head}.mixer."
            if kind == "attention":
                for proj, sh in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
                    if tail == f"{proj}.weight":
                        return pre + "qkv_proj.weight", sh
            elif kind == "ckda":
                tail = tail.removeprefix("layer.")
                tail = {
                    "f_proj.0.weight": "f_proj0.weight",
                    "f_proj.1.weight": "f_proj1.weight",
                    "g_proj.0.weight": "g_proj0.weight",
                    "g_proj.1.weight": "g_proj1.weight",
                    "g_proj.1.bias": "g_proj1.bias",
                    "o_norm.weight": "o_norm_weight",
                }.get(tail, tail)
            elif (
                kind == "ckda_attn"
            ):  # mixer.ckda.layer.* (CKDA) / mixer.attn.* (attention)
                if tail.startswith("attn."):
                    qkv = (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"))
                    for proj, sh in qkv:
                        if tail == f"attn.{proj}.weight":
                            return pre + "attn.qkv_proj.weight", sh
                    return pre + tail, None
                tail = tail.removeprefix("ckda.").removeprefix("layer.")
                tail = {
                    "f_proj.0.weight": "f_proj0.weight",
                    "f_proj.1.weight": "f_proj1.weight",
                    "g_proj.0.weight": "g_proj0.weight",
                    "g_proj.1.weight": "g_proj1.weight",
                    "g_proj.1.bias": "g_proj1.bias",
                    "o_norm.weight": "o_norm_weight",
                }.get(tail, tail)
                return pre + "ckda." + tail, None
            elif kind == "ckda_kvshare":
                # mixer.ckda.layer.* (CKDA) / mixer.attn.{q,gate,o}_proj, q_norm
                if tail.startswith("attn."):
                    return pre + tail, None
                tail = tail.removeprefix("ckda.").removeprefix("layer.")
                tail = {
                    "f_proj.0.weight": "f_proj0.weight",
                    "f_proj.1.weight": "f_proj1.weight",
                    "g_proj.0.weight": "g_proj0.weight",
                    "g_proj.1.weight": "g_proj1.weight",
                    "g_proj.1.bias": "g_proj1.bias",
                    "o_norm.weight": "o_norm_weight",
                }.get(tail, tail)
                return pre + "ckda." + tail, None
            elif kind == "kronlstm":
                tail = tail.removeprefix("layer.")
                if tail in ("qkv_proj.weight", "qkv_conv1d.weight"):
                    return pre + tail, "split_qkv"
                tail = {
                    "f_proj.0.weight": "f_proj0.weight",
                    "f_proj.1.weight": "f_proj1.weight",
                    "g_proj.0.weight": "g_proj0.weight",
                    "g_proj.1.weight": "g_proj1.weight",
                    "g_proj.1.bias": "g_proj1.bias",
                    "o_norm.weight": "o_norm_weight",
                }.get(tail, tail)
            elif kind == "moe" and tail in (
                "gate_up_proj",
                "down_proj",
                "gate_up_proj_scale",
                "down_proj_scale",
            ):
                return pre + tail, "moe_stacked"
            elif kind == "engram" and tail == "table":
                return pre + "table.weight", "host_table"
            return pre + tail, None
        return name, None
