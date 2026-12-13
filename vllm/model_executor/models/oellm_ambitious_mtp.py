# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MTP drafter of the OpenEuroLLM "ambitious" hybrid (``--speculative-config
'{"method": "mtp", "num_speculative_tokens": k}'``).

Megatron's multi-token prediction for HybridModel (``megatron/core/transformer/
multi_token_prediction.py``): depth ``d`` takes the decoder's output hidden state of
token ``i`` (after the final norm) and the embedding of token ``i + 1 + d``,

    h = eh_proj(cat(enorm(embed(x)), hnorm(h_prev)))
    h = blocks(h)            # an inner hybrid stack: the MTP pattern's layers
    h = final_layernorm(h)   # -> the shared output head

Here the inner stack reuses the target's layer classes (``OellmAmbitiousLayer``, so
mHC / LDM residuals, attention, MoE as in the main model). Only layer kinds without a
recurrent state are allowed (attention, moe): vLLM's proposer gives a drafter KV-cache
layers, not mamba state. Expected export fields (``config.json``):

* ``mtp_num_layers``: the number of depths (vLLM ``n_predict``); with
  ``num_speculative_tokens`` > depths the depths are reused (``spec_step_idx % n``);
* ``mtp_block_types``: one depth's layer kinds (default ``["attention", "moe"]``);
* tensors ``mtp.layers.<d>.{enorm,hnorm,final_layernorm}.weight``,
  ``mtp.layers.<d>.eh_proj.weight`` ``[h, 2h]`` and
  ``mtp.layers.<d>.blocks.<j>.<the main model's layer tensor names>``.

The embedding and the output head are the target's (the proposer shares them).
No production checkpoint has MTP yet: this is the inference side, tested with a
randomly initialised head on a tiny export
(``scripts/posttrain/infer/make_spec_tiny.py``).

RL refit: ``begin_refit`` / ``refit_weights`` / ``finish_refit`` as in the target
(copies into the existing storage, derived copies rebuilt in place for CUDA graphs).
The oellm weight-transfer engines send the pushed ``mtp.*`` tensors here, plus the
target tensors the drafter holds its own copy of (``refit_names_from_target``).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable

import regex as re
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

from .oellm_ambitious import (
    _CONFIG_DEFAULTS,
    OellmAmbitiousForCausalLM,
    OellmAmbitiousLayer,
    OellmEmbedNorm,
    OellmLDMBoundary,
    OellmRMSNorm,
)

_STATELESS = {"attention", "moe"}


def mtp_config(config):
    """The target config with the MTP blocks appended to ``block_types``: depth d's
    block j is layer ``n + d * len(mtp_block_types) + j`` (n the target's layers), so
    every drafter layer name carries one integer that no target layer has (vLLM orders
    and binds KV caches by it) and the target's weight-name mapping finds its kind."""
    cfg = copy.copy(config)
    for key, value in _CONFIG_DEFAULTS.items():
        if getattr(cfg, key, None) is None:
            setattr(cfg, key, value)
    kinds = list(getattr(config, "mtp_block_types", None) or ["attention", "moe"])
    bad = sorted(set(kinds) - _STATELESS)
    if bad:
        raise ValueError(f"MTP layers with a recurrent state are not supported: {bad}")
    depths = int(getattr(config, "mtp_num_layers", 0) or 0)
    cfg.mtp_first_layer = len(config.block_types)
    cfg.mtp_kinds = kinds
    cfg.block_types = list(config.block_types) + kinds * depths
    cfg.kv_share_sources = {}
    cfg.kv_share_res_gate = {}
    return cfg


class OellmMTPDepth(nn.Module):
    """A depth's own tensors (``mtp.layers.<d>.{enorm, hnorm, eh_proj,
    final_layernorm}``); its blocks live in ``OellmAmbitiousMTPModel.mtp_blocks``."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        h, eps = config.hidden_size, config.rms_norm_eps
        zcg = config.layernorm_zero_centered_gamma
        self.enorm = OellmRMSNorm(h, eps, zcg)
        self.hnorm = OellmRMSNorm(h, eps, zcg)
        self.eh_proj = ReplicatedLinear(
            2 * h, h, bias=False, prefix=f"{prefix}.eh_proj"
        )
        self.final_layernorm = OellmRMSNorm(h, eps, zcg)


class OellmAmbitiousMTPModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = mtp_config(vllm_config.model_config.hf_config)
        self.config = config
        self.n_depths = int(getattr(config, "mtp_num_layers", 0) or 0)
        assert self.n_depths > 0, "the export has no MTP layers (mtp_num_layers)"
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.embed_scale = float(config.embedding_multiplier)
        self.embed_norm = (
            OellmEmbedNorm(config.hidden_size, config.rms_norm_eps)
            if config.embedding_norm
            else None
        )
        self.ldm = config.residual == "ldm"
        self.ldm_boundary = OellmLDMBoundary(config) if self.ldm else None
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList(
            OellmMTPDepth(config, f"{prefix}.mtp.layers.{d}")
            for d in range(self.n_depths)
        )
        first, nb = config.mtp_first_layer, len(config.mtp_kinds)
        self.blocks_per_depth = nb
        self.mtp_blocks = nn.ModuleDict(
            {
                str(i): OellmAmbitiousLayer(
                    config, i, vllm_config, f"{prefix}.mtp_blocks.{i}"
                )
                for i in range(first, first + self.n_depths * nb)
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if self.embed_scale != 1.0:
            x = x * self.embed_scale
        if self.embed_norm is not None:
            x = self.embed_norm(x)
        d = spec_step_idx % self.n_depths
        depth = self.mtp.layers[d]
        first = self.config.mtp_first_layer + d * self.blocks_per_depth
        blocks = [self.mtp_blocks[str(first + j)] for j in range(self.blocks_per_depth)]
        h = depth.eh_proj(
            torch.cat([depth.enorm(x), depth.hnorm(hidden_states.to(x.dtype))], dim=-1)
        )[0]
        if self.ldm:
            assert self.ldm_boundary is not None
            streams = self.ldm_boundary.enter(h)
        else:
            n = self.config.mhc_expansion_rate
            streams = h.unsqueeze(-2).expand(h.shape[0], n, h.shape[-1]).contiguous()
        for block in blocks:
            streams = block(streams, input_ids)
        h = streams[0] + streams[1] if self.ldm else streams.mean(dim=-2)
        return depth.final_layernorm(h)


class OellmAmbitiousMTP(nn.Module):
    """The drafter (registered as ``OellmAmbitiousMTP``; the speculative config maps
    an ``oellm_ambitious`` export with ``mtp_num_layers`` onto it)."""

    # the target's weight-name mapping and loader (block kinds from self.config)
    _map = OellmAmbitiousForCausalLM._map
    _load = OellmAmbitiousForCausalLM._load
    # in-place refit (RL): the target's, over this module's parameters
    _refit_ptrs = None
    begin_refit = OellmAmbitiousForCausalLM.begin_refit
    finish_refit = OellmAmbitiousForCausalLM.finish_refit

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.model = OellmAmbitiousMTPModel(vllm_config=vllm_config, prefix="model")
        self.config = self.model.config
        self.lm_head = ParallelLMHead(
            self.config.vocab_size, self.config.hidden_size, prefix="lm_head"
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        assert input_ids is not None
        return self.model(
            input_ids,
            positions,
            hidden_states,
            intermediate_tensors,
            inputs_embeds,
            spec_step_idx,
        )

    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _outer_names(self) -> set[str]:
        """Parameters named like the target's (embedding, its norm, the LDM boundary,
        the output head): loaded from the target's tensors of the export."""
        return {
            n for n in dict(self.named_parameters()) if not n.startswith("model.mtp")
        }

    def _ours(self, weights, keep: set[str]):
        """Export names -> this module's names: ``mtp.layers.<d>.blocks.<j>.<tail>`` ->
        ``model.mtp_blocks.<n + d * nb + j>.<tail>``, ``mtp.*`` -> ``model.mtp.*``, the
        names in ``keep`` as they are; the rest is dropped."""
        first, nb = self.config.mtp_first_layer, self.model.blocks_per_depth
        for name, w in weights:
            m = re.match(r"mtp\.layers\.(\d+)\.blocks\.(\d+)\.(.*)", name)
            if m:
                i = first + int(m.group(1)) * nb + int(m.group(2))
                yield f"model.mtp_blocks.{i}.{m.group(3)}", w
            elif name.startswith("mtp."):
                yield "model." + name, w
            elif name in keep:
                yield name, w

    def refit_names_from_target(self, target: nn.Module) -> set[str]:
        """The target tensor names whose drafter copy is a separate parameter (not
        shared with the target by the proposer, unlike the embedding / output head)."""
        tp = dict(target.named_parameters())
        return {
            n
            for n, p in self.named_parameters()
            if not n.startswith("model.mtp") and tp.get(n) is not p
        }

    @torch.no_grad()
    def refit_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if getattr(self, "_refit_ptrs", None) is None:
            self.begin_refit()
        loaded = self._load(self._ours(weights, self._outer_names()), refit=True)
        self._refit_loaded |= loaded
        return loaded

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = self._load(self._ours(weights, self._outer_names()), refit=False)
        if self.config.tie_word_embeddings:
            loaded.add("lm_head.weight")
        missing = sorted(set(dict(self.named_parameters())) - loaded)
        if missing:
            raise ValueError(
                f"MTP parameters missing in the checkpoint: {missing[:10]}"
            )
        return loaded
