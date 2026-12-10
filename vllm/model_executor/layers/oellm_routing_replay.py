# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing replay for RL with threshold compression (oellm_ambitious, OellmMoE).

vLLM's routed-experts capture (``--enable-return-routed-experts``,
``fused_moe/routed_experts_capturer.py``) records every token's top-k expert ids
per MoE layer and returns them per completion. Megatron-RL forces those choices
in its router, so the trainer scores the experts the rollout actually used.

Most choices are not fragile: the trainer picks the same experts anyway. A choice
can flip only where the selection-score margin (the k-th selected minus the best
unselected selection score, expert bias included) is smaller than the numeric
difference between the engines. ``OELLM_ROUTING_REPLAY=threshold`` records a
(token, layer) only where that margin is below ``OELLM_ROUTING_REPLAY_TAU`` and
writes sentinel rows for the others; the response then carries just the recorded
entries (``encode``: a 2-D int32 ``.npy``, rows ``(position, layer, experts)``).

``OELLM_ROUTING_REPLAY``: ``off`` (default; the capture, if enabled, returns
everything), ``full`` (the stock dense ``[tokens, layers, k]`` array) or
``threshold``. The selection score is ``sigmoid(logit) + e_score_correction_bias``
(expert-bias balancing) or ``logit - qb_beta`` (quantile balancing).
"""

from __future__ import annotations

import os

import numpy as np
import torch

MODE = os.environ.get("OELLM_ROUTING_REPLAY", "off")
TAU = float(os.environ.get("OELLM_ROUTING_REPLAY_TAU", "0.02"))
# written into the int32 capture buffer; the uint8 / uint16 snapshot wraps it
# to its max value
SENTINEL = 65535
assert MODE in ("off", "full", "threshold"), MODE


def selection_scores(moe, gating_output: torch.Tensor) -> torch.Tensor:
    logits = gating_output.float()
    if moe.quantile:
        return logits - moe.qb_beta.float()
    return torch.sigmoid(logits) + moe.e_score_correction_bias.float()


def selection_margin(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """k-th selected minus best unselected selection score, per token."""
    if topk >= scores.shape[-1]:
        return torch.full(scores.shape[:-1], float("inf"), device=scores.device)
    v = torch.topk(scores, topk + 1, dim=-1).values
    return v[..., topk - 1] - v[..., topk]


def note_margin(moe, gating_output: torch.Tensor, topk: int) -> None:
    """Called by OellmMoE._route: keep this step's margins for the capture wrapper."""
    if MODE == "threshold":
        moe._replay_margin = selection_margin(
            selection_scores(moe, gating_output), topk
        )


class _MarginCapture:
    """Wraps the router's capture_fn: rows with margin >= TAU become sentinel rows."""

    def __init__(self, capture_fn, moe) -> None:
        self.capture_fn = capture_fn
        self.moe = moe

    def __call__(self, topk_ids: torch.Tensor) -> None:
        margin = getattr(self.moe, "_replay_margin", None)
        if margin is not None and margin.shape[0] == topk_ids.shape[0]:
            keep = (margin < TAU).unsqueeze(-1)
            sentinel = torch.full_like(topk_ids, SENTINEL)
            topk_ids = torch.where(keep, topk_ids, sentinel)
        self.capture_fn(topk_ids)


def install(moe) -> None:
    """Called by OellmMoE.forward: wrap the bound capture callback once (threshold
    mode)."""
    if MODE != "threshold":
        return
    router = getattr(getattr(moe, "experts", None), "router", None)
    if router is None:
        return
    fn = getattr(router, "capture_fn", None)
    if fn is not None and not isinstance(fn, _MarginCapture):
        router.capture_fn = _MarginCapture(fn, moe)


def sparse_rows(dense: np.ndarray) -> np.ndarray:
    """[tokens, layers, k] -> int32 rows (position, layer, experts) of the recorded
    choices. Rows whose k ids are all equal are not recorded: the sentinel of
    threshold mode, and layers without an MoE (never written, zeros)."""
    dense = np.asarray(dense)
    if dense.ndim != 3:
        raise ValueError(
            f"routed experts must be [tokens, layers, k], got {dense.shape}"
        )
    valid = (
        (dense != dense[..., :1]).any(-1)
        if dense.shape[-1] > 1
        else dense[..., 0] != SENTINEL
    )
    pos, layer = np.nonzero(valid)
    out = np.empty((len(pos), 2 + dense.shape[-1]), dtype=np.int32)
    out[:, 0], out[:, 1] = pos, layer
    out[:, 2:] = dense[pos, layer]
    return out


def encode(routed_experts: np.ndarray | None) -> str | None:
    """The completion's ``routed_experts`` field: dense ``.npy`` (stock) or, in
    threshold mode, the recorded rows only."""
    if routed_experts is None:
        return None
    from vllm.utils.serial_utils import numpy2base64

    if MODE == "threshold":
        return numpy2base64(sparse_rows(routed_experts))
    return numpy2base64(routed_experts)
