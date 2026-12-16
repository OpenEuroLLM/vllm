# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight transfer into the oellm_ambitious model by in-place refit (RL).

The stock NCCL engine reloads through the layerwise reload lifecycle, which puts every
layer on the meta device, waits for all of its parameters and runs the post-load
processing again. oellm_ambitious does not fit that lifecycle:

- its loader is strict (every parameter, one pass) and the Engram tables live in host
  memory outside the parameter set (frozen in RL, never sent);
- the forward keeps derived copies of weights (fp32 router / phi copies, the Engram gate
  products, fused in-projection views, the fp8 expert scales) that CUDA graphs captured
  by address.

These engines therefore hand the received tensors to the model's
``begin_refit`` / ``refit_weights`` / ``finish_refit``, which copy into the existing
storage and rebuild the derived copies in place. Two transports:

- ``oellm_nccl``: the dense NCCL broadcast of the stock engine (packed or one by one),
  same handshake and trainer engine; only the apply step differs.
- ``oellm_disk``: safetensors files written by the trainer to a shared file system;
  the update info names the directory (and optionally the files). No process group.

MTP drafter (speculative decoding with ``method: mtp``): the drafter is a separate
module of the spec-decode proposer. The worker hands the engine a getter for it
(``attach_draft_model``); within the same update session the ``mtp.*`` tensors go to the
drafter's in-place refit, and the drafter's own copies of target tensors (the embedding
norm, the LDM boundary; the embedding and the output head are shared with the target)
are refit from the target's names as well. Without a drafter, ``mtp.*`` tensors are
skipped with a warning. The stock separate draft session (``start_draft_weight_update``)
is not supported by these engines.

DFlash / DSpark drafter (``method: dflash`` / ``dspark``, a separate post-hoc
checkpoint): its tensors travel as ``dspark.<checkpoint name>`` (the names of its own
model.safetensors) in the same kind of session, e.g. a drafter-only push of a
re-trained drafter (scripts/posttrain/drafter/push_drafter.py).
``_DraftCheckpointRefit`` loads them in place through the drafter's own
``load_weights`` and refreshes the fused context-KV buffers the draft step reads (a
copy of the k / v projections and k-norms of every layer).
"""

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from vllm.distributed.weight_transfer.base import (
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


def _refit_model(model: torch.nn.Module) -> torch.nn.Module:
    for name in ("begin_refit", "refit_weights", "finish_refit"):
        if not callable(getattr(model, name, None)):
            raise TypeError(
                f"{type(model).__name__} has no {name}(): the oellm weight transfer "
                "backends need a model with in-place refit (oellm_ambitious)"
            )
    return model


DRAFT_PREFIXES = ("mtp.", "dspark.")


class _DraftCheckpointRefit:
    """In-place refit of a drafter without its own refit API (DFlash / DSpark):
    ``dspark.<name>`` tensors are collected during the session and loaded at its end
    with one ``load_weights`` call (the checkpoint loader validates the set as a whole,
    e.g. a reduced-vocabulary DSpark needs its lm_head in the same call); the loader
    copies into the existing parameters. ``load_weights`` also rebuilds the fused
    context-KV buffers as new tensors: their values are copied back into the original
    storage (captured by the CUDA graphs) and the original tensors restored."""

    PREFIX = "dspark."
    BUFFERS = ("_fused_kv_weight", "_fused_kv_bias", "_k_norm_weights")

    def __init__(self, draft: torch.nn.Module) -> None:
        self.draft = draft
        self._ptrs: dict[str, int] | None = None
        self._pending: list[tuple[str, torch.Tensor]] = []

    @staticmethod
    def supports(draft) -> bool:
        inner = getattr(draft, "model", None)
        return callable(getattr(draft, "load_weights", None)) and callable(
            getattr(inner, "precompute_and_store_context_kv", None)
        )

    def begin_refit(self) -> None:
        self._ptrs = {n: p.data_ptr() for n, p in self.draft.named_parameters()}
        self._pending = []

    def refit_names_from_target(self, target) -> set[str]:
        return set()  # its shared embedding / output head are the target's tensors

    def refit_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self._ptrs is None:
            self.begin_refit()
        ours = [
            (n[len(self.PREFIX) :], w.clone())
            for n, w in weights
            if n.startswith(self.PREFIX)
        ]
        self._pending += ours
        return {n for n, _ in ours}

    @torch.no_grad()
    def finish_refit(self) -> dict[str, Any]:
        m = self.draft.model
        old = {k: getattr(m, k, None) for k in self.BUFFERS}
        n = len(self._pending)
        if self._pending:
            self.draft.load_weights(self._pending)
        self._pending = []
        refreshed = []
        for k, t in old.items():
            new = getattr(m, k, None)
            if t is None or new is None or new is t:
                continue
            t.copy_(new)
            setattr(m, k, t)
            refreshed.append(k)
        moved = [
            name
            for name, p in self.draft.named_parameters()
            if self._ptrs is not None
            and self._ptrs.get(name) not in (None, p.data_ptr())
        ]
        self._ptrs = None
        if moved:
            raise RuntimeError(f"drafter refit moved parameter storage: {moved[:5]}")
        return {"tensors": n, "refreshed": refreshed}


class _OellmRefitRouter:
    """The in-place refit of the target and, when the server runs MTP speculative
    decoding, of its drafter: ``mtp.*`` -> drafter, the rest -> target (+ the drafter's
    unshared copies of target tensors)."""

    # the oellm engines route mtp.* inside the main session instead
    supports_draft_weight_update = False

    def _init_router(self, model) -> None:
        self.refit_model = _refit_model(model)
        self._draft_getter: Callable[[], Any] | None = None
        self._draft = None  # the drafter of the active session (None: no MTP drafter)
        self._draft_shared: set[str] = set()
        self._mtp_skipped = 0

    def attach_draft_model(self, getter: Callable[[], Any]) -> None:
        """``getter()`` -> the spec-decode drafter module (or None); resolved at the
        start of every update session (the proposer may wrap / build it late)."""
        self._draft_getter = getter

    def _resolve_draft(self):
        draft = self._draft_getter() if self._draft_getter is not None else None
        if draft is None:
            return None
        if callable(getattr(draft, "refit_weights", None)):
            return _refit_model(draft)
        if _DraftCheckpointRefit.supports(draft):
            return _DraftCheckpointRefit(draft)
        return None

    def start_weight_update(self) -> None:
        self.refit_model.begin_refit()
        self._draft = self._resolve_draft()
        self._mtp_skipped = 0
        if self._draft is not None:
            self._draft.begin_refit()
            self._draft_shared = set(
                self._draft.refit_names_from_target(self.refit_model)
            )

    def refit_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        main: list[tuple[str, torch.Tensor]] = []
        draft: list[tuple[str, torch.Tensor]] = []
        for name, w in weights:
            if name.startswith(DRAFT_PREFIXES):
                if self._draft is not None:
                    draft.append((name, w))
                else:
                    self._mtp_skipped += 1
                continue
            main.append((name, w))
            if self._draft is not None and name in self._draft_shared:
                draft.append((name, w))
        loaded = self.refit_model.refit_weights(main) if main else set()
        if draft:
            assert self._draft is not None
            loaded |= {"draft:" + n for n in self._draft.refit_weights(draft)}
        return loaded

    def finish_weight_update(self) -> None:
        summary = self.refit_model.finish_refit()
        if self._draft is not None:
            summary = {**summary, "draft": self._draft.finish_refit()}
        if self._mtp_skipped:
            summary = {**summary, "mtp_skipped": self._mtp_skipped}
            logger.warning(
                "oellm refit: %d drafter tensors skipped (no matching drafter here)",
                self._mtp_skipped,
            )
        self._draft = None
        logger.info("oellm refit finished: %s", summary)


class OellmNCCLWeightTransferEngine(_OellmRefitRouter, NCCLWeightTransferEngine):
    """The dense NCCL broadcast, applied by the model's in-place refit."""

    def __init__(self, config, vllm_config, device, model) -> None:
        super().__init__(config, vllm_config, device, model)
        self._init_router(model)

    def receive_weights(self, update_info) -> None:
        # the stock receive with model.load_weights swapped for the refit
        load = self.model.load_weights
        self.model.load_weights = self.refit_weights
        try:
            super().receive_weights(update_info)
        finally:
            self.model.load_weights = load


@dataclass
class OellmDiskWeightTransferInitInfo(WeightTransferInitInfo):
    """No rendezvous: the files are on a shared file system."""


@dataclass
class OellmDiskWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """``path``: a directory of safetensors files (an HF export's layout: either a
    ``model.safetensors.index.json`` or ``*.safetensors``); ``files``: a subset of them
    (relative names), all by default."""

    path: str
    files: list[str] = field(default_factory=list)


def _disk_files(info: OellmDiskWeightTransferUpdateInfo) -> list[str]:
    if info.files:
        return [os.path.join(info.path, f) for f in info.files]
    index = os.path.join(info.path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
    else:
        names = sorted(f for f in os.listdir(info.path) if f.endswith(".safetensors"))
    if not names:
        raise FileNotFoundError(f"{info.path}: no safetensors files")
    return [os.path.join(info.path, n) for n in names]


class OellmDiskWeightTransferEngine(_OellmRefitRouter, WeightTransferEngine):
    """Refit from safetensors files the trainer wrote (one tensor at a time)."""

    init_info_cls = OellmDiskWeightTransferInitInfo
    update_info_cls = OellmDiskWeightTransferUpdateInfo

    def __init__(self, config, vllm_config, device, model) -> None:
        super().__init__(config, vllm_config, device, model)
        self._init_router(model)

    def init_transfer_engine(self, init_info) -> None:
        pass

    def receive_weights(self, update_info: OellmDiskWeightTransferUpdateInfo) -> None:
        from safetensors import safe_open

        n = 0
        for path in _disk_files(update_info):
            with safe_open(path, framework="pt", device=str(self.device)) as f:
                for key in f.keys():  # noqa: SIM118 (safe_open has no __iter__)
                    self.refit_weights([(key, f.get_tensor(key))])
                    n += 1
        logger.info("oellm disk refit: %d tensors from %s", n, update_info.path)

    def shutdown(self) -> None:
        pass


@dataclass
class OellmNCCLTrainerInitInfo(NCCLTrainerInitInfo):
    """Trainer-side init info of ``oellm_nccl`` (the stock NCCL trainer engine)."""

    backend: ClassVar[str] = "oellm_nccl"


class OellmNCCLTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):
    init_info_cls = OellmNCCLTrainerInitInfo


def oellm_disk_update_payload(
    path: str, files: list[str] | None = None
) -> dict[str, Any]:
    """The ``update_info`` of one ``oellm_disk`` round (for /update_weights)."""
    return {"path": str(path), "files": list(files or [])}
