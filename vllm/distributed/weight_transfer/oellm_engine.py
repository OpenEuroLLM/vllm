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
        if draft is None or not callable(getattr(draft, "refit_weights", None)):
            return None
        return _refit_model(draft)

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
            if name.startswith("mtp."):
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
                "oellm refit: %d mtp.* tensors skipped (no MTP drafter here)",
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
