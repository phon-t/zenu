"""Zenu package. Heavy (torch) symbols load lazily so pure helpers in
zenu.dataset_schema can be imported without torch/transformers installed."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "ZenuEttin": ".modeling_zenu",
    "ZenuEttinConfig": ".modeling_zenu",
    "ZenuScratch": ".modeling_zenu",
    "ZenuScratchConfig": ".modeling_zenu",
    "build_model": ".modeling_zenu",
    "decision_native_loss": ".losses",
    "jsd_council_audit_weights": ".losses",
    "log_linear_teacher_pool": ".losses",
    "selective_thinking_target": ".losses",
    "skew_kl_distill_loss": ".losses",
    "aa_decision_score": ".metrics",
    "aa_paperclip_doc_score": ".metrics",
    "aa_symmetry_score": ".metrics",
    "selective_accuracy_curve": ".metrics",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
