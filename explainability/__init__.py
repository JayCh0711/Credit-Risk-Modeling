"""
Explainability Module
=====================

Model explanation and reason code generation
for regulatory compliance (ECOA, Reg B, FCRA).
"""

from .shap_explainer import SHAPExplainer
from .reason_codes import (
    ReasonCodeGenerator,
    ReasonCode,
    ApplicationDecision,
    DEFAULT_REASON_MAPPING,
)

__all__ = [
    "SHAPExplainer",
    "ReasonCodeGenerator",
    "ReasonCode",
    "ApplicationDecision",
    "DEFAULT_REASON_MAPPING",
]