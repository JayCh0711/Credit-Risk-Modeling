"""
Evaluation Module
=================

Comprehensive model evaluation for credit risk models.
Includes discrimination, calibration, and stability metrics.
"""

from src.evaluation.metrics import (
    calculate_basic_metrics,
    calculate_confusion_matrix_metrics,
    calculate_gini,
    calculate_ks_statistic,
    calculate_decile_metrics,
    calculate_lift_chart_data,
    calculate_gains_chart_data,
)

from src.evaluation.discrimination_metrics import (
    DiscriminationAnalyzer,
    DiscriminationReport,
)

from src.evaluation.calibration_metrics import (
    CalibrationAnalyzer,
    CalibrationReport,
)

from src.evaluation.stability_metrics import (
    StabilityAnalyzer,
    StabilityReport,
)

from src.evaluation.model_evaluator import (
    ModelEvaluator,
    ModelEvaluationReport,
)

__all__ = [
    # Basic metrics
    "calculate_basic_metrics",
    "calculate_confusion_matrix_metrics",
    "calculate_gini",
    "calculate_ks_statistic",
    "calculate_decile_metrics",
    "calculate_lift_chart_data",
    "calculate_gains_chart_data",
    # Discrimination
    "DiscriminationAnalyzer",
    "DiscriminationReport",
    # Calibration
    "CalibrationAnalyzer",
    "CalibrationReport",
    # Stability
    "StabilityAnalyzer",
    "StabilityReport",
    # Comprehensive evaluator
    "ModelEvaluator",
    "ModelEvaluationReport",
]