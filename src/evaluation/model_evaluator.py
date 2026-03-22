"""
Comprehensive Model Evaluator
==============================

Combines all evaluation metrics into a single interface.
Generates regulatory-compliant evaluation reports.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.helpers import ensure_directory
from src.evaluation.metrics import (
    calculate_basic_metrics,
    calculate_confusion_matrix_metrics,
    calculate_decile_metrics
)
from src.evaluation.discrimination_metrics import DiscriminationAnalyzer, DiscriminationReport
from src.evaluation.calibration_metrics import CalibrationAnalyzer, CalibrationReport
from src.evaluation.stability_metrics import StabilityAnalyzer, StabilityReport

logger = get_logger(__name__)


@dataclass
class ModelEvaluationReport:
    """Comprehensive model evaluation report."""
    
    model_name: str
    evaluation_date: datetime
    dataset_name: str
    n_samples: int
    n_defaults: int
    default_rate: float
    
    # Metric reports
    basic_metrics: Dict[str, float]
    confusion_metrics: Dict[str, Any]
    discrimination_report: DiscriminationReport
    calibration_report: CalibrationReport
    stability_report: Optional[StabilityReport]
    decile_table: pd.DataFrame
    
    # Overall assessment
    passed_all_checks: bool
    failed_checks: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "evaluation_date": self.evaluation_date.isoformat(),
            "dataset_name": self.dataset_name,
            "n_samples": self.n_samples,
            "n_defaults": self.n_defaults,
            "default_rate": self.default_rate,
            "basic_metrics": self.basic_metrics,
            "discrimination": self.discrimination_report.to_dict(),
            "calibration": self.calibration_report.to_dict(),
            "stability": self.stability_report.to_dict() if self.stability_report else None,
            "passed_all_checks": self.passed_all_checks,
            "failed_checks": self.failed_checks
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        status = "PASSED" if self.passed_all_checks else "FAILED"
        
        summary = f"""
{'='*60}
MODEL EVALUATION REPORT
{'='*60}
Model: {self.model_name}
Date: {self.evaluation_date.strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {self.dataset_name}
Samples: {self.n_samples:,} (Default Rate: {self.default_rate:.2%})
{'='*60}

OVERALL STATUS: {status}

DISCRIMINATION METRICS:
  AUC:  {self.discrimination_report.auc:.4f}
  Gini: {self.discrimination_report.gini:.4f}
  KS:   {self.discrimination_report.ks_statistic:.4f}

CALIBRATION METRICS:
  Brier Score: {self.calibration_report.brier_score:.4f}
  H-L p-value: {self.calibration_report.hosmer_lemeshow_pvalue:.4f}
"""
        
        if self.stability_report:
            summary += f"""
STABILITY METRICS:
  PSI: {self.stability_report.psi:.4f} ({self.stability_report.psi_interpretation})
"""
        
        if self.failed_checks:
            summary += f"""
FAILED CHECKS:
"""
            for check in self.failed_checks:
                summary += f"  - {check}\n"
        
        summary += "=" * 60
        
        return summary


class ModelEvaluator:
    """
    Comprehensive model evaluator for credit risk models.
    
    Combines discrimination, calibration, and stability analysis
    into a single evaluation workflow.
    
    Example:
        >>> evaluator = ModelEvaluator()
        >>> report = evaluator.evaluate(
        ...     model_name="pd_model",
        ...     y_true=y_test,
        ...     y_proba=predictions,
        ...     dataset_name="test_set"
        ... )
        >>> print(report.summary())
    """
    
    def __init__(
        self,
        discrimination_analyzer: Optional[DiscriminationAnalyzer] = None,
        calibration_analyzer: Optional[CalibrationAnalyzer] = None,
        stability_analyzer: Optional[StabilityAnalyzer] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            discrimination_analyzer: Optional custom analyzer
            calibration_analyzer: Optional custom analyzer
            stability_analyzer: Optional custom analyzer
        """
        self.discrimination_analyzer = discrimination_analyzer or DiscriminationAnalyzer()
        self.calibration_analyzer = calibration_analyzer or CalibrationAnalyzer()
        self.stability_analyzer = stability_analyzer or StabilityAnalyzer()
        
        logger.info("ModelEvaluator initialized")
    
    def evaluate(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        y_pred: Optional[np.ndarray] = None,
        dataset_name: str = "evaluation_set",
        baseline_proba: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> ModelEvaluationReport:
        """
        Perform comprehensive model evaluation.
        
        Args:
            model_name: Name of the model
            y_true: True labels
            y_proba: Predicted probabilities
            y_pred: Predicted labels (optional, will use threshold)
            dataset_name: Name of dataset being evaluated
            baseline_proba: Baseline probabilities for stability (optional)
            threshold: Classification threshold
            
        Returns:
            ModelEvaluationReport with all metrics
        """
        logger.info(f"Evaluating model '{model_name}' on '{dataset_name}'...")
        
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        
        if y_pred is None:
            y_pred = (y_proba >= threshold).astype(int)
        
        # Dataset statistics
        n_samples = len(y_true)
        n_defaults = int(y_true.sum())
        default_rate = y_true.mean()
        
        # Basic metrics
        basic_metrics = calculate_basic_metrics(y_true, y_pred, y_proba)
        
        # Confusion matrix metrics
        confusion_metrics = calculate_confusion_matrix_metrics(y_true, y_pred)
        
        # Discrimination analysis
        discrimination_report = self.discrimination_analyzer.analyze(y_true, y_proba)
        
        # Calibration analysis
        calibration_report = self.calibration_analyzer.analyze(y_true, y_proba)
        
        # Stability analysis (if baseline provided)
        stability_report = None
        if baseline_proba is not None:
            stability_report = self.stability_analyzer.calculate_psi(
                baseline_proba, y_proba
            )
        
        # Decile table
        decile_table = calculate_decile_metrics(y_true, y_proba)
        
        # Check all thresholds
        failed_checks = []
        
        for check, passed in discrimination_report.passed_thresholds.items():
            if not passed:
                failed_checks.append(f"Discrimination: {check}")
        
        for check, passed in calibration_report.passed_thresholds.items():
            if not passed:
                failed_checks.append(f"Calibration: {check}")
        
        if stability_report and not stability_report.passed_threshold:
            failed_checks.append(f"Stability: PSI={stability_report.psi:.4f}")
        
        passed_all = len(failed_checks) == 0
        
        report = ModelEvaluationReport(
            model_name=model_name,
            evaluation_date=datetime.now(),
            dataset_name=dataset_name,
            n_samples=n_samples,
            n_defaults=n_defaults,
            default_rate=default_rate,
            basic_metrics=basic_metrics,
            confusion_metrics=confusion_metrics,
            discrimination_report=discrimination_report,
            calibration_report=calibration_report,
            stability_report=stability_report,
            decile_table=decile_table,
            passed_all_checks=passed_all,
            failed_checks=failed_checks
        )
        
        # Log result
        status = "PASSED" if passed_all else "FAILED"
        logger.info(
            f"Evaluation complete [{status}] | "
            f"AUC={discrimination_report.auc:.4f}, "
            f"Gini={discrimination_report.gini:.4f}, "
            f"Brier={calibration_report.brier_score:.4f}"
        )
        
        # Audit log
        audit_log(
            action="EVALUATE",
            entity="MODEL",
            entity_id=model_name,
            details=f"Status={status}, AUC={discrimination_report.auc:.4f}"
        )
        
        return report
    
    def compare_models(
        self,
        y_true: np.ndarray,
        model_predictions: Dict[str, np.ndarray],
        dataset_name: str = "comparison_set"
    ) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            y_true: True labels
            model_predictions: Dictionary of model_name -> probabilities
            dataset_name: Name of dataset
            
        Returns:
            DataFrame with model comparison
        """
        results = []
        
        for model_name, y_proba in model_predictions.items():
            report = self.evaluate(
                model_name=model_name,
                y_true=y_true,
                y_proba=y_proba,
                dataset_name=dataset_name
            )
            
            results.append({
                "model": model_name,
                "auc": report.discrimination_report.auc,
                "gini": report.discrimination_report.gini,
                "ks": report.discrimination_report.ks_statistic,
                "brier_score": report.calibration_report.brier_score,
                "log_loss": report.basic_metrics.get("log_loss", np.nan),
                "passed_all": report.passed_all_checks
            })
        
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values("auc", ascending=False)
        
        return comparison_df
    
    def export_report(
        self,
        report: ModelEvaluationReport,
        output_dir: str = "artifacts/reports"
    ) -> str:
        """
        Export evaluation report to files.
        
        Args:
            report: Evaluation report
            output_dir: Output directory
            
        Returns:
            Path to main report file
        """
        output_path = ensure_directory(output_dir)
        timestamp = report.evaluation_date.strftime("%Y%m%d_%H%M%S")
        
        # Export summary as text
        summary_path = output_path / f"{report.model_name}_evaluation_{timestamp}.txt"
        with open(summary_path, 'w') as f:
            f.write(report.summary())
        
        # Export decile table
        decile_path = output_path / f"{report.model_name}_decile_table_{timestamp}.csv"
        report.decile_table.to_csv(decile_path, index=False)
        
        # Export calibration table
        cal_path = output_path / f"{report.model_name}_calibration_{timestamp}.csv"
        report.calibration_report.calibration_table.to_csv(cal_path, index=False)
        
        logger.info(f"Evaluation report exported to {output_path}")
        
        return str(summary_path)