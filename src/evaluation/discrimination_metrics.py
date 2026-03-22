"""
Discrimination Metrics for Credit Risk Models
==============================================

Measures model's ability to distinguish between
good and bad borrowers. Required for regulatory reporting.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score

from src.utils.logger import get_logger
from src.utils.constants import PerformanceThresholds
from src.evaluation.metrics import (
    calculate_gini,
    calculate_ks_statistic,
    calculate_decile_metrics
)

logger = get_logger(__name__)


@dataclass
class DiscriminationReport:
    """Container for discrimination metrics."""
    auc: float
    gini: float
    ks_statistic: float
    ks_threshold: float
    accuracy_ratio: float
    decile_table: pd.DataFrame
    roc_curve_data: Dict[str, np.ndarray]
    passed_thresholds: Dict[str, bool]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "auc": self.auc,
            "gini": self.gini,
            "ks_statistic": self.ks_statistic,
            "ks_threshold": self.ks_threshold,
            "accuracy_ratio": self.accuracy_ratio,
            "passed_all_thresholds": all(self.passed_thresholds.values()),
            "threshold_checks": self.passed_thresholds
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        status = "PASSED" if all(self.passed_thresholds.values()) else "FAILED"
        return (
            f"Discrimination Report [{status}]\n"
            f"  AUC: {self.auc:.4f}\n"
            f"  Gini: {self.gini:.4f}\n"
            f"  KS: {self.ks_statistic:.4f}\n"
            f"  AR: {self.accuracy_ratio:.4f}"
        )


class DiscriminationAnalyzer:
    """
    Analyzer for model discrimination performance.
    
    Calculates metrics that measure how well the model
    separates good borrowers from bad borrowers.
    
    Key Metrics:
    - AUC (Area Under ROC Curve)
    - Gini Coefficient
    - KS Statistic
    - Accuracy Ratio
    
    Example:
        >>> analyzer = DiscriminationAnalyzer()
        >>> report = analyzer.analyze(y_true, y_proba)
        >>> print(report.summary())
    """
    
    def __init__(
        self,
        min_auc: float = PerformanceThresholds.MIN_AUC,
        min_gini: float = PerformanceThresholds.MIN_GINI,
        min_ks: float = PerformanceThresholds.MIN_KS
    ):
        """
        Initialize analyzer with thresholds.
        
        Args:
            min_auc: Minimum acceptable AUC
            min_gini: Minimum acceptable Gini
            min_ks: Minimum acceptable KS statistic
        """
        self.min_auc = min_auc
        self.min_gini = min_gini
        self.min_ks = min_ks
        
        logger.info(
            f"DiscriminationAnalyzer initialized | "
            f"min_auc={min_auc}, min_gini={min_gini}, min_ks={min_ks}"
        )
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> DiscriminationReport:
        """
        Perform comprehensive discrimination analysis.
        
        Args:
            y_true: True labels (0/1)
            y_proba: Predicted probabilities
            
        Returns:
            DiscriminationReport with all metrics
        """
        logger.info("Running discrimination analysis...")
        
        # Ensure numpy arrays
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        
        # Calculate core metrics
        auc = roc_auc_score(y_true, y_proba)
        gini = calculate_gini(y_true, y_proba)
        ks_stat, ks_threshold = calculate_ks_statistic(y_true, y_proba)
        
        # Calculate accuracy ratio
        accuracy_ratio = self._calculate_accuracy_ratio(y_true, y_proba)
        
        # Calculate decile table
        decile_table = calculate_decile_metrics(y_true, y_proba)
        
        # Get ROC curve data
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        roc_curve_data = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds
        }
        
        # Check thresholds
        passed_thresholds = {
            "auc": auc >= self.min_auc,
            "gini": gini >= self.min_gini,
            "ks": ks_stat >= self.min_ks
        }
        
        report = DiscriminationReport(
            auc=auc,
            gini=gini,
            ks_statistic=ks_stat,
            ks_threshold=ks_threshold,
            accuracy_ratio=accuracy_ratio,
            decile_table=decile_table,
            roc_curve_data=roc_curve_data,
            passed_thresholds=passed_thresholds
        )
        
        logger.info(f"Discrimination analysis complete: AUC={auc:.4f}, Gini={gini:.4f}, KS={ks_stat:.4f}")
        
        return report
    
    def _calculate_accuracy_ratio(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> float:
        """
        Calculate Accuracy Ratio (AR).
        
        AR = Gini / Gini_perfect
        For binary classification, Gini_perfect = 1, so AR = Gini
        
        In practice, AR is often computed as the ratio of the
        area between the model CAP curve and random model
        to the area between perfect model and random model.
        """
        # For binary classification, AR ≈ Gini
        return calculate_gini(y_true, y_proba)
    
    def calculate_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculate ROC curve data.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            DataFrame with ROC curve data
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        return pd.DataFrame({
            'threshold': thresholds,
            'fpr': fpr,
            'tpr': tpr,
            'specificity': 1 - fpr
        })
    
    def calculate_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculate Precision-Recall curve data.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            DataFrame with PR curve data
        """
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        
        # Align arrays (precision_recall_curve returns n+1 precision/recall values)
        return pd.DataFrame({
            'threshold': np.append(thresholds, 1),
            'precision': precision,
            'recall': recall
        })
    
    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        method: str = "youden"
    ) -> Tuple[float, Dict[str, float]]:
        """
        Find optimal classification threshold.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            method: Method to use ('youden', 'f1', 'cost')
            
        Returns:
            Tuple of (optimal_threshold, metrics_at_threshold)
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        if method == "youden":
            # Youden's J statistic: maximize (sensitivity + specificity - 1)
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
            
        elif method == "f1":
            # Maximize F1 score
            f1_scores = []
            for thresh in thresholds:
                y_pred = (y_proba >= thresh).astype(int)
                f1 = 2 * np.sum((y_pred == 1) & (y_true == 1)) / (
                    np.sum(y_pred) + np.sum(y_true)
                )
                f1_scores.append(f1)
            optimal_idx = np.argmax(f1_scores)
            
        else:
            # Default to Youden
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
        
        optimal_threshold = thresholds[optimal_idx]
        
        # Calculate metrics at optimal threshold
        y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        metrics = {
            "threshold": optimal_threshold,
            "tpr": tpr[optimal_idx],
            "fpr": fpr[optimal_idx],
            "precision": precision_score(y_true, y_pred_optimal),
            "recall": recall_score(y_true, y_pred_optimal),
            "f1": f1_score(y_true, y_pred_optimal)
        }
        
        return optimal_threshold, metrics
    
    def compare_models(
        self,
        y_true: np.ndarray,
        model_probas: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Compare discrimination metrics across multiple models.
        
        Args:
            y_true: True labels
            model_probas: Dictionary of model_name -> probabilities
            
        Returns:
            DataFrame with comparison
        """
        results = []
        
        for model_name, y_proba in model_probas.items():
            report = self.analyze(y_true, y_proba)
            
            results.append({
                "model": model_name,
                "auc": report.auc,
                "gini": report.gini,
                "ks_statistic": report.ks_statistic,
                "accuracy_ratio": report.accuracy_ratio,
                "passed_all": all(report.passed_thresholds.values())
            })
        
        return pd.DataFrame(results).sort_values("auc", ascending=False)