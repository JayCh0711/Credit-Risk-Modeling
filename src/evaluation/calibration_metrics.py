"""
Calibration Metrics for Credit Risk Models
===========================================

Measures how well predicted probabilities match
actual default rates. Critical for PD estimation.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_logger
from src.utils.constants import PerformanceThresholds

logger = get_logger(__name__)


@dataclass
class CalibrationReport:
    """Container for calibration metrics."""
    brier_score: float
    brier_skill_score: float
    log_loss: float
    hosmer_lemeshow_statistic: float
    hosmer_lemeshow_pvalue: float
    calibration_table: pd.DataFrame
    mean_predicted: float
    mean_actual: float
    calibration_slope: float
    calibration_intercept: float
    passed_thresholds: Dict[str, bool]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "brier_score": self.brier_score,
            "brier_skill_score": self.brier_skill_score,
            "log_loss": self.log_loss,
            "hosmer_lemeshow_statistic": self.hosmer_lemeshow_statistic,
            "hosmer_lemeshow_pvalue": self.hosmer_lemeshow_pvalue,
            "mean_predicted": self.mean_predicted,
            "mean_actual": self.mean_actual,
            "calibration_slope": self.calibration_slope,
            "calibration_intercept": self.calibration_intercept,
            "passed_all_thresholds": all(self.passed_thresholds.values())
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        status = "PASSED" if all(self.passed_thresholds.values()) else "FAILED"
        return (
            f"Calibration Report [{status}]\n"
            f"  Brier Score: {self.brier_score:.4f}\n"
            f"  Log Loss: {self.log_loss:.4f}\n"
            f"  H-L Test p-value: {self.hosmer_lemeshow_pvalue:.4f}\n"
            f"  Mean Predicted: {self.mean_predicted:.4f}\n"
            f"  Mean Actual: {self.mean_actual:.4f}"
        )


class CalibrationAnalyzer:
    """
    Analyzer for model calibration performance.
    
    Calibration measures how well the predicted probabilities
    correspond to actual observed default rates.
    
    A well-calibrated model should have:
    - Predicted PD ≈ Actual default rate in each bin
    - Hosmer-Lemeshow test p-value > 0.05
    - Brier score close to 0
    
    Example:
        >>> analyzer = CalibrationAnalyzer()
        >>> report = analyzer.analyze(y_true, y_proba)
        >>> print(report.summary())
    """
    
    def __init__(
        self,
        max_brier_score: float = PerformanceThresholds.MAX_BRIER_SCORE,
        n_bins: int = 10
    ):
        """
        Initialize analyzer.
        
        Args:
            max_brier_score: Maximum acceptable Brier score
            n_bins: Number of bins for calibration analysis
        """
        self.max_brier_score = max_brier_score
        self.n_bins = n_bins
        
        logger.info(f"CalibrationAnalyzer initialized | max_brier={max_brier_score}")
    
    def analyze(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> CalibrationReport:
        """
        Perform comprehensive calibration analysis.
        
        Args:
            y_true: True labels (0/1)
            y_proba: Predicted probabilities
            
        Returns:
            CalibrationReport with all metrics
        """
        logger.info("Running calibration analysis...")
        
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        
        # Brier score
        brier_score = self._calculate_brier_score(y_true, y_proba)
        
        # Brier skill score (compared to baseline)
        baseline_prob = y_true.mean()
        baseline_brier = self._calculate_brier_score(
            y_true, np.full_like(y_proba, baseline_prob)
        )
        brier_skill_score = 1 - (brier_score / baseline_brier) if baseline_brier > 0 else 0
        
        # Log loss
        log_loss = self._calculate_log_loss(y_true, y_proba)
        
        # Hosmer-Lemeshow test
        hl_stat, hl_pvalue = self._hosmer_lemeshow_test(y_true, y_proba)
        
        # Calibration table
        calibration_table = self._calculate_calibration_table(y_true, y_proba)
        
        # Mean predicted vs actual
        mean_predicted = y_proba.mean()
        mean_actual = y_true.mean()
        
        # Calibration slope and intercept
        slope, intercept = self._calculate_calibration_curve(y_true, y_proba)
        
        # Check thresholds
        passed_thresholds = {
            "brier_score": brier_score <= self.max_brier_score,
            "hosmer_lemeshow": hl_pvalue > 0.05,  # Not significant = good calibration
            "mean_calibration": abs(mean_predicted - mean_actual) < 0.05
        }
        
        report = CalibrationReport(
            brier_score=brier_score,
            brier_skill_score=brier_skill_score,
            log_loss=log_loss,
            hosmer_lemeshow_statistic=hl_stat,
            hosmer_lemeshow_pvalue=hl_pvalue,
            calibration_table=calibration_table,
            mean_predicted=mean_predicted,
            mean_actual=mean_actual,
            calibration_slope=slope,
            calibration_intercept=intercept,
            passed_thresholds=passed_thresholds
        )
        
        logger.info(
            f"Calibration analysis complete: "
            f"Brier={brier_score:.4f}, H-L p={hl_pvalue:.4f}"
        )
        
        return report
    
    def _calculate_brier_score(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> float:
        """Calculate Brier score."""
        return np.mean((y_proba - y_true) ** 2)
    
    def _calculate_log_loss(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        eps: float = 1e-15
    ) -> float:
        """Calculate log loss."""
        y_proba = np.clip(y_proba, eps, 1 - eps)
        return -np.mean(
            y_true * np.log(y_proba) + (1 - y_true) * np.log(1 - y_proba)
        )
    
    def _hosmer_lemeshow_test(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        n_bins: int = 10
    ) -> Tuple[float, float]:
        """
        Perform Hosmer-Lemeshow goodness-of-fit test.
        
        Tests if predicted probabilities match observed rates.
        
        H0: Model is well-calibrated
        H1: Model is not well-calibrated
        
        Returns:
            Tuple of (test statistic, p-value)
        """
        # Create bins
        df = pd.DataFrame({'y': y_true, 'p': y_proba})
        
        try:
            df['bin'] = pd.qcut(df['p'], q=n_bins, duplicates='drop')
        except ValueError:
            # If quantiles fail, use equal-width bins
            df['bin'] = pd.cut(df['p'], bins=n_bins, duplicates='drop')
        
        # Calculate observed and expected per bin
        bin_stats = df.groupby('bin', observed=True).agg(
            n=('y', 'count'),
            observed_events=('y', 'sum'),
            expected_prob=('p', 'mean')
        ).reset_index()
        
        bin_stats['expected_events'] = bin_stats['n'] * bin_stats['expected_prob']
        bin_stats['observed_non_events'] = bin_stats['n'] - bin_stats['observed_events']
        bin_stats['expected_non_events'] = bin_stats['n'] * (1 - bin_stats['expected_prob'])
        
        # Calculate chi-square statistic
        hl_stat = 0
        
        for _, row in bin_stats.iterrows():
            if row['expected_events'] > 0:
                hl_stat += (row['observed_events'] - row['expected_events'])**2 / row['expected_events']
            if row['expected_non_events'] > 0:
                hl_stat += (row['observed_non_events'] - row['expected_non_events'])**2 / row['expected_non_events']
        
        # Degrees of freedom = n_bins - 2
        df_chi = len(bin_stats) - 2
        
        if df_chi > 0:
            p_value = 1 - stats.chi2.cdf(hl_stat, df_chi)
        else:
            p_value = 1.0
        
        return hl_stat, p_value
    
    def _calculate_calibration_table(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculate calibration table by probability bins.
        
        Returns:
            DataFrame with calibration statistics per bin
        """
        df = pd.DataFrame({'y': y_true, 'p': y_proba})
        
        try:
            df['bin'] = pd.qcut(df['p'], q=self.n_bins, duplicates='drop')
        except ValueError:
            df['bin'] = pd.cut(df['p'], bins=self.n_bins, duplicates='drop')
        
        calibration = df.groupby('bin', observed=True).agg(
            count=('y', 'count'),
            n_defaults=('y', 'sum'),
            avg_predicted_pd=('p', 'mean'),
            min_predicted_pd=('p', 'min'),
            max_predicted_pd=('p', 'max')
        ).reset_index()
        
        calibration['actual_default_rate'] = calibration['n_defaults'] / calibration['count']
        calibration['calibration_error'] = (
            calibration['avg_predicted_pd'] - calibration['actual_default_rate']
        )
        calibration['abs_calibration_error'] = calibration['calibration_error'].abs()
        
        return calibration
    
    def _calculate_calibration_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Tuple[float, float]:
        """
        Calculate calibration curve slope and intercept.
        
        Perfect calibration: slope=1, intercept=0
        """
        # Use calibration table for fitting
        cal_table = self._calculate_calibration_table(y_true, y_proba)
        
        if len(cal_table) < 2:
            return 1.0, 0.0
        
        # Linear regression of actual vs predicted
        from scipy.stats import linregress
        
        result = linregress(
            cal_table['avg_predicted_pd'],
            cal_table['actual_default_rate']
        )
        
        return result.slope, result.intercept
    
    def plot_calibration_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> pd.DataFrame:
        """
        Generate data for calibration plot.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            DataFrame with calibration curve data
        """
        cal_table = self._calculate_calibration_table(y_true, y_proba)
        
        return cal_table[['avg_predicted_pd', 'actual_default_rate', 'count']].copy()