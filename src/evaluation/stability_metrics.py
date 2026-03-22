"""
Stability Metrics for Credit Risk Models
=========================================

Measures model stability over time or across populations.
Required for ongoing model monitoring (SR 11-7).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.constants import PerformanceThresholds

logger = get_logger(__name__)


@dataclass
class StabilityReport:
    """Container for stability metrics."""
    psi: float
    psi_interpretation: str
    bin_level_psi: pd.DataFrame
    feature_psi: Optional[Dict[str, float]] = None
    passed_threshold: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "psi": self.psi,
            "psi_interpretation": self.psi_interpretation,
            "passed_threshold": self.passed_threshold,
            "feature_psi": self.feature_psi
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        status = "PASSED" if self.passed_threshold else "FAILED"
        return (
            f"Stability Report [{status}]\n"
            f"  PSI: {self.psi:.4f} ({self.psi_interpretation})"
        )


class StabilityAnalyzer:
    """
    Analyzer for model and population stability.
    
    Key Metrics:
    - PSI (Population Stability Index): Measures shift in score distribution
    - CSI (Characteristic Stability Index): Measures shift in feature distributions
    
    PSI Interpretation:
    - PSI < 0.10: No significant change
    - 0.10 <= PSI < 0.25: Moderate change, investigation needed
    - PSI >= 0.25: Significant change, model review required
    
    Example:
        >>> analyzer = StabilityAnalyzer()
        >>> psi = analyzer.calculate_psi(baseline_scores, current_scores)
    """
    
    PSI_GREEN = PerformanceThresholds.MAX_PSI  # 0.10
    PSI_YELLOW = PerformanceThresholds.MAX_PSI_MODERATE  # 0.25
    
    def __init__(
        self,
        n_bins: int = 10,
        max_psi: float = PerformanceThresholds.MAX_PSI
    ):
        """
        Initialize analyzer.
        
        Args:
            n_bins: Number of bins for PSI calculation
            max_psi: Maximum acceptable PSI
        """
        self.n_bins = n_bins
        self.max_psi = max_psi
        
        logger.info(f"StabilityAnalyzer initialized | max_psi={max_psi}")
    
    def calculate_psi(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        n_bins: Optional[int] = None
    ) -> StabilityReport:
        """
        Calculate Population Stability Index.
        
        PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)
        
        Args:
            baseline: Baseline distribution (development sample)
            current: Current distribution (validation/monitoring sample)
            n_bins: Number of bins (optional)
            
        Returns:
            StabilityReport with PSI metrics
        """
        if n_bins is None:
            n_bins = self.n_bins
        
        baseline = np.asarray(baseline)
        current = np.asarray(current)
        
        # Create bins from baseline
        _, bin_edges = pd.qcut(baseline, q=n_bins, retbins=True, duplicates='drop')
        
        # Ensure edges cover all values
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        # Calculate distributions
        baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
        current_counts, _ = np.histogram(current, bins=bin_edges)
        
        # Convert to percentages
        baseline_pct = baseline_counts / len(baseline)
        current_pct = current_counts / len(current)
        
        # Avoid division by zero
        eps = 1e-10
        baseline_pct = np.clip(baseline_pct, eps, None)
        current_pct = np.clip(current_pct, eps, None)
        
        # Calculate PSI per bin
        bin_psi = (current_pct - baseline_pct) * np.log(current_pct / baseline_pct)
        total_psi = np.sum(bin_psi)
        
        # Create bin-level DataFrame
        bin_df = pd.DataFrame({
            'bin': range(1, len(bin_psi) + 1),
            'bin_low': bin_edges[:-1],
            'bin_high': bin_edges[1:],
            'baseline_pct': baseline_pct,
            'current_pct': current_pct,
            'psi_contribution': bin_psi
        })
        
        # Interpret PSI
        if total_psi < self.PSI_GREEN:
            interpretation = "Stable - No significant change"
        elif total_psi < self.PSI_YELLOW:
            interpretation = "Moderate - Investigation recommended"
        else:
            interpretation = "Significant - Model review required"
        
        return StabilityReport(
            psi=total_psi,
            psi_interpretation=interpretation,
            bin_level_psi=bin_df,
            passed_threshold=total_psi <= self.max_psi
        )
    
    def calculate_csi(
        self,
        baseline_features: pd.DataFrame,
        current_features: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> Dict[str, StabilityReport]:
        """
        Calculate Characteristic Stability Index for features.
        
        CSI is PSI applied to individual features.
        
        Args:
            baseline_features: Baseline feature DataFrame
            current_features: Current feature DataFrame
            features: List of features to analyze
            
        Returns:
            Dictionary of feature -> StabilityReport
        """
        if features is None:
            features = baseline_features.columns.tolist()
        
        results = {}
        
        for feature in features:
            if feature not in baseline_features.columns or feature not in current_features.columns:
                continue
            
            try:
                baseline_vals = baseline_features[feature].dropna().values
                current_vals = current_features[feature].dropna().values
                
                if len(baseline_vals) > 0 and len(current_vals) > 0:
                    report = self.calculate_psi(baseline_vals, current_vals)
                    results[feature] = report
                    
            except Exception as e:
                logger.warning(f"CSI calculation failed for '{feature}': {str(e)}")
                continue
        
        return results
    
    def calculate_score_distribution_shift(
        self,
        baseline_scores: np.ndarray,
        current_scores: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate various distribution shift metrics.
        
        Args:
            baseline_scores: Baseline scores
            current_scores: Current scores
            
        Returns:
            Dictionary with shift metrics
        """
        baseline = np.asarray(baseline_scores)
        current = np.asarray(current_scores)
        
        return {
            "mean_shift": current.mean() - baseline.mean(),
            "mean_shift_pct": (current.mean() - baseline.mean()) / baseline.mean() * 100,
            "median_shift": np.median(current) - np.median(baseline),
            "std_ratio": current.std() / baseline.std() if baseline.std() > 0 else 1.0,
            "baseline_mean": baseline.mean(),
            "current_mean": current.mean(),
            "baseline_std": baseline.std(),
            "current_std": current.std(),
            "baseline_min": baseline.min(),
            "baseline_max": baseline.max(),
            "current_min": current.min(),
            "current_max": current.max()
        }
    
    def monitor_over_time(
        self,
        baseline: np.ndarray,
        time_series_data: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Monitor PSI over multiple time periods.
        
        Args:
            baseline: Baseline distribution
            time_series_data: Dictionary of period -> scores
            
        Returns:
            DataFrame with PSI over time
        """
        results = []
        
        for period, scores in time_series_data.items():
            report = self.calculate_psi(baseline, scores)
            results.append({
                'period': period,
                'psi': report.psi,
                'interpretation': report.psi_interpretation,
                'passed': report.passed_threshold
            })
        
        return pd.DataFrame(results)
    
    def get_psi_interpretation(self, psi: float) -> str:
        """Get interpretation for PSI value."""
        if psi < self.PSI_GREEN:
            return "GREEN - Stable"
        elif psi < self.PSI_YELLOW:
            return "YELLOW - Moderate shift"
        else:
            return "RED - Significant shift"