"""
Backtesting Module for Credit Risk Models
==========================================

Implements out-of-time validation and performance backtesting.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.evaluation import (
    DiscriminationAnalyzer,
    StabilityAnalyzer,
    calculate_gini,
    calculate_ks_statistic
)
from sklearn.metrics import roc_auc_score

logger = get_logger(__name__)


@dataclass
class BacktestPeriodResult:
    """Results for a single backtest period."""
    period_name: str
    start_date: Optional[datetime]
    end_date: Optional[datetime]
    n_samples: int
    n_defaults: int
    default_rate: float
    auc: float
    gini: float
    ks: float
    psi: float
    passed: bool


@dataclass  
class BacktestReport:
    """Complete backtesting report."""
    model_name: str
    backtest_date: datetime
    n_periods: int
    period_results: List[BacktestPeriodResult]
    overall_auc: float
    auc_trend: str  # "stable", "improving", "degrading"
    psi_trend: str  # "stable", "increasing"
    recommendation: str
    
    def summary(self) -> str:
        """Generate backtest summary."""
        results_df = pd.DataFrame([
            {
                "Period": r.period_name,
                "Samples": r.n_samples,
                "Default Rate": f"{r.default_rate:.2%}",
                "AUC": f"{r.auc:.4f}",
                "Gini": f"{r.gini:.4f}",
                "KS": f"{r.ks:.4f}",
                "PSI": f"{r.psi:.4f}",
                "Passed": "✓" if r.passed else "✗"
            }
            for r in self.period_results
        ])
        
        return f"""
{'='*70}
BACKTESTING REPORT
{'='*70}
Model: {self.model_name}
Date: {self.backtest_date.strftime('%Y-%m-%d')}
Periods Tested: {self.n_periods}

PERIOD RESULTS:
{results_df.to_string(index=False)}

TRENDS:
  AUC Trend: {self.auc_trend}
  PSI Trend: {self.psi_trend}
  Overall AUC: {self.overall_auc:.4f}

RECOMMENDATION: {self.recommendation}
{'='*70}
"""


class Backtester:
    """
    Backtesting framework for credit risk models.
    
    Performs out-of-time validation across multiple periods
    to assess model stability and performance degradation.
    
    Example:
        >>> backtester = Backtester()
        >>> report = backtester.run_backtest(
        ...     model=model,
        ...     data=df,
        ...     date_column='application_date',
        ...     periods='monthly'
        ... )
    """
    
    def __init__(
        self,
        min_auc: float = 0.65,
        max_psi: float = 0.25,
        min_samples_per_period: int = 100
    ):
        """
        Initialize backtester.
        
        Args:
            min_auc: Minimum acceptable AUC per period
            max_psi: Maximum acceptable PSI per period
            min_samples_per_period: Minimum samples required per period
        """
        self.min_auc = min_auc
        self.max_psi = max_psi
        self.min_samples_per_period = min_samples_per_period
        
        self.stab_analyzer = StabilityAnalyzer()
        
        logger.info("Backtester initialized")
    
    def run_backtest(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        feature_columns: List[str],
        date_column: Optional[str] = None,
        periods: List[str] = None,
        period_column: Optional[str] = None,
        baseline_proba: Optional[np.ndarray] = None
    ) -> BacktestReport:
        """
        Run backtesting across multiple periods.
        
        Args:
            model: Trained model
            X: Features DataFrame
            y: Target Series
            feature_columns: List of feature columns to use
            date_column: Date column for time-based splitting
            periods: List of period labels (if not using dates)
            period_column: Column containing period labels
            baseline_proba: Baseline probabilities for PSI
            
        Returns:
            BacktestReport with all period results
        """
        logger.info(f"Running backtest for {model.model_name}...")
        
        # Determine periods
        if period_column and period_column in X.columns:
            period_groups = X.groupby(period_column)
            period_names = list(period_groups.groups.keys())
        elif periods:
            period_names = periods
            # Assume equal splits if no column provided
            n_per_period = len(X) // len(periods)
            period_groups = {
                p: X.iloc[i*n_per_period:(i+1)*n_per_period].index 
                for i, p in enumerate(periods)
            }
        else:
            # Default: split into 4 periods
            period_names = ['Q1', 'Q2', 'Q3', 'Q4']
            n_per_period = len(X) // 4
            period_groups = {
                p: X.iloc[i*n_per_period:(i+1)*n_per_period].index 
                for i, p in enumerate(period_names)
            }
        
        # Get baseline probabilities if not provided
        if baseline_proba is None:
            baseline_proba = model.predict_proba(X[feature_columns])[:, 1]
        
        # Run backtest for each period
        period_results = []
        
        for period_name in period_names:
            if period_column and period_column in X.columns:
                mask = X[period_column] == period_name
                X_period = X.loc[mask, feature_columns]
                y_period = y.loc[mask]
            else:
                idx = period_groups[period_name]
                X_period = X.loc[idx, feature_columns]
                y_period = y.loc[idx]
            
            if len(X_period) < self.min_samples_per_period:
                logger.warning(f"Period {period_name} has insufficient samples ({len(X_period)})")
                continue
            
            result = self._evaluate_period(
                model=model,
                X_period=X_period,
                y_period=y_period,
                period_name=period_name,
                baseline_proba=baseline_proba
            )
            
            period_results.append(result)
        
        # Calculate overall metrics
        overall_auc = np.mean([r.auc for r in period_results])
        
        # Determine trends
        auc_trend = self._determine_auc_trend(period_results)
        psi_trend = self._determine_psi_trend(period_results)
        
        # Generate recommendation
        recommendation = self._generate_recommendation(
            period_results, auc_trend, psi_trend
        )
        
        report = BacktestReport(
            model_name=model.model_name,
            backtest_date=datetime.now(),
            n_periods=len(period_results),
            period_results=period_results,
            overall_auc=overall_auc,
            auc_trend=auc_trend,
            psi_trend=psi_trend,
            recommendation=recommendation
        )
        
        audit_log(
            action="BACKTEST",
            entity="MODEL",
            entity_id=model.model_name,
            details=f"Periods: {len(period_results)}, Overall AUC: {overall_auc:.4f}"
        )
        
        return report
    
    def _evaluate_period(
        self,
        model: Any,
        X_period: pd.DataFrame,
        y_period: pd.Series,
        period_name: str,
        baseline_proba: np.ndarray
    ) -> BacktestPeriodResult:
        """Evaluate model on a single period."""
        
        # Get predictions
        y_proba = model.predict_proba(X_period)[:, 1]
        
        # Calculate metrics
        auc = roc_auc_score(y_period, y_proba)
        gini = calculate_gini(y_period, y_proba)
        ks, _ = calculate_ks_statistic(y_period, y_proba)
        
        # Calculate PSI against baseline
        psi_report = self.stab_analyzer.calculate_psi(baseline_proba, y_proba)
        
        # Check if passed
        passed = (auc >= self.min_auc) and (psi_report.psi <= self.max_psi)
        
        return BacktestPeriodResult(
            period_name=period_name,
            start_date=None,
            end_date=None,
            n_samples=len(y_period),
            n_defaults=int(y_period.sum()),
            default_rate=float(y_period.mean()),
            auc=auc,
            gini=gini,
            ks=ks,
            psi=psi_report.psi,
            passed=passed
        )
    
    def _determine_auc_trend(
        self,
        results: List[BacktestPeriodResult]
    ) -> str:
        """Determine AUC trend across periods."""
        if len(results) < 2:
            return "insufficient_data"
        
        aucs = [r.auc for r in results]
        
        # Simple linear trend
        x = np.arange(len(aucs))
        slope = np.polyfit(x, aucs, 1)[0]
        
        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "degrading"
        else:
            return "stable"
    
    def _determine_psi_trend(
        self,
        results: List[BacktestPeriodResult]
    ) -> str:
        """Determine PSI trend across periods."""
        if len(results) < 2:
            return "insufficient_data"
        
        psis = [r.psi for r in results]
        
        # Simple linear trend
        x = np.arange(len(psis))
        slope = np.polyfit(x, psis, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        else:
            return "stable"
    
    def _generate_recommendation(
        self,
        results: List[BacktestPeriodResult],
        auc_trend: str,
        psi_trend: str
    ) -> str:
        """Generate backtest recommendation."""
        
        failed_periods = sum(1 for r in results if not r.passed)
        total_periods = len(results)
        
        if failed_periods == 0:
            if auc_trend == "stable" and psi_trend == "stable":
                return "Model performance is stable across all periods. Continue monitoring."
            elif auc_trend == "improving":
                return "Model shows improving performance. Continue monitoring."
            elif auc_trend == "degrading":
                return "Model shows degrading AUC trend. Schedule review within 3 months."
            else:
                return "Model performance acceptable. Continue standard monitoring."
        
        elif failed_periods <= total_periods / 3:
            return f"Model failed {failed_periods}/{total_periods} periods. Investigate failed periods."
        
        else:
            return f"Model failed {failed_periods}/{total_periods} periods. Recommend model redevelopment."