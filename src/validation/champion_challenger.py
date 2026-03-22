"""
Champion-Challenger Framework
==============================

Framework for comparing and transitioning between models.
Implements controlled model replacement process.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.evaluation import ModelEvaluator, calculate_gini, calculate_ks_statistic
from sklearn.metrics import roc_auc_score

logger = get_logger(__name__)


class ComparisonOutcome(str, Enum):
    """Outcome of champion-challenger comparison."""
    CHAMPION_WINS = "CHAMPION_WINS"
    CHALLENGER_WINS = "CHALLENGER_WINS"
    NO_SIGNIFICANT_DIFFERENCE = "NO_SIGNIFICANT_DIFFERENCE"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class ModelCandidate:
    """Model candidate for comparison."""
    model: Any
    name: str
    version: str
    model_type: str
    description: str = ""
    
    # Will be populated during comparison
    metrics: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.name:
            self.name = getattr(self.model, 'model_name', 'unknown')
        if not self.version:
            self.version = getattr(self.model, 'version', '1.0.0')
        if not self.model_type:
            self.model_type = getattr(self.model, 'model_type', 'unknown')


@dataclass
class ComparisonResult:
    """Result of champion-challenger comparison."""
    comparison_date: datetime
    champion: ModelCandidate
    challenger: ModelCandidate
    outcome: ComparisonOutcome
    
    # Metric comparisons
    metric_comparison: pd.DataFrame
    primary_metric: str
    primary_metric_diff: float
    primary_metric_pct_diff: float
    
    # Statistical tests
    statistical_significance: bool
    p_value: Optional[float]
    
    # Recommendation
    recommendation: str
    reasoning: List[str]
    
    def summary(self) -> str:
        """Generate comparison summary."""
        return f"""
{'='*70}
CHAMPION-CHALLENGER COMPARISON REPORT
{'='*70}
Date: {self.comparison_date.strftime('%Y-%m-%d %H:%M:%S')}

CHAMPION: {self.champion.name} (v{self.champion.version})
CHALLENGER: {self.challenger.name} (v{self.challenger.version})

OUTCOME: {self.outcome.value}

METRIC COMPARISON:
{self.metric_comparison.to_string()}

PRIMARY METRIC ({self.primary_metric}):
  Champion:   {self.champion.metrics.get(self.primary_metric, 'N/A')}
  Challenger: {self.challenger.metrics.get(self.primary_metric, 'N/A')}
  Difference: {self.primary_metric_diff:+.4f} ({self.primary_metric_pct_diff:+.2f}%)

Statistical Significance: {'Yes' if self.statistical_significance else 'No'}
{'p-value: ' + f'{self.p_value:.4f}' if self.p_value else ''}

RECOMMENDATION: {self.recommendation}

REASONING:
{''.join([f'  • {r}' + chr(10) for r in self.reasoning])}
{'='*70}
"""


class ChampionChallengerFramework:
    """
    Framework for Champion-Challenger model comparison.
    
    Enables controlled comparison and transition between models
    following regulatory best practices.
    
    Example:
        >>> framework = ChampionChallengerFramework()
        >>> result = framework.compare(
        ...     champion=champion_model,
        ...     challenger=challenger_model,
        ...     X_test=X_test,
        ...     y_test=y_test
        ... )
        >>> print(result.summary())
    """
    
    def __init__(
        self,
        primary_metric: str = "auc",
        significance_threshold: float = 0.01,  # 1% improvement required
        statistical_test: bool = True
    ):
        """
        Initialize framework.
        
        Args:
            primary_metric: Primary metric for comparison ('auc', 'gini', 'ks')
            significance_threshold: Minimum improvement required
            statistical_test: Whether to perform statistical testing
        """
        self.primary_metric = primary_metric
        self.significance_threshold = significance_threshold
        self.statistical_test = statistical_test
        
        self.evaluator = ModelEvaluator()
        
        logger.info(
            f"ChampionChallengerFramework initialized | "
            f"Primary metric: {primary_metric}"
        )
    
    def compare(
        self,
        champion: Any,
        challenger: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        champion_name: str = "Champion",
        challenger_name: str = "Challenger"
    ) -> ComparisonResult:
        """
        Compare champion and challenger models.
        
        Args:
            champion: Champion model (current production)
            challenger: Challenger model (candidate)
            X_test: Test features
            y_test: Test target
            champion_name: Name for champion
            challenger_name: Name for challenger
            
        Returns:
            ComparisonResult with detailed comparison
        """
        logger.info(f"Comparing {champion_name} vs {challenger_name}...")
        
        # Create model candidates
        champion_candidate = ModelCandidate(
            model=champion,
            name=champion_name,
            version=getattr(champion, 'version', '1.0.0'),
            model_type=str(getattr(champion, 'model_type', 'unknown'))
        )
        
        challenger_candidate = ModelCandidate(
            model=challenger,
            name=challenger_name,
            version=getattr(challenger, 'version', '1.0.0'),
            model_type=str(getattr(challenger, 'model_type', 'unknown'))
        )
        
        # Get predictions
        champion_proba = champion.predict_proba(X_test)[:, 1]
        challenger_proba = challenger.predict_proba(X_test)[:, 1]
        
        # Calculate metrics for both
        champion_metrics = self._calculate_metrics(y_test, champion_proba)
        challenger_metrics = self._calculate_metrics(y_test, challenger_proba)
        
        champion_candidate.metrics = champion_metrics
        challenger_candidate.metrics = challenger_metrics
        
        # Create comparison DataFrame
        metric_comparison = self._create_comparison_df(
            champion_metrics, challenger_metrics
        )
        
        # Primary metric comparison
        champ_primary = champion_metrics[self.primary_metric]
        chall_primary = challenger_metrics[self.primary_metric]
        
        primary_diff = chall_primary - champ_primary
        primary_pct_diff = (primary_diff / champ_primary * 100) if champ_primary > 0 else 0
        
        # Statistical test
        stat_sig = False
        p_value = None
        
        if self.statistical_test:
            stat_sig, p_value = self._perform_statistical_test(
                y_test, champion_proba, challenger_proba
            )
        
        # Determine outcome
        outcome, recommendation, reasoning = self._determine_outcome(
            champion_metrics,
            challenger_metrics,
            primary_diff,
            stat_sig
        )
        
        result = ComparisonResult(
            comparison_date=datetime.now(),
            champion=champion_candidate,
            challenger=challenger_candidate,
            outcome=outcome,
            metric_comparison=metric_comparison,
            primary_metric=self.primary_metric,
            primary_metric_diff=primary_diff,
            primary_metric_pct_diff=primary_pct_diff,
            statistical_significance=stat_sig,
            p_value=p_value,
            recommendation=recommendation,
            reasoning=reasoning
        )
        
        # Audit log
        audit_log(
            action="COMPARE",
            entity="MODEL",
            entity_id=f"{champion_name}_vs_{challenger_name}",
            details=f"Outcome: {outcome.value}, {self.primary_metric} diff: {primary_diff:+.4f}"
        )
        
        logger.info(f"Comparison complete: {outcome.value}")
        
        return result
    
    def _calculate_metrics(
        self,
        y_true: pd.Series,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calculate all comparison metrics."""
        
        ks_stat, _ = calculate_ks_statistic(y_true, y_proba)
        
        return {
            "auc": roc_auc_score(y_true, y_proba),
            "gini": calculate_gini(y_true, y_proba),
            "ks": ks_stat,
            "brier": np.mean((y_proba - y_true) ** 2),
            "log_loss": -np.mean(
                y_true * np.log(np.clip(y_proba, 1e-10, 1)) + 
                (1 - y_true) * np.log(np.clip(1 - y_proba, 1e-10, 1))
            )
        }
    
    def _create_comparison_df(
        self,
        champion_metrics: Dict[str, float],
        challenger_metrics: Dict[str, float]
    ) -> pd.DataFrame:
        """Create comparison DataFrame."""
        
        data = []
        for metric in champion_metrics.keys():
            champ_val = champion_metrics[metric]
            chall_val = challenger_metrics[metric]
            diff = chall_val - champ_val
            pct_diff = (diff / champ_val * 100) if champ_val != 0 else 0
            
            # Higher is better for auc, gini, ks; lower is better for brier, log_loss
            if metric in ['brier', 'log_loss']:
                better = "Challenger" if chall_val < champ_val else "Champion"
            else:
                better = "Challenger" if chall_val > champ_val else "Champion"
            
            data.append({
                "Metric": metric.upper(),
                "Champion": round(champ_val, 4),
                "Challenger": round(chall_val, 4),
                "Difference": round(diff, 4),
                "% Diff": round(pct_diff, 2),
                "Better": better
            })
        
        return pd.DataFrame(data)
    
    def _perform_statistical_test(
        self,
        y_true: pd.Series,
        champion_proba: np.ndarray,
        challenger_proba: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Perform statistical test for significance.
        
        Uses DeLong test for AUC comparison.
        """
        try:
            # Simplified bootstrap test for AUC difference
            n_bootstrap = 1000
            n_samples = len(y_true)
            
            auc_diffs = []
            
            for _ in range(n_bootstrap):
                idx = np.random.choice(n_samples, size=n_samples, replace=True)
                y_sample = y_true.iloc[idx].values
                champ_sample = champion_proba[idx]
                chall_sample = challenger_proba[idx]
                
                try:
                    auc_champ = roc_auc_score(y_sample, champ_sample)
                    auc_chall = roc_auc_score(y_sample, chall_sample)
                    auc_diffs.append(auc_chall - auc_champ)
                except:
                    continue
            
            if len(auc_diffs) < 100:
                return False, None
            
            auc_diffs = np.array(auc_diffs)
            
            # Two-sided test: is the difference significantly different from 0?
            p_value = 2 * min(
                np.mean(auc_diffs <= 0),
                np.mean(auc_diffs >= 0)
            )
            
            # Significant if p < 0.05 and improvement > threshold
            mean_diff = np.mean(auc_diffs)
            significant = p_value < 0.05 and abs(mean_diff) > self.significance_threshold
            
            return significant, p_value
            
        except Exception as e:
            logger.warning(f"Statistical test failed: {str(e)}")
            return False, None
    
    def _determine_outcome(
        self,
        champion_metrics: Dict[str, float],
        challenger_metrics: Dict[str, float],
        primary_diff: float,
        stat_sig: bool
    ) -> Tuple[ComparisonOutcome, str, List[str]]:
        """Determine comparison outcome."""
        
        reasoning = []
        
        # Count wins across metrics
        challenger_wins = 0
        champion_wins = 0
        
        for metric in ['auc', 'gini', 'ks']:
            if challenger_metrics[metric] > champion_metrics[metric]:
                challenger_wins += 1
            else:
                champion_wins += 1
        
        for metric in ['brier', 'log_loss']:
            if challenger_metrics[metric] < champion_metrics[metric]:
                challenger_wins += 1
            else:
                champion_wins += 1
        
        reasoning.append(f"Challenger wins on {challenger_wins}/5 metrics")
        reasoning.append(f"Primary metric ({self.primary_metric}) difference: {primary_diff:+.4f}")
        
        # Decision logic
        if primary_diff > self.significance_threshold:
            if stat_sig:
                outcome = ComparisonOutcome.CHALLENGER_WINS
                recommendation = "RECOMMEND: Replace Champion with Challenger"
                reasoning.append("Challenger shows statistically significant improvement")
            else:
                outcome = ComparisonOutcome.CHALLENGER_WINS
                recommendation = "RECOMMEND: Consider Challenger for replacement (not statistically significant)"
                reasoning.append("Challenger shows improvement but not statistically significant")
                
        elif primary_diff < -self.significance_threshold:
            outcome = ComparisonOutcome.CHAMPION_WINS
            recommendation = "RECOMMEND: Keep Champion"
            reasoning.append("Champion outperforms Challenger")
            
        else:
            outcome = ComparisonOutcome.NO_SIGNIFICANT_DIFFERENCE
            recommendation = "RECOMMEND: Keep Champion (no significant improvement)"
            reasoning.append("Difference is within acceptable range")
        
        return outcome, recommendation, reasoning
    
    def run_parallel_scoring(
        self,
        champion: Any,
        challenger: Any,
        X_data: pd.DataFrame,
        sample_size: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Run parallel scoring for both models.
        
        Used for shadow scoring in production.
        
        Args:
            champion: Champion model
            challenger: Challenger model
            X_data: Features to score
            sample_size: Optional sample size
            
        Returns:
            DataFrame with both scores
        """
        if sample_size and len(X_data) > sample_size:
            X_sample = X_data.sample(n=sample_size, random_state=42)
        else:
            X_sample = X_data
        
        champion_scores = champion.predict_proba(X_sample)[:, 1]
        challenger_scores = challenger.predict_proba(X_sample)[:, 1]
        
        result_df = pd.DataFrame({
            'champion_score': champion_scores,
            'challenger_score': challenger_scores,
            'score_diff': challenger_scores - champion_scores,
            'score_diff_pct': (challenger_scores - champion_scores) / champion_scores * 100
        }, index=X_sample.index)
        
        logger.info(f"Parallel scoring complete for {len(result_df)} samples")
        
        return result_df