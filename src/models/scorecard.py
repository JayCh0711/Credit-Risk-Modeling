"""
Credit Scorecard Development
============================

Converts logistic regression coefficients to
a points-based scorecard for production use.

Industry standard approach following:
- Base score and PDO (Points to Double Odds)
- WOE-based scoring
- Reason code generation
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.constants import ScorecardDefaults
from src.models.logistic_regression import LogisticRegressionModel
from src.features.woe_binning import WOEBinner

logger = get_logger(__name__)


@dataclass
class ScorecardConfig:
    """Configuration for scorecard development."""
    base_score: int = ScorecardDefaults.BASE_SCORE
    base_odds: float = ScorecardDefaults.BASE_ODDS
    pdo: int = ScorecardDefaults.PDO
    min_score: int = ScorecardDefaults.MIN_SCORE
    max_score: int = ScorecardDefaults.MAX_SCORE


class Scorecard:
    """
    Credit Scorecard for production deployment.
    
    Converts a logistic regression model with WOE-encoded
    features into a points-based scorecard.
    
    Scorecard Formula:
        Score = Base Score + Sum of Feature Points
        
    Where:
        Factor = PDO / ln(2)
        Offset = Base Score - Factor * ln(Base Odds)
        Feature Points = -(WOE * Coefficient * Factor)
    
    Example:
        >>> scorecard = Scorecard(config)
        >>> scorecard.build(lr_model, woe_binner)
        >>> scores = scorecard.calculate_score(X)
    """
    
    def __init__(self, config: Optional[ScorecardConfig] = None):
        """
        Initialize Scorecard.
        
        Args:
            config: Scorecard configuration
        """
        self.config = config or ScorecardConfig()
        
        # Calculated parameters
        self.factor_: float = 0.0
        self.offset_: float = 0.0
        
        # Scorecard table
        self.scorecard_table_: Optional[pd.DataFrame] = None
        self.feature_baselines_: Dict[str, float] = {}
        
        # Reference to fitted objects
        self.lr_model_: Optional[LogisticRegressionModel] = None
        self.woe_binner_: Optional[WOEBinner] = None
        
        self.is_built_ = False
        
        logger.info(
            f"Scorecard initialized | "
            f"Base Score: {self.config.base_score}, PDO: {self.config.pdo}"
        )
    
    def build(
        self,
        lr_model: LogisticRegressionModel,
        woe_binner: WOEBinner,
        feature_mapping: Optional[Dict[str, str]] = None
    ) -> "Scorecard":
        """
        Build scorecard from logistic regression and WOE binner.
        
        Args:
            lr_model: Fitted logistic regression model
            woe_binner: Fitted WOE binner
            feature_mapping: Optional mapping from WOE feature names to original
            
        Returns:
            Self
            
        Example:
            >>> scorecard.build(lr_model, woe_binner)
        """
        logger.info("Building scorecard...")
        
        if not lr_model.is_fitted_:
            raise ValueError("Logistic regression model is not fitted")
        
        if not woe_binner.is_fitted_:
            raise ValueError("WOE binner is not fitted")
        
        self.lr_model_ = lr_model
        self.woe_binner_ = woe_binner
        
        # Calculate factor and offset
        self.factor_ = self.config.pdo / np.log(2)
        self.offset_ = self.config.base_score - self.factor_ * np.log(self.config.base_odds)
        
        # Build scorecard table
        scorecard_rows = []
        
        # Get coefficients
        coef_df = lr_model.get_coefficients()
        intercept = lr_model.intercept_
        
        # Calculate base points from intercept
        base_points = self.offset_ - self.factor_ * intercept
        
        # Process each feature
        for _, row in coef_df.iterrows():
            woe_feature = row["feature"]
            coefficient = row["coefficient"]
            
            # Get original feature name (remove _woe suffix)
            if woe_feature.endswith("_woe"):
                original_feature = woe_feature[:-4]
            else:
                original_feature = woe_feature
            
            # Skip if not in binner
            if original_feature not in woe_binner.binning_results_:
                logger.warning(f"Feature '{original_feature}' not found in WOE binner")
                continue
            
            binning_result = woe_binner.binning_results_[original_feature]
            
            # Calculate points for each bin
            for bin_key, woe_value in binning_result.woe_values.items():
                points = -self.factor_ * coefficient * woe_value
                
                # Get bin description
                if binning_result.is_numeric and bin_key != "Missing":
                    bin_idx = int(bin_key)
                    bins = binning_result.bins
                    
                    if bin_idx < len(bins) - 1:
                        bin_low = bins[bin_idx] if bins[bin_idx] != -np.inf else "< "
                        bin_high = bins[bin_idx + 1] if bins[bin_idx + 1] != np.inf else "+"
                        
                        if bins[bin_idx] == -np.inf:
                            bin_desc = f"< {bin_high:.2f}"
                        elif bins[bin_idx + 1] == np.inf:
                            bin_desc = f">= {bin_low:.2f}"
                        else:
                            bin_desc = f"{bin_low:.2f} - {bin_high:.2f}"
                    else:
                        bin_desc = str(bin_key)
                else:
                    bin_desc = str(bin_key)
                
                scorecard_rows.append({
                    "feature": original_feature,
                    "bin": bin_desc,
                    "bin_key": bin_key,
                    "woe": woe_value,
                    "coefficient": coefficient,
                    "points": round(points, 1)
                })
        
        # Create scorecard table
        self.scorecard_table_ = pd.DataFrame(scorecard_rows)
        
        # Store base points
        self.base_points_ = round(base_points, 1)
        
        self.is_built_ = True
        
        logger.info(
            f"Scorecard built | "
            f"Features: {len(self.scorecard_table_['feature'].unique())} | "
            f"Base Points: {self.base_points_}"
        )
        
        audit_log(
            action="BUILD",
            entity="SCORECARD",
            details=f"Features: {len(self.scorecard_table_['feature'].unique())}"
        )
        
        return self
    
    def calculate_score(self, X: pd.DataFrame) -> pd.Series:
        """
        Calculate credit scores for input data.
        
        Args:
            X: Input features (original, not WOE-encoded)
            
        Returns:
            Series of credit scores
            
        Example:
            >>> scores = scorecard.calculate_score(X_test)
        """
        if not self.is_built_:
            raise RuntimeError("Scorecard not built. Call build() first.")
        
        # Start with base points
        scores = pd.Series(self.base_points_, index=X.index)
        
        # Add points for each feature
        for feature in self.scorecard_table_["feature"].unique():
            if feature not in X.columns:
                logger.warning(f"Feature '{feature}' not in input data")
                continue
            
            feature_points = self._calculate_feature_points(X[feature], feature)
            scores += feature_points
        
        # Clip to min/max
        scores = scores.clip(self.config.min_score, self.config.max_score)
        
        return scores.round(0).astype(int)
    
    def _calculate_feature_points(
        self,
        feature_values: pd.Series,
        feature_name: str
    ) -> pd.Series:
        """Calculate points for a single feature."""
        
        feature_scorecard = self.scorecard_table_[
            self.scorecard_table_["feature"] == feature_name
        ]
        
        binning_result = self.woe_binner_.binning_results_.get(feature_name)
        
        if binning_result is None:
            return pd.Series(0, index=feature_values.index)
        
        points = pd.Series(0.0, index=feature_values.index)
        
        if binning_result.is_numeric:
            # Numeric feature - use bins
            bins = binning_result.bins
            bin_indices = pd.cut(
                feature_values,
                bins=bins,
                labels=False,
                include_lowest=True
            )
            
            # Create points mapping
            points_map = feature_scorecard.set_index("bin_key")["points"].to_dict()
            
            for idx, bin_idx in enumerate(bin_indices):
                if pd.isna(bin_idx):
                    if "Missing" in points_map:
                        points.iloc[idx] = points_map["Missing"]
                else:
                    if int(bin_idx) in points_map:
                        points.iloc[idx] = points_map[int(bin_idx)]
        else:
            # Categorical feature - direct mapping
            points_map = feature_scorecard.set_index("bin_key")["points"].to_dict()
            
            for idx, value in enumerate(feature_values):
                if pd.isna(value):
                    value = "Missing"
                if value in points_map:
                    points.iloc[idx] = points_map[value]
        
        return points
    
    def get_scorecard_table(self) -> pd.DataFrame:
        """
        Get the complete scorecard table.
        
        Returns:
            DataFrame with scorecard points
        """
        if self.scorecard_table_ is None:
            raise RuntimeError("Scorecard not built.")
        
        return self.scorecard_table_.copy()
    
    def get_reason_codes(
        self,
        X: pd.DataFrame,
        n_reasons: int = 4
    ) -> pd.DataFrame:
        """
        Generate reason codes for score decisions.
        
        Args:
            X: Input features
            n_reasons: Number of top reasons to return
            
        Returns:
            DataFrame with reason codes
        """
        if not self.is_built_:
            raise RuntimeError("Scorecard not built.")
        
        # Calculate points for each feature
        feature_points = {}
        
        for feature in self.scorecard_table_["feature"].unique():
            if feature in X.columns:
                feature_points[feature] = self._calculate_feature_points(
                    X[feature], feature
                )
        
        # Create DataFrame of feature points
        points_df = pd.DataFrame(feature_points, index=X.index)
        
        # Calculate average points per feature (for comparison)
        avg_points = self.scorecard_table_.groupby("feature")["points"].mean()
        
        # Find features contributing most negatively
        reason_codes = []
        
        for idx in points_df.index:
            row_points = points_df.loc[idx]
            
            # Calculate deviation from average
            deviations = {}
            for feature in row_points.index:
                if feature in avg_points.index:
                    deviations[feature] = row_points[feature] - avg_points[feature]
            
            # Sort by deviation (most negative first)
            sorted_deviations = sorted(deviations.items(), key=lambda x: x[1])
            
            # Get top N reasons
            reasons = [f[0] for f in sorted_deviations[:n_reasons]]
            
            reason_codes.append({
                "index": idx,
                **{f"reason_{i+1}": r for i, r in enumerate(reasons)}
            })
        
        return pd.DataFrame(reason_codes).set_index("index")
    
    def score_to_probability(self, score: float) -> float:
        """
        Convert score to probability of default.
        
        Args:
            score: Credit score
            
        Returns:
            Probability of default
        """
        # Score = Offset - Factor * log(odds)
        # log(odds) = (Offset - Score) / Factor
        # odds = exp((Offset - Score) / Factor)
        # p = odds / (1 + odds)
        
        log_odds = (self.offset_ - score) / self.factor_
        odds = np.exp(log_odds)
        probability = odds / (1 + odds)
        
        return probability
    
    def probability_to_score(self, probability: float) -> float:
        """
        Convert probability of default to score.
        
        Args:
            probability: Probability of default
            
        Returns:
            Credit score
        """
        if probability <= 0 or probability >= 1:
            raise ValueError("Probability must be between 0 and 1")
        
        odds = probability / (1 - probability)
        score = self.offset_ - self.factor_ * np.log(odds)
        
        return round(score, 0)
    
    def get_score_distribution_stats(
        self,
        scores: pd.Series
    ) -> Dict[str, float]:
        """
        Get statistics about score distribution.
        
        Args:
            scores: Series of credit scores
            
        Returns:
            Dictionary with distribution statistics
        """
        return {
            "mean": scores.mean(),
            "median": scores.median(),
            "std": scores.std(),
            "min": scores.min(),
            "max": scores.max(),
            "q25": scores.quantile(0.25),
            "q75": scores.quantile(0.75)
        }
    
    def export_scorecard(self, filepath: str) -> None:
        """
        Export scorecard to CSV file.
        
        Args:
            filepath: Path to save scorecard
        """
        if not self.is_built_:
            raise RuntimeError("Scorecard not built.")
        
        # Add metadata
        export_df = self.scorecard_table_.copy()
        
        # Add summary row
        summary = pd.DataFrame([{
            "feature": "BASE_SCORE",
            "bin": "N/A",
            "bin_key": "N/A",
            "woe": 0,
            "coefficient": 0,
            "points": self.base_points_
        }])
        
        export_df = pd.concat([summary, export_df], ignore_index=True)
        export_df.to_csv(filepath, index=False)
        
        logger.info(f"Scorecard exported to {filepath}")