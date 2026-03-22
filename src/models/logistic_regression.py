"""
Logistic Regression Model for Credit Risk
==========================================

Industry-standard model for credit risk scoring.
Preferred by regulators for interpretability.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseModel
from src.utils.logger import get_logger, audit_log
from src.utils.constants import ModelType
from src.utils.exceptions import ModelTrainingError

logger = get_logger(__name__)


class LogisticRegressionModel(BaseModel):
    """
    Logistic Regression model for credit risk scoring.
    
    This is the primary model type for regulatory-compliant
    credit scoring due to its interpretability.
    
    Features:
    - Coefficient analysis for feature importance
    - Odds ratio calculation
    - Standard scaling option
    - L1/L2 regularization
    
    Example:
        >>> model = LogisticRegressionModel("pd_model")
        >>> model.fit(X_train, y_train)
        >>> predictions = model.predict_proba(X_test)
    """
    
    def __init__(
        self,
        model_name: str = "logistic_regression_model",
        version: str = "1.0.0",
        C: float = 1.0,
        penalty: str = "l2",
        solver: str = "lbfgs",
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
        scale_features: bool = True,
        random_state: int = 42
    ):
        """
        Initialize Logistic Regression model.
        
        Args:
            model_name: Name for the model
            version: Model version
            C: Inverse regularization strength
            penalty: Regularization type ('l1', 'l2', 'elasticnet', 'none')
            solver: Optimization algorithm
            max_iter: Maximum iterations
            class_weight: Class weighting strategy
            scale_features: Whether to scale features
            random_state: Random seed
        """
        super().__init__(
            model_name=model_name,
            model_type=ModelType.LOGISTIC_REGRESSION,
            version=version,
            random_state=random_state
        )
        
        self.C = C
        self.penalty = penalty
        self.solver = solver
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.scale_features = scale_features
        
        # Initialize sklearn model
        self.model_ = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1
        )
        
        # Scaler for feature standardization
        self.scaler_: Optional[StandardScaler] = None
        
        # Coefficients storage
        self.coefficients_: Optional[pd.DataFrame] = None
        
        logger.info(
            f"LogisticRegression initialized | "
            f"C={C}, penalty={penalty}, class_weight={class_weight}"
        )
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        **kwargs
    ) -> "LogisticRegressionModel":
        """
        Train the logistic regression model.
        
        Args:
            X: Training features
            y: Training target (0/1)
            **kwargs: Additional arguments (unused)
            
        Returns:
            Self
            
        Example:
            >>> model.fit(X_train, y_train)
        """
        logger.info(f"Training {self.model_name} on {len(X)} samples...")
        
        start_time = datetime.now()
        
        try:
            # Store feature names
            self.feature_names_ = X.columns.tolist()
            
            # Scale features if required
            X_processed = X.copy()
            
            if self.scale_features:
                self.scaler_ = StandardScaler()
                X_processed = pd.DataFrame(
                    self.scaler_.fit_transform(X),
                    columns=self.feature_names_,
                    index=X.index
                )
            
            # Fit model
            self.model_.fit(X_processed, y)
            
            # Store training metadata
            self.is_fitted_ = True
            self.training_date_ = datetime.now()
            self.training_samples_ = len(X)
            
            # Calculate training metrics
            train_proba = self.predict_proba(X)[:, 1]
            from sklearn.metrics import roc_auc_score, log_loss
            
            self.training_metrics_ = {
                "auc": roc_auc_score(y, train_proba),
                "log_loss": log_loss(y, train_proba),
                "n_iterations": self.model_.n_iter_[0] if hasattr(self.model_, 'n_iter_') else None
            }
            
            # Extract coefficients
            self._extract_coefficients()
            
            duration = (datetime.now() - start_time).total_seconds()
            
            logger.info(
                f"Training complete | "
                f"AUC: {self.training_metrics_['auc']:.4f} | "
                f"Duration: {duration:.2f}s"
            )
            
            # Audit log
            audit_log(
                action="TRAIN",
                entity="MODEL",
                entity_id=self.model_id,
                details=f"AUC={self.training_metrics_['auc']:.4f}, Samples={len(X)}"
            )
            
            return self
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise ModelTrainingError(
                model_name=self.model_name,
                reason=str(e)
            )
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted class labels (0 or 1)
        """
        X_validated = self._validate_features(X)
        X_processed = self._preprocess_features(X_validated)
        
        return self.model_.predict(X_processed)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted probabilities [P(class=0), P(class=1)]
        """
        X_validated = self._validate_features(X)
        X_processed = self._preprocess_features(X_validated)
        
        return self.model_.predict_proba(X_processed)
    
    def _preprocess_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply feature preprocessing (scaling)."""
        if self.scale_features and self.scaler_ is not None:
            return pd.DataFrame(
                self.scaler_.transform(X),
                columns=self.feature_names_,
                index=X.index
            )
        return X
    
    def _extract_coefficients(self) -> None:
        """Extract and store model coefficients."""
        coefficients = self.model_.coef_[0]
        intercept = self.model_.intercept_[0]
        
        # Calculate odds ratios
        odds_ratios = np.exp(coefficients)
        
        self.coefficients_ = pd.DataFrame({
            "feature": self.feature_names_,
            "coefficient": coefficients,
            "abs_coefficient": np.abs(coefficients),
            "odds_ratio": odds_ratios,
            "odds_ratio_pct_change": (odds_ratios - 1) * 100
        })
        
        # Sort by absolute coefficient value
        self.coefficients_ = self.coefficients_.sort_values(
            "abs_coefficient", ascending=False
        ).reset_index(drop=True)
        
        # Store intercept
        self.intercept_ = intercept
    
    def get_coefficients(self) -> pd.DataFrame:
        """
        Get model coefficients with odds ratios.
        
        Returns:
            DataFrame with coefficients and odds ratios
            
        Example:
            >>> coef_df = model.get_coefficients()
            >>> print(coef_df.head())
        """
        if self.coefficients_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        return self.coefficients_.copy()
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance based on absolute coefficients.
        
        Returns:
            DataFrame with feature importance
        """
        coef_df = self.get_coefficients()
        
        # Normalize to sum to 1
        coef_df["importance"] = (
            coef_df["abs_coefficient"] / coef_df["abs_coefficient"].sum()
        )
        
        return coef_df[["feature", "coefficient", "importance", "odds_ratio"]]
    
    def get_odds_ratios(self) -> pd.DataFrame:
        """
        Get odds ratios for interpretation.
        
        Odds Ratio Interpretation:
        - OR > 1: Increases odds of default
        - OR < 1: Decreases odds of default
        - OR = 1: No effect
        
        Returns:
            DataFrame with odds ratios
        """
        coef_df = self.get_coefficients()
        
        return coef_df[["feature", "odds_ratio", "odds_ratio_pct_change"]].copy()
    
    def get_model_equation(self) -> str:
        """
        Get the logistic regression equation.
        
        Returns:
            String representation of model equation
        """
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted.")
        
        equation = f"log(p/(1-p)) = {self.intercept_:.4f}"
        
        for _, row in self.coefficients_.iterrows():
            sign = "+" if row["coefficient"] >= 0 else ""
            equation += f" {sign} {row['coefficient']:.4f}*{row['feature']}"
        
        return equation
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "C": self.C,
            "penalty": self.penalty,
            "solver": self.solver,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "scale_features": self.scale_features,
            "random_state": self.random_state
        }