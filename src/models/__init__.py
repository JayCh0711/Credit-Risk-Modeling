"""
Models Module
=============

Credit risk model implementations including:
- Logistic Regression (regulatory preferred)
- XGBoost (challenger model)
- LightGBM (challenger model)
- Scorecard development
"""

from src.models.base_model import BaseModel
from src.models.logistic_regression import LogisticRegressionModel
from src.models.tree_models import XGBoostModel, LightGBMModel
from src.models.scorecard import Scorecard, ScorecardConfig

__all__ = [
    "BaseModel",
    "LogisticRegressionModel",
    "XGBoostModel",
    "LightGBMModel",
    "Scorecard",
    "ScorecardConfig",
]