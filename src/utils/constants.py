"""
Constants for Credit Risk Modeling
==================================

Centralized constants for consistent usage across the project.
Aligned with BFSI regulatory requirements.
"""

from enum import Enum
from typing import List


# =============================================================================
# RANDOM SEED (Reproducibility)
# =============================================================================
RANDOM_SEED = 42


# =============================================================================
# MODEL TYPES
# =============================================================================
class ModelType(str, Enum):
    """Supported model types for credit risk modeling."""
    LOGISTIC_REGRESSION = "logistic_regression"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    RANDOM_FOREST = "random_forest"


class ModelStatus(str, Enum):
    """Model lifecycle status."""
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    APPROVED = "approved"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"
    RETIRED = "retired"


class ModelTier(int, Enum):
    """
    Model risk tier classification as per SR 11-7.
    
    Tier 1: Critical - High materiality, complex models
    Tier 2: Significant - Moderate materiality
    Tier 3: Limited - Low materiality, simple models
    """
    CRITICAL = 1
    SIGNIFICANT = 2
    LIMITED = 3


# =============================================================================
# DATA SPLIT RATIOS
# =============================================================================
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15


# =============================================================================
# MINIMUM DATA REQUIREMENTS
# =============================================================================
MIN_SAMPLES = 50000
MIN_DEFAULTS = 2500
MIN_DEFAULT_RATE = 0.02


# =============================================================================
# FEATURE SELECTION THRESHOLDS
# =============================================================================

# Information Value Thresholds
IV_USELESS = 0.02      # Not predictive
IV_WEAK = 0.10         # Weak predictor
IV_MEDIUM = 0.30       # Medium predictor
IV_STRONG = 0.50       # Strong predictor

# Correlation and VIF
MAX_CORRELATION = 0.70
MAX_VIF = 5.0

# WOE Binning
MIN_BIN_SIZE = 0.05    # 5% minimum per bin
MAX_BINS = 10


# =============================================================================
# PERFORMANCE THRESHOLDS
# =============================================================================
class PerformanceThresholds:
    """Default performance thresholds for model validation."""
    
    # Discrimination Metrics (Minimum values)
    MIN_AUC = 0.70
    MIN_GINI = 0.40
    MIN_KS = 0.30
    
    # Stability Metrics (Maximum values)
    MAX_PSI = 0.10           # Population Stability Index
    MAX_PSI_MODERATE = 0.25  # Moderate shift threshold
    MAX_CSI = 0.10           # Characteristic Stability Index
    
    # Calibration
    MAX_BRIER_SCORE = 0.25


# =============================================================================
# SCORECARD SETTINGS
# =============================================================================
class ScorecardDefaults:
    """Default scorecard configuration."""
    BASE_SCORE = 600
    BASE_ODDS = 50         # 50:1 good:bad odds at base score
    PDO = 20               # Points to Double Odds
    MIN_SCORE = 300
    MAX_SCORE = 900


# =============================================================================
# PROHIBITED FEATURES (Fair Lending Compliance)
# =============================================================================
PROHIBITED_FEATURES: List[str] = [
    "race",
    "color",
    "religion",
    "national_origin",
    "sex",
    "familial_status",
    "disability",
    "age",              # Can be restricted in some jurisdictions
]

EXCLUDED_FEATURES: List[str] = [
    "customer_id",
    "application_id", 
    "application_date",
    "zip_code",          # Potential proxy for protected class
]


# =============================================================================
# FILE PATHS
# =============================================================================
class Paths:
    """Standard project paths."""
    
    # Configuration
    CONFIG_MODEL = "configs/model_config.yaml"
    CONFIG_FEATURE = "configs/feature_config.yaml"
    
    # Data
    DATA_RAW = "data/raw"
    DATA_PROCESSED = "data/processed"
    DATA_INTERIM = "data/interim"
    
    # Artifacts
    ARTIFACTS_MODELS = "artifacts/models"
    ARTIFACTS_FEATURES = "artifacts/features"
    ARTIFACTS_REPORTS = "artifacts/reports"
    ARTIFACTS_PLOTS = "artifacts/plots"
    
    # Logs
    LOGS = "logs"


# =============================================================================
# METRIC NAMES (Standardized)
# =============================================================================
class MetricNames:
    """Standard metric names for consistency across the project."""
    
    # Discrimination
    AUC = "auc"
    GINI = "gini"
    KS = "ks_statistic"
    
    # Calibration
    BRIER_SCORE = "brier_score"
    LOG_LOSS = "log_loss"
    
    # Classification
    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    
    # Stability
    PSI = "psi"
    CSI = "csi"