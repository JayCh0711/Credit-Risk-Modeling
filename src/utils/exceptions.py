"""
Custom Exceptions for Credit Risk Modeling
==========================================
"""

from typing import Any, Dict, List, Optional


class CreditRiskBaseException(Exception):
    """Base exception for all credit risk modeling errors."""
    
    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        self.message = message
        self.error_code = error_code or "CR_ERR_000"
        self.details = details or {}
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f"[{self.error_code}] {self.message}"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
            "exception_type": self.__class__.__name__
        }


# =============================================================================
# DATA EXCEPTIONS
# =============================================================================

class DataException(CreditRiskBaseException):
    """Base exception for data-related errors."""
    pass


class DataLoadError(DataException):
    """Raised when data loading fails."""
    
    def __init__(self, source: str, reason: str, details: Optional[Dict] = None):
        super().__init__(
            message=f"Failed to load data from '{source}': {reason}",
            error_code="CR_DATA_001",
            details={"source": source, "reason": reason, **(details or {})}
        )


class DataValidationError(DataException):
    """Raised when data validation fails."""
    
    def __init__(self, validation_type: str, failures: List[str], details: Optional[Dict] = None):
        super().__init__(
            message=f"Data validation failed for '{validation_type}': {len(failures)} issues found",
            error_code="CR_DATA_002",
            details={"validation_type": validation_type, "failures": failures, **(details or {})}
        )


class InsufficientDataError(DataException):
    """Raised when there is insufficient data for modeling."""
    
    def __init__(self, required: int, actual: int, data_type: str = "samples"):
        super().__init__(
            message=f"Insufficient {data_type}: required={required:,}, actual={actual:,}",
            error_code="CR_DATA_003",
            details={"required": required, "actual": actual, "data_type": data_type}
        )


class MissingColumnError(DataException):
    """Raised when required columns are missing."""
    
    def __init__(self, missing_columns: List[str], available_columns: Optional[List[str]] = None):
        super().__init__(
            message=f"Missing required columns: {missing_columns}",
            error_code="CR_DATA_004",
            details={"missing_columns": missing_columns, "available_columns": available_columns}
        )


class DataQualityError(DataException):
    """Raised when data quality thresholds are not met."""
    
    def __init__(self, metric: str, actual_value: float, threshold: float, comparison: str = "maximum"):
        super().__init__(
            message=f"Data quality check failed: {metric}={actual_value:.4f} exceeds {comparison} threshold of {threshold:.4f}",
            error_code="CR_DATA_005",
            details={"metric": metric, "actual_value": actual_value, "threshold": threshold}
        )


# =============================================================================
# FEATURE EXCEPTIONS
# =============================================================================

class FeatureException(CreditRiskBaseException):
    """Base exception for feature-related errors."""
    pass


class FeatureEngineeringError(FeatureException):
    """Raised when feature engineering fails."""
    
    def __init__(self, feature_name: str, reason: str, details: Optional[Dict] = None):
        super().__init__(
            message=f"Feature engineering failed for '{feature_name}': {reason}",
            error_code="CR_FEAT_001",
            details={"feature_name": feature_name, "reason": reason, **(details or {})}
        )


class WOEBinningError(FeatureException):
    """Raised when WOE binning fails."""
    
    def __init__(self, feature_name: str, reason: str, details: Optional[Dict] = None):
        super().__init__(
            message=f"WOE binning failed for '{feature_name}': {reason}",
            error_code="CR_FEAT_002",
            details={"feature_name": feature_name, "reason": reason, **(details or {})}
        )


class LowInformationValueError(FeatureException):
    """Raised when feature has insufficient Information Value."""
    
    def __init__(self, feature_name: str, iv_value: float, min_iv: float):
        super().__init__(
            message=f"Feature '{feature_name}' has low IV: {iv_value:.4f} < {min_iv:.4f}",
            error_code="CR_FEAT_003",
            details={"feature_name": feature_name, "iv_value": iv_value, "min_iv": min_iv}
        )


class HighCorrelationError(FeatureException):
    """Raised when features have high correlation."""
    
    def __init__(self, feature_1: str, feature_2: str, correlation: float, threshold: float):
        super().__init__(
            message=f"High correlation ({correlation:.4f}) between '{feature_1}' and '{feature_2}'",
            error_code="CR_FEAT_004",
            details={"feature_1": feature_1, "feature_2": feature_2, "correlation": correlation}
        )


class HighVIFError(FeatureException):
    """Raised when feature has high VIF."""
    
    def __init__(self, feature_name: str, vif_value: float, max_vif: float):
        super().__init__(
            message=f"Feature '{feature_name}' has high VIF: {vif_value:.2f} > {max_vif:.2f}",
            error_code="CR_FEAT_005",
            details={"feature_name": feature_name, "vif_value": vif_value, "max_vif": max_vif}
        )


class FeatureSelectionError(FeatureException):
    """Raised when feature selection fails."""
    
    def __init__(self, method: str, reason: str, details: Optional[Dict] = None):
        super().__init__(
            message=f"Feature selection failed using '{method}': {reason}",
            error_code="CR_FEAT_006",
            details={"method": method, "reason": reason, **(details or {})}
        )


# =============================================================================
# MODEL EXCEPTIONS
# =============================================================================

class ModelException(CreditRiskBaseException):
    """Base exception for model-related errors."""
    pass


class ModelTrainingError(ModelException):
    """Raised when model training fails."""
    
    def __init__(self, model_name: str, reason: str, details: Optional[Dict] = None):
        super().__init__(
            message=f"Model training failed for '{model_name}': {reason}",
            error_code="CR_MODEL_001",
            details={"model_name": model_name, "reason": reason, **(details or {})}
        )


class ModelNotFoundError(ModelException):
    """Raised when a requested model is not found."""
    
    def __init__(self, model_name: str, version: Optional[str] = None):
        version_str = f" (version: {version})" if version else ""
        super().__init__(
            message=f"Model not found: '{model_name}'{version_str}",
            error_code="CR_MODEL_002",
            details={"model_name": model_name, "version": version}
        )


class ModelPerformanceError(ModelException):
    """Raised when model performance is below threshold."""
    
    def __init__(self, metric_name: str, actual_value: float, threshold: float, comparison: str = "minimum"):
        super().__init__(
            message=f"Model performance below {comparison}: {metric_name}={actual_value:.4f}",
            error_code="CR_MODEL_003",
            details={"metric_name": metric_name, "actual_value": actual_value, "threshold": threshold}
        )


class ModelConvergenceError(ModelException):
    """Raised when model fails to converge."""
    
    def __init__(self, model_name: str, max_iterations: int):
        super().__init__(
            message=f"Model '{model_name}' failed to converge after {max_iterations} iterations",
            error_code="CR_MODEL_004",
            details={"model_name": model_name, "max_iterations": max_iterations}
        )


# =============================================================================
# VALIDATION EXCEPTIONS
# =============================================================================

class ValidationException(CreditRiskBaseException):
    """Base exception for validation-related errors."""
    pass


class ModelValidationError(ValidationException):
    """Raised when model validation fails."""
    
    def __init__(self, validation_type: str, failed_checks: List[str], details: Optional[Dict] = None):
        super().__init__(
            message=f"Model validation failed: {len(failed_checks)} checks failed in '{validation_type}'",
            error_code="CR_VAL_001",
            details={"validation_type": validation_type, "failed_checks": failed_checks, **(details or {})}
        )


class StabilityError(ValidationException):
    """Raised when model stability metrics exceed thresholds."""
    
    def __init__(self, metric_name: str, actual_value: float, threshold: float, severity: str = "warning"):
        super().__init__(
            message=f"Stability {severity}: {metric_name}={actual_value:.4f} exceeds {threshold:.4f}",
            error_code="CR_VAL_002",
            details={"metric_name": metric_name, "actual_value": actual_value, "threshold": threshold}
        )


# =============================================================================
# CONFIGURATION EXCEPTIONS
# =============================================================================

class ConfigurationException(CreditRiskBaseException):
    """Base exception for configuration errors."""
    pass


class ConfigLoadError(ConfigurationException):
    """Raised when configuration loading fails."""
    
    def __init__(self, config_path: str, reason: str):
        super().__init__(
            message=f"Failed to load configuration from '{config_path}': {reason}",
            error_code="CR_CFG_001",
            details={"config_path": config_path, "reason": reason}
        )


class ConfigValidationError(ConfigurationException):
    """Raised when configuration validation fails."""
    
    def __init__(self, config_section: str, invalid_params: Dict[str, str]):
        super().__init__(
            message=f"Invalid configuration in '{config_section}': {len(invalid_params)} errors",
            error_code="CR_CFG_002",
            details={"config_section": config_section, "invalid_params": invalid_params}
        )


# =============================================================================
# REGULATORY EXCEPTIONS
# =============================================================================

class RegulatoryException(CreditRiskBaseException):
    """Base exception for regulatory compliance errors."""
    pass


class FairLendingViolationError(RegulatoryException):
    """Raised when fair lending violations are detected."""
    
    def __init__(self, protected_class: str, metric: str, disparity_ratio: float, threshold: float = 0.80):
        super().__init__(
            message=f"Fair lending violation for '{protected_class}': {metric} disparity ratio = {disparity_ratio:.4f}",
            error_code="CR_REG_001",
            details={"protected_class": protected_class, "metric": metric, "disparity_ratio": disparity_ratio}
        )


class DocumentationError(RegulatoryException):
    """Raised when model documentation is incomplete."""
    
    def __init__(self, missing_sections: List[str]):
        super().__init__(
            message=f"Model documentation incomplete: {len(missing_sections)} sections missing",
            error_code="CR_REG_002",
            details={"missing_sections": missing_sections}
        )