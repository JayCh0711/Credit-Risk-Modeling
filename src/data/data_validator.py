"""
Data Validation Module for Credit Risk Modeling
================================================

Comprehensive data validation for regulatory compliance.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.exceptions import (
    DataValidationError,
    InsufficientDataError,
    DataQualityError
)
from src.utils.constants import (
    MIN_SAMPLES,
    MIN_DEFAULTS,
    MIN_DEFAULT_RATE,
    PROHIBITED_FEATURES,
    EXCLUDED_FEATURES
)
from src.data.schema import ExpectedColumns

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Container for validation results."""
    is_valid: bool = True
    checks_passed: List[str] = field(default_factory=list)
    checks_failed: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    
    def add_passed(self, check_name: str) -> None:
        self.checks_passed.append(check_name)
    
    def add_failed(self, check_name: str, reason: str) -> None:
        self.checks_failed.append(f"{check_name}: {reason}")
        self.is_valid = False
    
    def add_warning(self, message: str) -> None:
        self.warnings.append(message)
    
    def summary(self) -> str:
        total = len(self.checks_passed) + len(self.checks_failed)
        return (
            f"Validation: {'PASSED' if self.is_valid else 'FAILED'} | "
            f"Checks: {len(self.checks_passed)}/{total} passed | "
            f"Warnings: {len(self.warnings)}"
        )


class DataValidator:
    """
    Comprehensive data validator for credit risk modeling.
    
    Example:
        >>> validator = DataValidator()
        >>> result = validator.validate(df)
        >>> print(result.summary())
    """
    
    def __init__(
        self,
        min_samples: int = MIN_SAMPLES,
        min_defaults: int = MIN_DEFAULTS,
        min_default_rate: float = MIN_DEFAULT_RATE,
        max_missing_rate: float = 0.70,
        target_column: str = "default_flag"
    ):
        self.min_samples = min_samples
        self.min_defaults = min_defaults
        self.min_default_rate = min_default_rate
        self.max_missing_rate = max_missing_rate
        self.target_column = target_column
        logger.info("DataValidator initialized")
    
    def validate(
        self,
        df: pd.DataFrame,
        raise_on_failure: bool = False
    ) -> ValidationResult:
        """Run all validation checks on DataFrame."""
        logger.info("Starting data validation...")
        result = ValidationResult()
        
        self._check_not_empty(df, result)
        self._check_required_columns(df, result)
        self._check_target_variable(df, result)
        self._check_sample_size(df, result)
        self._check_default_rate(df, result)
        self._check_missing_values(df, result)
        self._check_duplicates(df, result)
        self._check_prohibited_features(df, result)
        
        result.statistics = self._compute_statistics(df)
        
        logger.info(result.summary())
        
        audit_log(
            action="VALIDATE",
            entity="DATA",
            details=result.summary()
        )
        
        if raise_on_failure and not result.is_valid:
            raise DataValidationError(
                validation_type="comprehensive",
                failures=result.checks_failed
            )
        
        return result
    
    def _check_not_empty(self, df, result):
        if len(df) == 0:
            result.add_failed("not_empty", "DataFrame is empty")
        else:
            result.add_passed("not_empty")
    
    def _check_required_columns(self, df, result):
        required = ExpectedColumns.REQUIRED
        missing = set(required) - set(df.columns)
        if missing:
            result.add_failed("required_columns", f"Missing: {list(missing)}")
        else:
            result.add_passed("required_columns")
    
    def _check_target_variable(self, df, result):
        if self.target_column not in df.columns:
            result.add_failed("target_variable", f"Target '{self.target_column}' not found")
            return
        
        target = df[self.target_column]
        
        if target.isnull().any():
            missing_pct = target.isnull().mean() * 100
            result.add_warning(f"Target has {missing_pct:.2f}% missing values")
        
        unique_values = target.dropna().unique()
        if not set(unique_values).issubset({0, 1}):
            result.add_failed("target_variable", f"Target must be binary (0/1), found: {unique_values}")
        else:
            result.add_passed("target_variable")
    
    def _check_sample_size(self, df, result):
        n_samples = len(df)
        if n_samples < self.min_samples:
            result.add_failed("sample_size", f"Insufficient: {n_samples:,} < {self.min_samples:,}")
        else:
            result.add_passed("sample_size")
        
        if self.target_column in df.columns:
            n_defaults = df[self.target_column].sum()
            if n_defaults < self.min_defaults:
                result.add_failed("minimum_defaults", f"Insufficient: {n_defaults:,} < {self.min_defaults:,}")
            else:
                result.add_passed("minimum_defaults")
    
    def _check_default_rate(self, df, result):
        if self.target_column not in df.columns:
            return
        
        default_rate = df[self.target_column].mean()
        
        if default_rate < self.min_default_rate:
            result.add_warning(f"Low default rate: {default_rate:.4f}")
        
        if default_rate > 0.5:
            result.add_warning(f"High default rate: {default_rate:.4f}")
        
        result.add_passed("default_rate_check")
    
    def _check_missing_values(self, df, result):
        for col in df.columns:
            missing_rate = df[col].isnull().mean()
            if missing_rate > self.max_missing_rate:
                result.add_warning(f"Column '{col}' has {missing_rate:.1%} missing values")
        
        result.add_passed("missing_values_check")
    
    def _check_duplicates(self, df, result):
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            result.add_warning(f"Found {n_duplicates:,} duplicate rows")
        
        if 'application_id' in df.columns:
            dup_ids = df['application_id'].duplicated().sum()
            if dup_ids > 0:
                result.add_failed("duplicate_ids", f"Found {dup_ids:,} duplicate application_ids")
            else:
                result.add_passed("duplicate_ids")
        
        result.add_passed("duplicates_check")
    
    def _check_prohibited_features(self, df, result):
        found_prohibited = set(df.columns) & set(PROHIBITED_FEATURES)
        if found_prohibited:
            result.add_warning(f"Prohibited features found: {list(found_prohibited)}")
        result.add_passed("prohibited_features_check")
    
    def _compute_statistics(self, df):
        stats = {
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "memory_mb": df.memory_usage(deep=True).sum() / (1024**2),
            "missing_rate_overall": df.isnull().sum().sum() / (len(df) * len(df.columns))
        }
        
        if self.target_column in df.columns:
            stats["default_rate"] = df[self.target_column].mean()
            stats["n_defaults"] = int(df[self.target_column].sum())
            stats["n_non_defaults"] = int(len(df) - df[self.target_column].sum())
        
        return stats


def validate_credit_data(
    df: pd.DataFrame,
    raise_on_failure: bool = True
) -> ValidationResult:
    """Convenience function to validate credit risk data."""
    validator = DataValidator()
    return validator.validate(df, raise_on_failure=raise_on_failure)