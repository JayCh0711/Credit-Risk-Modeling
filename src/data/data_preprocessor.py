"""
Data Preprocessing Module for Credit Risk Modeling
===================================================

Handles data cleaning, transformation, and preparation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger, audit_log
from src.utils.helpers import set_random_seed
from src.utils.constants import (
    RANDOM_SEED,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VALIDATION_RATIO,
    DEFAULT_TEST_RATIO,
    EXCLUDED_FEATURES
)

logger = get_logger(__name__)


class DataPreprocessor:
    """
    Data preprocessor for credit risk modeling.
    
    Example:
        >>> preprocessor = DataPreprocessor()
        >>> df_clean = preprocessor.fit_transform(df)
        >>> X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(df_clean)
    """
    
    def __init__(
        self,
        target_column: str = "default_flag",
        numerical_fill_strategy: str = "median",
        categorical_fill_strategy: str = "mode",
        create_missing_indicators: bool = True,
        random_state: int = RANDOM_SEED
    ):
        self.target_column = target_column
        self.numerical_fill_strategy = numerical_fill_strategy
        self.categorical_fill_strategy = categorical_fill_strategy
        self.create_missing_indicators = create_missing_indicators
        self.random_state = random_state
        
        self.numerical_fill_values_: Dict[str, float] = {}
        self.categorical_fill_values_: Dict[str, str] = {}
        self.columns_with_missing_: List[str] = []
        self.feature_columns_: List[str] = []
        self.is_fitted_ = False
        
        set_random_seed(random_state)
        logger.info("DataPreprocessor initialized")
    
    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        """Fit preprocessor to data (learn fill values)."""
        logger.info("Fitting preprocessor...")
        
        exclude_cols = EXCLUDED_FEATURES + [self.target_column]
        self.feature_columns_ = [
            col for col in df.columns 
            if col not in exclude_cols
        ]
        
        self.columns_with_missing_ = [
            col for col in self.feature_columns_
            if df[col].isnull().any()
        ]
        
        # Numerical fill values
        numerical_cols = df[self.feature_columns_].select_dtypes(
            include=['int64', 'float64', 'int8', 'int16', 'float32']
        ).columns.tolist()
        
        for col in numerical_cols:
            if df[col].isnull().any():
                if self.numerical_fill_strategy == "median":
                    self.numerical_fill_values_[col] = df[col].median()
                elif self.numerical_fill_strategy == "mean":
                    self.numerical_fill_values_[col] = df[col].mean()
                else:
                    self.numerical_fill_values_[col] = df[col].median()
        
        # Categorical fill values
        categorical_cols = df[self.feature_columns_].select_dtypes(
            include=['object', 'category']
        ).columns.tolist()
        
        for col in categorical_cols:
            if df[col].isnull().any():
                if self.categorical_fill_strategy == "mode":
                    mode_val = df[col].mode()
                    self.categorical_fill_values_[col] = mode_val[0] if len(mode_val) > 0 else "Unknown"
                else:
                    self.categorical_fill_values_[col] = "Unknown"
        
        self.is_fitted_ = True
        logger.info(
            f"Preprocessor fitted | Features: {len(self.feature_columns_)} | "
            f"Missing columns: {len(self.columns_with_missing_)}"
        )
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted preprocessor."""
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor not fitted. Call fit() first.")
        
        logger.info("Transforming data...")
        df = df.copy()
        
        # Create missing indicators
        if self.create_missing_indicators:
            for col in self.columns_with_missing_:
                if col in df.columns and df[col].isnull().any():
                    df[f"{col}_missing"] = df[col].isnull().astype(int)
        
        # Fill numerical
        for col, fill_value in self.numerical_fill_values_.items():
            if col in df.columns:
                df[col] = df[col].fillna(fill_value)
        
        # Fill categorical
        for col, fill_value in self.categorical_fill_values_.items():
            if col in df.columns:
                df[col] = df[col].fillna(fill_value)
        
        logger.info(f"Transformation complete | Shape: {df.shape}")
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform data in one step."""
        return self.fit(df).transform(df)
    
    def split_data(
        self,
        df: pd.DataFrame,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        validation_ratio: float = DEFAULT_VALIDATION_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
               pd.Series, pd.Series, pd.Series]:
        """Split data into train, validation, and test sets."""
        
        # Validate ratios
        total_ratio = train_ratio + validation_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            train_ratio /= total_ratio
            validation_ratio /= total_ratio
            test_ratio /= total_ratio
        
        logger.info(
            f"Splitting data | Train: {train_ratio:.0%}, "
            f"Val: {validation_ratio:.0%}, Test: {test_ratio:.0%}"
        )
        
        # Separate features and target
        exclude_cols = EXCLUDED_FEATURES + [self.target_column]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        y = df[self.target_column]
        
        stratify_col = y if stratify else None
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_ratio,
            random_state=self.random_state,
            stratify=stratify_col
        )
        
        # Second split: separate train and validation
        val_size_adjusted = validation_ratio / (train_ratio + validation_ratio)
        stratify_col_temp = y_temp if stratify else None
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=self.random_state,
            stratify=stratify_col_temp
        )
        
        logger.info(
            f"Split complete | "
            f"Train: {len(X_train):,} ({y_train.mean():.2%} default) | "
            f"Val: {len(X_val):,} ({y_val.mean():.2%} default) | "
            f"Test: {len(X_test):,} ({y_test.mean():.2%} default)"
        )
        
        audit_log(
            action="SPLIT",
            entity="DATA",
            details=f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature column names."""
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor not fitted.")
        return self.feature_columns_.copy()
    
    def get_preprocessing_summary(self) -> Dict[str, Any]:
        """Get summary of preprocessing operations."""
        return {
            "is_fitted": self.is_fitted_,
            "n_features": len(self.feature_columns_),
            "n_columns_with_missing": len(self.columns_with_missing_),
            "numerical_fill_values": self.numerical_fill_values_,
            "categorical_fill_values": self.categorical_fill_values_
        }