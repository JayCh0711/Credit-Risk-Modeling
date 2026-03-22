"""
Data Loading Module for Credit Risk Modeling
=============================================

Handles loading data from various sources with validation
and audit logging for regulatory compliance.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.exceptions import DataLoadError, MissingColumnError
from src.data.schema import ExpectedColumns

logger = get_logger(__name__)


class DataLoader:
    """
    Production-grade data loader for credit risk modeling.
    
    Features:
    - Multiple file format support (CSV, Excel, Parquet)
    - Automatic data type optimization
    - Audit logging for compliance
    
    Example:
        >>> loader = DataLoader()
        >>> df = loader.load_csv("data/raw/credit_data.csv")
    """
    
    SUPPORTED_FORMATS = ['.csv', '.xlsx', '.xls', '.parquet']
    
    def __init__(self, optimize_memory: bool = True):
        self.optimize_memory = optimize_memory
        logger.info("DataLoader initialized")
    
    def load_csv(
        self,
        filepath: Union[str, Path],
        **kwargs
    ) -> pd.DataFrame:
        """Load data from CSV file."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise DataLoadError(source=str(filepath), reason="File not found")
        
        logger.info(f"Loading CSV: {filepath}")
        
        try:
            df = pd.read_csv(filepath, **kwargs)
            df = self._post_load_processing(df, filepath)
            return df
        except Exception as e:
            raise DataLoadError(source=str(filepath), reason=str(e))
    
    def load_excel(
        self,
        filepath: Union[str, Path],
        sheet_name: Union[str, int] = 0,
        **kwargs
    ) -> pd.DataFrame:
        """Load data from Excel file."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise DataLoadError(source=str(filepath), reason="File not found")
        
        logger.info(f"Loading Excel: {filepath}")
        
        try:
            df = pd.read_excel(filepath, sheet_name=sheet_name, **kwargs)
            df = self._post_load_processing(df, filepath)
            return df
        except Exception as e:
            raise DataLoadError(source=str(filepath), reason=str(e))
    
    def load_parquet(
        self,
        filepath: Union[str, Path],
        **kwargs
    ) -> pd.DataFrame:
        """Load data from Parquet file."""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise DataLoadError(source=str(filepath), reason="File not found")
        
        logger.info(f"Loading Parquet: {filepath}")
        
        try:
            df = pd.read_parquet(filepath, **kwargs)
            df = self._post_load_processing(df, filepath)
            return df
        except Exception as e:
            raise DataLoadError(source=str(filepath), reason=str(e))
    
    def load_auto(
        self,
        filepath: Union[str, Path],
        **kwargs
    ) -> pd.DataFrame:
        """Automatically detect file format and load data."""
        filepath = Path(filepath)
        suffix = filepath.suffix.lower()
        
        if suffix == '.csv':
            return self.load_csv(filepath, **kwargs)
        elif suffix in ['.xlsx', '.xls']:
            return self.load_excel(filepath, **kwargs)
        elif suffix == '.parquet':
            return self.load_parquet(filepath, **kwargs)
        else:
            raise DataLoadError(
                source=str(filepath),
                reason=f"Unsupported format: {suffix}"
            )
    
    def _post_load_processing(
        self,
        df: pd.DataFrame,
        source: Path
    ) -> pd.DataFrame:
        """Post-load processing: optimization and logging."""
        if self.optimize_memory:
            df = self._optimize_dtypes(df)
        
        memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
        
        logger.info(
            f"Loaded {len(df):,} rows, {len(df.columns)} columns | "
            f"Memory: {memory_mb:.2f} MB"
        )
        
        audit_log(
            action="LOAD",
            entity="DATA",
            entity_id=source.name,
            details=f"Rows: {len(df)}, Columns: {len(df.columns)}"
        )
        
        return df
    
    def _optimize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame memory by downcasting types."""
        import numpy as np
        
        df = df.copy()
        
        for col in df.columns:
            col_type = df[col].dtype
            
            if col_type in ['int64', 'int32']:
                df[col] = pd.to_numeric(df[col], downcast='integer')
            elif col_type in ['float64']:
                df[col] = pd.to_numeric(df[col], downcast='float')
            elif col_type == 'object':
                num_unique = df[col].nunique()
                num_total = len(df[col])
                if num_unique / num_total < 0.5:
                    df[col] = df[col].astype('category')
        
        return df
    
    def validate_required_columns(
        self,
        df: pd.DataFrame,
        required_columns: Optional[List[str]] = None
    ) -> bool:
        """Validate that required columns exist."""
        if required_columns is None:
            required_columns = ExpectedColumns.REQUIRED
        
        missing = set(required_columns) - set(df.columns)
        
        if missing:
            raise MissingColumnError(
                missing_columns=list(missing),
                available_columns=list(df.columns)
            )
        
        logger.info(f"All {len(required_columns)} required columns present")
        return True


def load_credit_data(
    filepath: Union[str, Path],
    validate: bool = True
) -> pd.DataFrame:
    """Convenience function to load credit risk data."""
    loader = DataLoader(optimize_memory=True)
    df = loader.load_auto(filepath)
    
    if validate:
        loader.validate_required_columns(df)
    
    return df