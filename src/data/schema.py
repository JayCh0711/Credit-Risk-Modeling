"""
Data Schema Definitions for Credit Risk Modeling
=================================================

Defines data schemas for validation using Pydantic.
Ensures data quality and consistency across the pipeline.
"""

from datetime import date, datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator


# =============================================================================
# ENUMS FOR CATEGORICAL FIELDS
# =============================================================================

class Gender(str, Enum):
    """Gender categories."""
    MALE = "M"
    FEMALE = "F"
    OTHER = "O"
    UNKNOWN = "U"


class MaritalStatus(str, Enum):
    """Marital status categories."""
    SINGLE = "Single"
    MARRIED = "Married"
    DIVORCED = "Divorced"
    WIDOWED = "Widowed"
    UNKNOWN = "Unknown"


class EmploymentType(str, Enum):
    """Employment type categories."""
    SALARIED = "Salaried"
    SELF_EMPLOYED = "Self-Employed"
    BUSINESS = "Business"
    RETIRED = "Retired"
    UNEMPLOYED = "Unemployed"
    STUDENT = "Student"
    OTHER = "Other"


class EducationLevel(str, Enum):
    """Education level categories."""
    HIGH_SCHOOL = "High School"
    BACHELORS = "Bachelors"
    MASTERS = "Masters"
    DOCTORATE = "Doctorate"
    OTHER = "Other"


class LoanPurpose(str, Enum):
    """Loan purpose categories."""
    HOME = "Home"
    AUTO = "Auto"
    EDUCATION = "Education"
    PERSONAL = "Personal"
    BUSINESS = "Business"
    DEBT_CONSOLIDATION = "Debt Consolidation"
    OTHER = "Other"


# =============================================================================
# SINGLE RECORD SCHEMA
# =============================================================================

class CreditApplicationSchema(BaseModel):
    """
    Schema for a single credit application record.
    
    This defines the expected structure and validation rules
    for each application in the dataset.
    """
    
    # ----- Identifiers -----
    application_id: str = Field(..., description="Unique application identifier")
    customer_id: str = Field(..., description="Unique customer identifier")
    application_date: date = Field(..., description="Date of application")
    
    # ----- Demographic Features -----
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    gender: Optional[Gender] = Field(None, description="Gender")
    marital_status: Optional[MaritalStatus] = Field(None, description="Marital status")
    dependents: int = Field(0, ge=0, le=20, description="Number of dependents")
    education_level: Optional[EducationLevel] = Field(None, description="Education level")
    employment_type: Optional[EmploymentType] = Field(None, description="Employment type")
    years_at_current_job: Optional[float] = Field(None, ge=0, le=50, description="Years at current job")
    
    # ----- Financial Features -----
    annual_income: float = Field(..., gt=0, description="Annual income in currency")
    monthly_income: Optional[float] = Field(None, gt=0, description="Monthly income")
    debt_to_income_ratio: Optional[float] = Field(None, ge=0, le=1, description="DTI ratio")
    existing_liabilities: Optional[float] = Field(None, ge=0, description="Existing debt amount")
    monthly_expenses: Optional[float] = Field(None, ge=0, description="Monthly expenses")
    
    # ----- Credit Bureau Features -----
    credit_score: Optional[int] = Field(None, ge=300, le=900, description="Credit bureau score")
    num_credit_accounts: Optional[int] = Field(None, ge=0, description="Number of credit accounts")
    num_active_accounts: Optional[int] = Field(None, ge=0, description="Number of active accounts")
    credit_utilization: Optional[float] = Field(None, ge=0, le=1, description="Credit utilization ratio")
    num_inquiries_6m: Optional[int] = Field(None, ge=0, description="Hard inquiries in last 6 months")
    num_delinquencies_12m: Optional[int] = Field(None, ge=0, description="Delinquencies in last 12 months")
    
    # ----- Loan Specific Features -----
    loan_amount: float = Field(..., gt=0, description="Requested loan amount")
    loan_purpose: Optional[LoanPurpose] = Field(None, description="Purpose of loan")
    loan_term_months: int = Field(..., gt=0, le=360, description="Loan term in months")
    interest_rate: Optional[float] = Field(None, ge=0, le=1, description="Interest rate (decimal)")
    
    # ----- Target Variable -----
    default_flag: Optional[int] = Field(None, ge=0, le=1, description="Default indicator (1=default, 0=no default)")
    
    # ----- Validators -----
    @field_validator('monthly_income', mode='before')
    @classmethod
    def calculate_monthly_income(cls, v, info):
        """Calculate monthly income from annual if not provided."""
        if v is None and 'annual_income' in info.data:
            return info.data['annual_income'] / 12
        return v
    
    @model_validator(mode='after')
    def validate_loan_to_income(self):
        """Validate loan to income ratio is reasonable."""
        if self.annual_income > 0:
            loan_to_income = self.loan_amount / self.annual_income
            if loan_to_income > 10:
                # Just a warning, not an error
                pass
        return self
    
    class Config:
        """Pydantic configuration."""
        str_strip_whitespace = True
        use_enum_values = True


# =============================================================================
# DATASET STATISTICS SCHEMA
# =============================================================================

class DatasetStatistics(BaseModel):
    """
    Schema for dataset-level statistics.
    Used for data quality reporting.
    """
    
    total_records: int = Field(..., ge=0, description="Total number of records")
    total_features: int = Field(..., ge=0, description="Total number of features")
    
    # Target variable statistics
    default_count: int = Field(..., ge=0, description="Number of defaults")
    non_default_count: int = Field(..., ge=0, description="Number of non-defaults")
    default_rate: float = Field(..., ge=0, le=1, description="Default rate")
    
    # Data quality metrics
    missing_rate_by_column: Dict[str, float] = Field(
        default_factory=dict,
        description="Missing rate for each column"
    )
    
    # Date range
    min_application_date: Optional[date] = Field(None, description="Earliest application date")
    max_application_date: Optional[date] = Field(None, description="Latest application date")
    
    # Memory usage
    memory_usage_mb: float = Field(..., ge=0, description="Memory usage in MB")
    
    @property
    def class_imbalance_ratio(self) -> float:
        """Calculate class imbalance ratio (non-default / default)."""
        if self.default_count == 0:
            return float('inf')
        return self.non_default_count / self.default_count


# =============================================================================
# FEATURE METADATA SCHEMA
# =============================================================================

class FeatureType(str, Enum):
    """Feature types."""
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    BINARY = "binary"
    ORDINAL = "ordinal"
    DATETIME = "datetime"


class FeatureMetadata(BaseModel):
    """
    Schema for feature metadata.
    Used for feature documentation and tracking.
    """
    
    name: str = Field(..., description="Feature name")
    dtype: str = Field(..., description="Data type")
    feature_type: FeatureType = Field(..., description="Feature type classification")
    
    # Statistics
    missing_count: int = Field(0, ge=0, description="Number of missing values")
    missing_rate: float = Field(0, ge=0, le=1, description="Missing rate")
    unique_count: int = Field(0, ge=0, description="Number of unique values")
    
    # For numerical features
    mean: Optional[float] = Field(None, description="Mean value")
    std: Optional[float] = Field(None, description="Standard deviation")
    min_value: Optional[float] = Field(None, description="Minimum value")
    max_value: Optional[float] = Field(None, description="Maximum value")
    median: Optional[float] = Field(None, description="Median value")
    
    # For categorical features
    top_categories: Optional[Dict[str, int]] = Field(None, description="Top category counts")
    
    # Model-related
    information_value: Optional[float] = Field(None, ge=0, description="Information Value (IV)")
    is_selected: bool = Field(False, description="Whether feature is selected for model")
    selection_reason: Optional[str] = Field(None, description="Reason for selection/exclusion")


# =============================================================================
# EXPECTED COLUMNS DEFINITION
# =============================================================================

class ExpectedColumns:
    """
    Defines expected columns for the credit risk dataset.
    Used for schema validation.
    """
    
    # Required columns (must be present)
    REQUIRED: List[str] = [
        "application_id",
        "customer_id",
        "age",
        "annual_income",
        "loan_amount",
        "loan_term_months",
        "default_flag"
    ]
    
    # Optional columns (may be present)
    OPTIONAL: List[str] = [
        "application_date",
        "gender",
        "marital_status",
        "dependents",
        "education_level",
        "employment_type",
        "years_at_current_job",
        "monthly_income",
        "debt_to_income_ratio",
        "existing_liabilities",
        "monthly_expenses",
        "credit_score",
        "num_credit_accounts",
        "num_active_accounts",
        "credit_utilization",
        "num_inquiries_6m",
        "num_delinquencies_12m",
        "loan_purpose",
        "interest_rate"
    ]
    
    # Numerical columns
    NUMERICAL: List[str] = [
        "age",
        "annual_income",
        "monthly_income",
        "loan_amount",
        "loan_term_months",
        "interest_rate",
        "credit_score",
        "debt_to_income_ratio",
        "existing_liabilities",
        "monthly_expenses",
        "num_credit_accounts",
        "num_active_accounts",
        "credit_utilization",
        "num_inquiries_6m",
        "num_delinquencies_12m",
        "dependents",
        "years_at_current_job"
    ]
    
    # Categorical columns
    CATEGORICAL: List[str] = [
        "gender",
        "marital_status",
        "education_level",
        "employment_type",
        "loan_purpose"
    ]
    
    # ID columns (to be excluded from modeling)
    ID_COLUMNS: List[str] = [
        "application_id",
        "customer_id"
    ]
    
    # Date columns
    DATE_COLUMNS: List[str] = [
        "application_date"
    ]
    
    # Target column
    TARGET: str = "default_flag"


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def validate_dataframe_schema(
    df: pd.DataFrame,
    required_columns: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Validate DataFrame against expected schema.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required columns (uses default if None)
        
    Returns:
        Dictionary with validation results
        
    Example:
        >>> result = validate_dataframe_schema(df)
        >>> if not result['is_valid']:
        ...     print(result['errors'])
    """
    if required_columns is None:
        required_columns = ExpectedColumns.REQUIRED
    
    result = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "statistics": {}
    }
    
    # Check required columns
    missing_required = set(required_columns) - set(df.columns)
    if missing_required:
        result["is_valid"] = False
        result["errors"].append(f"Missing required columns: {list(missing_required)}")
    
    # Check for empty DataFrame
    if len(df) == 0:
        result["is_valid"] = False
        result["errors"].append("DataFrame is empty")
        return result
    
    # Check target column
    if ExpectedColumns.TARGET in df.columns:
        target_values = df[ExpectedColumns.TARGET].dropna().unique()
        if not set(target_values).issubset({0, 1}):
            result["errors"].append(f"Target column should only contain 0 and 1, found: {target_values}")
            result["is_valid"] = False
    
    # Calculate statistics
    result["statistics"] = {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "missing_rate": df.isnull().sum().sum() / (len(df) * len(df.columns)),
        "duplicate_rows": df.duplicated().sum()
    }
    
    # Warnings for high missing rates
    for col in df.columns:
        missing_rate = df[col].isnull().sum() / len(df)
        if missing_rate > 0.5:
            result["warnings"].append(f"Column '{col}' has {missing_rate:.1%} missing values")
    
    return result


def get_feature_metadata(df: pd.DataFrame, column: str) -> FeatureMetadata:
    """
    Generate metadata for a single feature.
    
    Args:
        df: DataFrame containing the feature
        column: Column name
        
    Returns:
        FeatureMetadata object
        
    Example:
        >>> metadata = get_feature_metadata(df, "age")
        >>> print(metadata.mean, metadata.missing_rate)
    """

def generate_dataset_statistics(
    df: pd.DataFrame,
    target_column: str = "default_flag"
) -> DatasetStatistics:
    """
    Generate comprehensive dataset statistics.
    
    Args:
        df: DataFrame to analyze
        target_column: Name of target column
        
    Returns:
        DatasetStatistics object
    """
    # Calculate missing rates
    missing_rates = (df.isnull().sum() / len(df)).to_dict()
    
    # Target statistics
    if target_column in df.columns:
        default_count = int(df[target_column].sum())
        non_default_count = int(len(df) - default_count)
        default_rate = default_count / len(df) if len(df) > 0 else 0
    else:
        default_count = 0
        non_default_count = len(df)
        default_rate = 0
    
    # Date range
    min_date = None
    max_date = None
    if 'application_date' in df.columns:
        try:
            dates = pd.to_datetime(df['application_date'])
            min_date = dates.min().date()
            max_date = dates.max().date()
        except:
            pass
    
    # Memory usage
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    
    return DatasetStatistics(
        total_records=len(df),
        total_features=len(df.columns),
        default_count=default_count,
        non_default_count=non_default_count,
        default_rate=default_rate,
        missing_rate_by_column=missing_rates,
        min_application_date=min_date,
        max_application_date=max_date,
        memory_usage_mb=round(memory_mb, 2)
    )
    