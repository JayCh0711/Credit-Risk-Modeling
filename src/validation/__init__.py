"""
Validation Module
=================

Model validation, champion-challenger comparison, and backtesting
for credit risk models. Implements SR 11-7 requirements.
"""

from src.validation.model_validator import (
    ModelValidator,
    ValidationReport,
    ValidationFinding,
    ValidationStatus,
    FindingSeverity,
)

from src.validation.champion_challenger import (
    ChampionChallengerFramework,
    ComparisonResult,
    ComparisonOutcome,
    ModelCandidate,
)

from src.validation.backtesting import (
    Backtester,
    BacktestReport,
    BacktestPeriodResult,
)

__all__ = [
    # Model Validator
    "ModelValidator",
    "ValidationReport",
    "ValidationFinding",
    "ValidationStatus",
    "FindingSeverity",
    # Champion-Challenger
    "ChampionChallengerFramework",
    "ComparisonResult",
    "ComparisonOutcome",
    "ModelCandidate",
    # Backtesting
    "Backtester",
    "BacktestReport",
    "BacktestPeriodResult",
]