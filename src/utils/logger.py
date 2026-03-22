"""
Logging Utility for Credit Risk Modeling
========================================

Provides standardized logging with audit trail capabilities
for regulatory compliance (SR 11-7, SOX).
"""

import logging
import sys
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional


class CreditRiskLogger:
    """
    Custom logger for Credit Risk Modeling.
    
    Features:
    - Console and file logging
    - Audit trail for regulatory compliance
    - Function call logging decorator
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if CreditRiskLogger._initialized:
            return
        
        self._setup_directories()
        self._configure_logging()
        CreditRiskLogger._initialized = True
    
    def _setup_directories(self) -> None:
        """Create log directories."""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        (log_dir / "audit").mkdir(exist_ok=True)
    
    def _configure_logging(self) -> None:
        """Configure logging handlers."""
        
        # Create formatter
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        
        # File handler - General logs
        file_handler = logging.FileHandler(
            filename=f"logs/credit_risk_{datetime.now().strftime('%Y%m%d')}.log",
            mode='a'
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        
        # File handler - Audit logs (7 year retention for compliance)
        audit_handler = logging.FileHandler(
            filename=f"logs/audit/audit_{datetime.now().strftime('%Y%m%d')}.log",
            mode='a'
        )
        audit_handler.setLevel(logging.INFO)
        audit_handler.setFormatter(formatter)
        
        # Configure root logger
        root_logger = logging.getLogger("credit_risk")
        root_logger.setLevel(logging.DEBUG)
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)
        
        # Configure audit logger
        audit_logger = logging.getLogger("audit")
        audit_logger.setLevel(logging.INFO)
        audit_logger.addHandler(audit_handler)
        audit_logger.addHandler(console_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing data...")
    """
    CreditRiskLogger()  # Ensure initialization
    return logging.getLogger(f"credit_risk.{name}")


def get_audit_logger() -> logging.Logger:
    """
    Get audit logger for regulatory compliance.
    
    Returns:
        Audit logger instance
        
    Example:
        >>> audit_logger = get_audit_logger()
        >>> audit_logger.info("Model training initiated by user_123")
    """
    CreditRiskLogger()  # Ensure initialization
    return logging.getLogger("audit")


def log_function_call(func: Callable) -> Callable:
    """
    Decorator to log function entry and exit.
    
    Args:
        func: Function to wrap
        
    Returns:
        Wrapped function with logging
        
    Example:
        >>> @log_function_call
        ... def train_model(data):
        ...     pass
    """
    logger = get_logger(func.__module__)
    
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        logger.debug(f"ENTER: {func.__name__}")
        try:
            result = func(*args, **kwargs)
            logger.debug(f"EXIT: {func.__name__} - Success")
            return result
        except Exception as e:
            logger.error(f"EXIT: {func.__name__} - Error: {str(e)}")
            raise
    
    return wrapper


def audit_log(
    action: str,
    entity: str,
    entity_id: Optional[str] = None,
    details: Optional[str] = None,
    user: str = "system"
) -> None:
    """
    Log an audit event for regulatory compliance.
    
    Args:
        action: Action performed (CREATE, READ, UPDATE, DELETE, TRAIN, EVALUATE)
        entity: Entity type (MODEL, DATA, FEATURE)
        entity_id: Optional entity identifier
        details: Optional additional details
        user: User performing the action
        
    Example:
        >>> audit_log(
        ...     action="TRAIN",
        ...     entity="MODEL",
        ...     entity_id="pd_model_v1.0",
        ...     details="Training completed with AUC=0.75",
        ...     user="data_scientist_1"
        ... )
    """
    audit_logger = get_audit_logger()
    
    message = f"ACTION={action} | ENTITY={entity}"
    if entity_id:
        message += f" | ID={entity_id}"
    if details:
        message += f" | DETAILS={details}"
    message += f" | USER={user}"
    
    audit_logger.info(message)


# =============================================================================
# Testing the logger
# =============================================================================
if __name__ == "__main__":
    # Test basic logging
    logger = get_logger(__name__)
    logger.info("Testing credit risk logger")
    logger.debug("Debug message - only in file")
    logger.warning("Warning message")
    logger.error("Error message")
    
    # Test audit logging
    audit_log(
        action="TRAIN",
        entity="MODEL",
        entity_id="pd_model_v1.0",
        details="Test audit entry",
        user="developer"
    )
    
    # Test decorator
    @log_function_call
    def sample_function(x: int) -> int:
        return x * 2
    
    result = sample_function(5)
    print(f"Result: {result}")