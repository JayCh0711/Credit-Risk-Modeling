"""
Core Evaluation Metrics for Credit Risk Models
===============================================

Implements standard metrics for model evaluation:
- Classification metrics
- Probability metrics
- Business metrics
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    classification_report
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


def calculate_basic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate basic classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional)
        
    Returns:
        Dictionary of metrics
        
    Example:
        >>> metrics = calculate_basic_metrics(y_true, y_pred, y_proba)
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_proba is not None:
        metrics["auc"] = roc_auc_score(y_true, y_proba)
        metrics["avg_precision"] = average_precision_score(y_true, y_proba)
        metrics["log_loss"] = log_loss(y_true, y_proba)
        metrics["brier_score"] = brier_score_loss(y_true, y_proba)
    
    return metrics


def calculate_confusion_matrix_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, Any]:
    """
    Calculate confusion matrix and derived metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with confusion matrix metrics
    """
    cm = confusion_matrix(y_true, y_pred)
    
    tn, fp, fn, tp = cm.ravel()
    
    total = tn + fp + fn + tp
    
    return {
        "confusion_matrix": cm,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "total_samples": int(total),
        "true_positive_rate": tp / (tp + fn) if (tp + fn) > 0 else 0,  # Recall/Sensitivity
        "true_negative_rate": tn / (tn + fp) if (tn + fp) > 0 else 0,  # Specificity
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
        "positive_predictive_value": tp / (tp + fp) if (tp + fp) > 0 else 0,  # Precision
        "negative_predictive_value": tn / (tn + fn) if (tn + fn) > 0 else 0,
    }


def calculate_gini(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Calculate Gini coefficient.
    
    Gini = 2 * AUC - 1
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        
    Returns:
        Gini coefficient
    """
    auc = roc_auc_score(y_true, y_proba)
    return 2 * auc - 1


def calculate_ks_statistic(
    y_true: np.ndarray,
    y_proba: np.ndarray
) -> Tuple[float, float]:
    """
    Calculate Kolmogorov-Smirnov statistic.
    
    KS measures the maximum separation between cumulative
    distributions of goods and bads.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        
    Returns:
        Tuple of (KS statistic, threshold at max KS)
        
    Example:
        >>> ks_stat, ks_threshold = calculate_ks_statistic(y_true, y_proba)
    """
    # Create DataFrame for calculation
    df = pd.DataFrame({
        'target': y_true,
        'proba': y_proba
    }).sort_values('proba', ascending=False)
    
    # Calculate cumulative distributions
    total_goods = (df['target'] == 0).sum()
    total_bads = (df['target'] == 1).sum()
    
    df['cum_goods'] = (df['target'] == 0).cumsum() / total_goods
    df['cum_bads'] = (df['target'] == 1).cumsum() / total_bads
    
    # KS is maximum difference
    df['ks'] = abs(df['cum_bads'] - df['cum_goods'])
    
    ks_stat = df['ks'].max()
    ks_threshold = df.loc[df['ks'].idxmax(), 'proba']
    
    return ks_stat, ks_threshold


def calculate_decile_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10
) -> pd.DataFrame:
    """
    Calculate metrics by probability decile.
    
    This is essential for model validation and
    regulatory reporting.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        n_bins: Number of bins (default 10 for deciles)
        
    Returns:
        DataFrame with decile analysis
        
    Example:
        >>> decile_df = calculate_decile_metrics(y_true, y_proba)
    """
    df = pd.DataFrame({
        'target': y_true,
        'proba': y_proba
    })
    
    # Create deciles (1 = highest risk, 10 = lowest risk)
    df['decile'] = pd.qcut(
        df['proba'], 
        q=n_bins, 
        labels=range(n_bins, 0, -1),
        duplicates='drop'
    )
    
    # Aggregate by decile
    decile_summary = df.groupby('decile').agg(
        count=('target', 'count'),
        n_defaults=('target', 'sum'),
        avg_proba=('proba', 'mean'),
        min_proba=('proba', 'min'),
        max_proba=('proba', 'max')
    ).reset_index()
    
    # Calculate rates
    decile_summary['n_non_defaults'] = decile_summary['count'] - decile_summary['n_defaults']
    decile_summary['default_rate'] = decile_summary['n_defaults'] / decile_summary['count']
    
    # Calculate cumulative metrics
    total_defaults = decile_summary['n_defaults'].sum()
    total_non_defaults = decile_summary['n_non_defaults'].sum()
    
    decile_summary['cum_defaults'] = decile_summary['n_defaults'].cumsum()
    decile_summary['cum_non_defaults'] = decile_summary['n_non_defaults'].cumsum()
    
    decile_summary['cum_default_rate'] = decile_summary['cum_defaults'] / total_defaults
    decile_summary['cum_non_default_rate'] = decile_summary['cum_non_defaults'] / total_non_defaults
    
    # KS at each decile
    decile_summary['ks'] = abs(
        decile_summary['cum_default_rate'] - decile_summary['cum_non_default_rate']
    )
    
    # Capture rate
    decile_summary['capture_rate'] = decile_summary['cum_default_rate']
    
    # Lift
    overall_default_rate = total_defaults / (total_defaults + total_non_defaults)
    decile_summary['lift'] = decile_summary['default_rate'] / overall_default_rate
    
    return decile_summary


def calculate_lift_chart_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10
) -> pd.DataFrame:
    """
    Calculate data for lift chart visualization.
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        n_bins: Number of bins
        
    Returns:
        DataFrame with lift chart data
    """
    decile_df = calculate_decile_metrics(y_true, y_proba, n_bins)
    
    lift_data = decile_df[['decile', 'count', 'n_defaults', 'default_rate', 
                           'capture_rate', 'lift']].copy()
    
    # Add cumulative population percentage
    lift_data['cum_population_pct'] = lift_data['count'].cumsum() / lift_data['count'].sum()
    
    return lift_data


def calculate_gains_chart_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_points: int = 100
) -> pd.DataFrame:
    """
    Calculate data for gains chart (CAP curve).
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        n_points: Number of points on curve
        
    Returns:
        DataFrame with gains chart data
    """
    df = pd.DataFrame({
        'target': y_true,
        'proba': y_proba
    }).sort_values('proba', ascending=False)
    
    total_positives = df['target'].sum()
    total_samples = len(df)
    
    gains_data = []
    
    for i in range(n_points + 1):
        pct = i / n_points
        n_samples = int(pct * total_samples)
        
        if n_samples > 0:
            captured = df.head(n_samples)['target'].sum()
        else:
            captured = 0
        
        gains_data.append({
            'population_pct': pct,
            'captured_defaults': captured,
            'captured_pct': captured / total_positives if total_positives > 0 else 0
        })
    
    gains_df = pd.DataFrame(gains_data)
    
    # Add random model line
    gains_df['random_model'] = gains_df['population_pct']
    
    # Add perfect model line
    gains_df['perfect_model'] = np.minimum(
        gains_df['population_pct'] * total_samples / total_positives, 1
    )
    
    return gains_df