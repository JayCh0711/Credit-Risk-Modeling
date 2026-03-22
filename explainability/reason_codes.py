"""
Reason Code Generator for Credit Risk
=======================================

Generates adverse action reason codes as required by:
- Equal Credit Opportunity Act (ECOA)
- Regulation B
- Fair Credit Reporting Act (FCRA)

Every credit denial must include top reasons for the decision.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log

logger = get_logger(__name__)


@dataclass
class ReasonCode:
    """Individual reason code."""
    rank: int
    feature: str
    reason_text: str
    impact_score: float
    direction: str  # "negative" or "positive"
    feature_value: Optional[Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "feature": self.feature,
            "reason_text": self.reason_text,
            "impact_score": round(self.impact_score, 4),
            "direction": self.direction,
            "feature_value": self.feature_value
        }


@dataclass
class ApplicationDecision:
    """Complete decision with reason codes."""
    application_id: str
    score: Optional[float]
    probability_of_default: float
    decision: str  # "APPROVED", "DECLINED", "REVIEW"
    reason_codes: List[ReasonCode]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "application_id": self.application_id,
            "score": self.score,
            "probability_of_default": round(self.probability_of_default, 4),
            "decision": self.decision,
            "reason_codes": [r.to_dict() for r in self.reason_codes]
        }
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Application: {self.application_id}",
            f"Decision: {self.decision}",
            f"PD: {self.probability_of_default:.4f}"
        ]
        
        if self.score is not None:
            lines.append(f"Score: {self.score}")
        
        if self.reason_codes:
            lines.append("Reason Codes:")
            for rc in self.reason_codes:
                lines.append(f"  {rc.rank}. {rc.reason_text}")
        
        return "\n".join(lines)


# Mapping features to human-readable reason descriptions
DEFAULT_REASON_MAPPING = {
    # Credit Bureau Features
    "credit_score": {
        "negative": "Credit bureau score is below acceptable threshold",
        "positive": "Credit bureau score meets acceptable standards"
    },
    "credit_score_woe": {
        "negative": "Credit bureau score is below acceptable threshold",
        "positive": "Credit bureau score meets acceptable standards"
    },
    "num_delinquencies_12m": {
        "negative": "Recent payment delinquencies on credit report",
        "positive": "Clean recent payment history"
    },
    "num_delinquencies_12m_woe": {
        "negative": "Recent payment delinquencies on credit report",
        "positive": "Clean recent payment history"
    },
    "credit_utilization": {
        "negative": "High utilization of available credit",
        "positive": "Responsible utilization of available credit"
    },
    "credit_utilization_woe": {
        "negative": "High utilization of available credit",
        "positive": "Responsible utilization of available credit"
    },
    "num_inquiries_6m": {
        "negative": "Too many recent credit inquiries",
        "positive": "Acceptable number of recent inquiries"
    },
    "num_inquiries_6m_woe": {
        "negative": "Too many recent credit inquiries",
        "positive": "Acceptable number of recent inquiries"
    },
    "num_credit_accounts": {
        "negative": "Insufficient credit history or too many accounts",
        "positive": "Well-established credit history"
    },
    "num_credit_accounts_woe": {
        "negative": "Insufficient credit history or too many accounts",
        "positive": "Well-established credit history"
    },
    
    # Financial Features
    "annual_income": {
        "negative": "Insufficient income relative to obligations",
        "positive": "Income meets requirements"
    },
    "annual_income_woe": {
        "negative": "Insufficient income relative to obligations",
        "positive": "Income meets requirements"
    },
    "debt_to_income_ratio": {
        "negative": "High debt-to-income ratio",
        "positive": "Manageable debt-to-income ratio"
    },
    "debt_to_income_ratio_woe": {
        "negative": "High debt-to-income ratio",
        "positive": "Manageable debt-to-income ratio"
    },
    "existing_liabilities": {
        "negative": "High existing debt obligations",
        "positive": "Manageable existing obligations"
    },
    "existing_liabilities_woe": {
        "negative": "High existing debt obligations",
        "positive": "Manageable existing obligations"
    },
    
    # Loan Features
    "loan_amount": {
        "negative": "Requested loan amount is too high",
        "positive": "Loan amount is within acceptable range"
    },
    "loan_amount_woe": {
        "negative": "Requested loan amount is too high",
        "positive": "Loan amount is within acceptable range"
    },
    "loan_to_income_ratio": {
        "negative": "Loan amount too high relative to income",
        "positive": "Loan amount appropriate for income level"
    },
    "loan_to_income_ratio_woe": {
        "negative": "Loan amount too high relative to income",
        "positive": "Loan amount appropriate for income level"
    },
    "interest_rate": {
        "negative": "High interest rate indicates elevated risk",
        "positive": "Favorable interest rate"
    },
    "interest_rate_woe": {
        "negative": "High interest rate indicates elevated risk",
        "positive": "Favorable interest rate"
    },
    
    # Employment Features
    "years_at_current_job": {
        "negative": "Short tenure at current employer",
        "positive": "Stable employment history"
    },
    "years_at_current_job_woe": {
        "negative": "Short tenure at current employer",
        "positive": "Stable employment history"
    },
    "employment_type": {
        "negative": "Employment type associated with higher risk",
        "positive": "Stable employment type"
    },
    "employment_type_woe": {
        "negative": "Employment type associated with higher risk",
        "positive": "Stable employment type"
    },
    
    # Demographic Features
    "age": {
        "negative": "Age-related risk factor",
        "positive": "Age within favorable range"
    },
    "age_woe": {
        "negative": "Age-related risk factor",
        "positive": "Age within favorable range"
    },
    "dependents": {
        "negative": "Number of dependents affects repayment capacity",
        "positive": "Number of dependents within manageable range"
    },
    "dependents_woe": {
        "negative": "Number of dependents affects repayment capacity",
        "positive": "Number of dependents within manageable range"
    }
}


class ReasonCodeGenerator:
    """
    Generate adverse action reason codes for credit decisions.
    
    Regulatory Requirements:
    - ECOA requires top 4 reasons for denial
    - Must be specific and actionable
    - Cannot reference prohibited bases (race, religion, etc.)
    
    Methods supported:
    1. SHAP-based: Uses SHAP values for explanation
    2. Score-based: Uses scorecard points for explanation
    3. WOE-based: Uses WOE deviations for explanation
    
    Example:
        >>> generator = ReasonCodeGenerator()
        >>> decision = generator.generate_decision(
        ...     application_id="APP_001",
        ...     features=X_single,
        ...     probability=0.35,
        ...     score=520
        ... )
    """
    
    def __init__(
        self,
        reason_mapping: Optional[Dict] = None,
        n_reasons: int = 4,
        approval_threshold: float = 0.20,
        review_threshold: float = 0.15
    ):
        """
        Initialize reason code generator.
        
        Args:
            reason_mapping: Custom feature to reason text mapping
            n_reasons: Number of top reasons to return
            approval_threshold: PD threshold for approval
            review_threshold: PD threshold for review
        """
        self.reason_mapping = reason_mapping or DEFAULT_REASON_MAPPING
        self.n_reasons = n_reasons
        self.approval_threshold = approval_threshold
        self.review_threshold = review_threshold
        
        # Explainer reference
        self.shap_explainer = None
        
        logger.info(f"ReasonCodeGenerator initialized | n_reasons={n_reasons}")
    
    def set_shap_explainer(self, explainer: Any) -> None:
        """
        Set SHAP explainer for SHAP-based reason codes.
        
        Args:
            explainer: Fitted SHAPExplainer instance
        """
        self.shap_explainer = explainer
        logger.info("SHAP explainer set for reason codes")
    
    def generate_decision(
        self,
        application_id: str,
        features: pd.DataFrame,
        probability: float,
        score: Optional[float] = None,
        method: str = "shap"
    ) -> ApplicationDecision:
        """
        Generate credit decision with reason codes.
        
        Args:
            application_id: Application identifier
            features: Feature values for this application
            probability: Predicted probability of default
            score: Optional credit score
            method: Method for reason codes ('shap', 'score', 'coefficient')
            
        Returns:
            ApplicationDecision with reason codes
            
        Example:
            >>> decision = generator.generate_decision(
            ...     "APP_001", X.iloc[[0]], 0.35, 520
            ... )
        """
        # Determine decision
        decision = self._make_decision(probability)
        
        # Generate reason codes
        if method == "shap" and self.shap_explainer is not None:
            reason_codes = self._generate_shap_reasons(features)
        elif method == "coefficient":
            reason_codes = self._generate_coefficient_reasons(features)
        else:
            reason_codes = self._generate_simple_reasons(features, probability)
        
        # Create decision object
        app_decision = ApplicationDecision(
            application_id=application_id,
            score=score,
            probability_of_default=probability,
            decision=decision,
            reason_codes=reason_codes[:self.n_reasons]
        )
        
        # Audit log for declined applications
        if decision == "DECLINED":
            audit_log(
                action="DECLINE",
                entity="APPLICATION",
                entity_id=application_id,
                details=f"PD={probability:.4f}, Reasons: {len(reason_codes)}"
            )
        
        return app_decision
    
    def generate_batch_decisions(
        self,
        application_ids: List[str],
        X: pd.DataFrame,
        probabilities: np.ndarray,
        scores: Optional[np.ndarray] = None,
        method: str = "shap"
    ) -> List[ApplicationDecision]:
        """
        Generate decisions for multiple applications.
        
        Args:
            application_ids: List of application IDs
            X: Features DataFrame
            probabilities: Predicted probabilities
            scores: Optional credit scores
            method: Reason code method
            
        Returns:
            List of ApplicationDecision objects
        """
        logger.info(f"Generating decisions for {len(application_ids)} applications...")
        
        decisions = []
        
        for i, app_id in enumerate(application_ids):
            score = float(scores[i]) if scores is not None else None
            
            decision = self.generate_decision(
                application_id=app_id,
                features=X.iloc[[i]],
                probability=float(probabilities[i]),
                score=score,
                method=method
            )
            
            decisions.append(decision)
        
        # Summary
        n_approved = sum(1 for d in decisions if d.decision == "APPROVED")
        n_declined = sum(1 for d in decisions if d.decision == "DECLINED")
        n_review = sum(1 for d in decisions if d.decision == "REVIEW")
        
        logger.info(
            f"Decisions generated | "
            f"Approved: {n_approved}, Declined: {n_declined}, Review: {n_review}"
        )
        
        return decisions
    
    def decisions_to_dataframe(
        self,
        decisions: List[ApplicationDecision]
    ) -> pd.DataFrame:
        """
        Convert decisions to DataFrame for reporting.
        
        Args:
            decisions: List of ApplicationDecision objects
            
        Returns:
            DataFrame with decisions and reason codes
        """
        rows = []
        
        for d in decisions:
            row = {
                "application_id": d.application_id,
                "decision": d.decision,
                "probability_of_default": d.probability_of_default,
                "score": d.score
            }
            
            for i, rc in enumerate(d.reason_codes, 1):
                row[f"reason_{i}"] = rc.reason_text
                row[f"reason_{i}_feature"] = rc.feature
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def _make_decision(self, probability: float) -> str:
        """Determine decision based on probability."""
        if probability > self.approval_threshold:
            return "DECLINED"
        elif probability > self.review_threshold:
            return "REVIEW"
        else:
            return "APPROVED"
    
    def _generate_shap_reasons(
        self,
        features: pd.DataFrame
    ) -> List[ReasonCode]:
        """Generate reason codes using SHAP values."""
        
        explanation = self.shap_explainer.explain_single(features)
        contributions = explanation["contributions"]
        
        reason_codes = []
        
        # Get features that increase risk (positive SHAP)
        risk_increasing = contributions[contributions["shap_value"] > 0].copy()
        risk_increasing = risk_increasing.sort_values(
            "abs_shap_value", ascending=False
        )
        
        for rank, (_, row) in enumerate(risk_increasing.iterrows(), 1):
            feature = row["feature"]
            reason_text = self._get_reason_text(feature, "negative")
            
            reason_codes.append(ReasonCode(
                rank=rank,
                feature=feature,
                reason_text=reason_text,
                impact_score=row["shap_value"],
                direction="negative",
                feature_value=row["feature_value"]
            ))
            
            if rank >= self.n_reasons:
                break
        
        return reason_codes
    
    def _generate_coefficient_reasons(
        self,
        features: pd.DataFrame
    ) -> List[ReasonCode]:
        """Generate reason codes based on feature values vs population."""
        reason_codes = []
        
        # Simple approach: rank features by absolute value
        feature_values = features.iloc[0]
        
        feature_impacts = []
        for feature in feature_values.index:
            value = feature_values[feature]
            # Higher WOE values typically mean lower risk
            # More negative WOE = higher risk contribution
            if '_woe' in feature:
                impact = -value  # Negative WOE = positive risk
            else:
                impact = abs(value)
            feature_impacts.append((feature, value, impact))
        
        # Sort by impact (highest first)
        feature_impacts.sort(key=lambda x: x[2], reverse=True)
        
        for rank, (feature, value, impact) in enumerate(feature_impacts, 1):
            direction = "negative" if impact > 0 else "positive"
            reason_text = self._get_reason_text(feature, direction)
            
            reason_codes.append(ReasonCode(
                rank=rank,
                feature=feature,
                reason_text=reason_text,
                impact_score=impact,
                direction=direction,
                feature_value=value
            ))
            
            if rank >= self.n_reasons:
                break
        
        return reason_codes
    
    def _generate_simple_reasons(
        self,
        features: pd.DataFrame,
        probability: float
    ) -> List[ReasonCode]:
        """Generate simple reason codes based on feature deviations."""
        return self._generate_coefficient_reasons(features)
    
    def _get_reason_text(self, feature: str, direction: str) -> str:
        """Get human-readable reason text for a feature."""
        
        if feature in self.reason_mapping:
            mapping = self.reason_mapping[feature]
            if direction in mapping:
                return mapping[direction]
        
        # Fallback: generate generic reason
        clean_name = feature.replace("_woe", "").replace("_", " ").title()
        
        if direction == "negative":
            return f"{clean_name} does not meet lending criteria"
        else:
            return f"{clean_name} meets lending criteria"
    
    def get_decision_summary(
        self,
        decisions: List[ApplicationDecision]
    ) -> Dict[str, Any]:
        """
        Get summary statistics for batch decisions.
        
        Args:
            decisions: List of decisions
            
        Returns:
            Summary dictionary
        """
        total = len(decisions)
        
        approved = [d for d in decisions if d.decision == "APPROVED"]
        declined = [d for d in decisions if d.decision == "DECLINED"]
        review = [d for d in decisions if d.decision == "REVIEW"]
        
        # Top decline reasons
        decline_reasons = {}
        for d in declined:
            for rc in d.reason_codes:
                reason = rc.reason_text
                decline_reasons[reason] = decline_reasons.get(reason, 0) + 1
        
        top_reasons = sorted(
            decline_reasons.items(), key=lambda x: x[1], reverse=True
        )[:5]
        
        return {
            "total_applications": total,
            "approved": len(approved),
            "declined": len(declined),
            "review": len(review),
            "approval_rate": len(approved) / total if total > 0 else 0,
            "avg_pd_approved": np.mean([d.probability_of_default for d in approved]) if approved else 0,
            "avg_pd_declined": np.mean([d.probability_of_default for d in declined]) if declined else 0,
            "top_decline_reasons": top_reasons
        }