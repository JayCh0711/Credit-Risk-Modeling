"""
Model Validation Module for Credit Risk
========================================

Implements comprehensive model validation following
SR 11-7 and Basel guidelines.

Validation Components:
1. Conceptual Soundness
2. Developmental Evidence
3. Outcome Analysis
4. Ongoing Monitoring
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.constants import PerformanceThresholds, ModelTier
from src.utils.exceptions import ModelValidationError
from src.evaluation import (
    ModelEvaluator,
    ModelEvaluationReport,
    DiscriminationAnalyzer,
    CalibrationAnalyzer,
    StabilityAnalyzer
)

logger = get_logger(__name__)


class ValidationStatus(str, Enum):
    """Validation status categories."""
    PASSED = "PASSED"
    PASSED_WITH_CONDITIONS = "PASSED_WITH_CONDITIONS"
    FAILED = "FAILED"
    PENDING_REVIEW = "PENDING_REVIEW"


class FindingSeverity(str, Enum):
    """Severity levels for validation findings."""
    CRITICAL = "CRITICAL"      # Must be resolved before approval
    HIGH = "HIGH"              # Should be resolved, may approve with conditions
    MEDIUM = "MEDIUM"          # Should be addressed in next review
    LOW = "LOW"                # Minor issue, informational
    INFORMATIONAL = "INFO"     # No action required


@dataclass
class ValidationFinding:
    """Individual validation finding."""
    finding_id: str
    category: str
    title: str
    description: str
    severity: FindingSeverity
    recommendation: str
    evidence: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "category": self.category,
            "title": self.title,
            "description": self.description,
            "severity": self.severity.value,
            "recommendation": self.recommendation,
            "evidence": self.evidence
        }


@dataclass
class ValidationReport:
    """Comprehensive validation report."""
    model_name: str
    model_version: str
    validation_date: datetime
    validator: str
    model_tier: ModelTier
    
    # Results
    overall_status: ValidationStatus
    findings: List[ValidationFinding]
    
    # Component results
    discrimination_results: Dict[str, Any]
    calibration_results: Dict[str, Any]
    stability_results: Dict[str, Any]
    
    # Datasets used
    development_sample_stats: Dict[str, Any]
    validation_sample_stats: Dict[str, Any]
    
    # Recommendations
    approval_recommendation: str
    conditions: List[str]
    next_review_date: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "validation_date": self.validation_date.isoformat(),
            "validator": self.validator,
            "model_tier": self.model_tier.value,
            "overall_status": self.overall_status.value,
            "findings": [f.to_dict() for f in self.findings],
            "n_critical_findings": sum(1 for f in self.findings if f.severity == FindingSeverity.CRITICAL),
            "n_high_findings": sum(1 for f in self.findings if f.severity == FindingSeverity.HIGH),
            "approval_recommendation": self.approval_recommendation,
            "conditions": self.conditions
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        critical = sum(1 for f in self.findings if f.severity == FindingSeverity.CRITICAL)
        high = sum(1 for f in self.findings if f.severity == FindingSeverity.HIGH)
        medium = sum(1 for f in self.findings if f.severity == FindingSeverity.MEDIUM)
        low = sum(1 for f in self.findings if f.severity == FindingSeverity.LOW)
        
        summary = f"""
{'='*70}
MODEL VALIDATION REPORT
{'='*70}
Model: {self.model_name} (v{self.model_version})
Validation Date: {self.validation_date.strftime('%Y-%m-%d')}
Validator: {self.validator}
Model Tier: {self.model_tier.name}
{'='*70}

OVERALL STATUS: {self.overall_status.value}

FINDINGS SUMMARY:
  Critical: {critical}
  High:     {high}
  Medium:   {medium}
  Low:      {low}

DISCRIMINATION METRICS:
  AUC (Dev):  {self.discrimination_results.get('dev_auc', 'N/A')}
  AUC (Val):  {self.discrimination_results.get('val_auc', 'N/A')}
  Gini (Val): {self.discrimination_results.get('val_gini', 'N/A')}
  KS (Val):   {self.discrimination_results.get('val_ks', 'N/A')}

CALIBRATION METRICS:
  Brier Score: {self.calibration_results.get('brier_score', 'N/A')}
  H-L p-value: {self.calibration_results.get('hl_pvalue', 'N/A')}

STABILITY METRICS:
  PSI: {self.stability_results.get('psi', 'N/A')}

RECOMMENDATION: {self.approval_recommendation}
"""
        
        if self.conditions:
            summary += "\nCONDITIONS:\n"
            for i, cond in enumerate(self.conditions, 1):
                summary += f"  {i}. {cond}\n"
        
        if self.findings:
            summary += "\nKEY FINDINGS:\n"
            for f in self.findings[:5]:  # Show top 5
                summary += f"  [{f.severity.value}] {f.title}\n"
        
        summary += "=" * 70
        
        return summary


class ModelValidator:
    """
    Comprehensive model validator for credit risk models.
    
    Implements validation framework per SR 11-7:
    - Conceptual soundness review
    - Developmental evidence review
    - Outcome analysis
    - Ongoing monitoring assessment
    
    Example:
        >>> validator = ModelValidator(validator_name="MRM Team")
        >>> report = validator.validate(
        ...     model=lr_model,
        ...     X_dev=X_train, y_dev=y_train,
        ...     X_val=X_test, y_val=y_test
        ... )
        >>> print(report.summary())
    """
    
    def __init__(
        self,
        validator_name: str = "Model Risk Management",
        thresholds: Optional[Dict[str, float]] = None
    ):
        """
        Initialize validator.
        
        Args:
            validator_name: Name of validator/team
            thresholds: Custom thresholds (optional)
        """
        self.validator_name = validator_name
        
        # Default thresholds
        self.thresholds = {
            "min_auc": PerformanceThresholds.MIN_AUC,
            "min_gini": PerformanceThresholds.MIN_GINI,
            "min_ks": PerformanceThresholds.MIN_KS,
            "max_brier": PerformanceThresholds.MAX_BRIER_SCORE,
            "max_psi": PerformanceThresholds.MAX_PSI,
            "max_auc_degradation": 0.05,  # Max 5% drop from dev to val
            "min_hl_pvalue": 0.05,
        }
        
        if thresholds:
            self.thresholds.update(thresholds)
        
        # Initialize analyzers
        self.evaluator = ModelEvaluator()
        self.finding_counter = 0
        
        logger.info(f"ModelValidator initialized | Validator: {validator_name}")
    
    def validate(
        self,
        model: Any,
        X_dev: pd.DataFrame,
        y_dev: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        X_oot: Optional[pd.DataFrame] = None,
        y_oot: Optional[pd.Series] = None,
        model_tier: ModelTier = ModelTier.SIGNIFICANT
    ) -> ValidationReport:
        """
        Perform comprehensive model validation.
        
        Args:
            model: Trained model with predict_proba method
            X_dev: Development features
            y_dev: Development target
            X_val: Validation features
            y_val: Validation target
            X_oot: Out-of-time features (optional)
            y_oot: Out-of-time target (optional)
            model_tier: Model risk tier
            
        Returns:
            ValidationReport with all findings
        """
        logger.info(f"Starting validation for model: {model.model_name}")
        
        self.finding_counter = 0
        findings = []
        
        # Get predictions
        y_dev_proba = model.predict_proba(X_dev)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]
        
        y_oot_proba = None
        if X_oot is not None and y_oot is not None:
            y_oot_proba = model.predict_proba(X_oot)[:, 1]
        
        # 1. Discrimination Validation
        disc_results, disc_findings = self._validate_discrimination(
            y_dev, y_dev_proba, y_val, y_val_proba
        )
        findings.extend(disc_findings)
        
        # 2. Calibration Validation
        cal_results, cal_findings = self._validate_calibration(y_val, y_val_proba)
        findings.extend(cal_findings)
        
        # 3. Stability Validation
        stab_results, stab_findings = self._validate_stability(
            y_dev_proba, y_val_proba, y_oot_proba
        )
        findings.extend(stab_findings)
        
        # 4. Data Quality Validation
        data_findings = self._validate_data_quality(X_dev, X_val, y_dev, y_val)
        findings.extend(data_findings)
        
        # 5. Model-Specific Validation
        model_findings = self._validate_model_specifics(model)
        findings.extend(model_findings)
        
        # Determine overall status
        overall_status, recommendation, conditions = self._determine_status(findings)
        
        # Sample statistics
        dev_stats = {
            "n_samples": len(y_dev),
            "n_defaults": int(y_dev.sum()),
            "default_rate": float(y_dev.mean())
        }
        
        val_stats = {
            "n_samples": len(y_val),
            "n_defaults": int(y_val.sum()),
            "default_rate": float(y_val.mean())
        }
        
        # Create report
        report = ValidationReport(
            model_name=model.model_name,
            model_version=model.version,
            validation_date=datetime.now(),
            validator=self.validator_name,
            model_tier=model_tier,
            overall_status=overall_status,
            findings=findings,
            discrimination_results=disc_results,
            calibration_results=cal_results,
            stability_results=stab_results,
            development_sample_stats=dev_stats,
            validation_sample_stats=val_stats,
            approval_recommendation=recommendation,
            conditions=conditions
        )
        
        # Audit log
        audit_log(
            action="VALIDATE",
            entity="MODEL",
            entity_id=f"{model.model_name}_v{model.version}",
            details=f"Status: {overall_status.value}, Findings: {len(findings)}"
        )
        
        logger.info(f"Validation complete: {overall_status.value}")
        
        return report
    
    def _validate_discrimination(
        self,
        y_dev: pd.Series,
        y_dev_proba: np.ndarray,
        y_val: pd.Series,
        y_val_proba: np.ndarray
    ) -> Tuple[Dict[str, Any], List[ValidationFinding]]:
        """Validate discrimination metrics."""
        findings = []
        
        from sklearn.metrics import roc_auc_score
        from src.evaluation.metrics import calculate_gini, calculate_ks_statistic
        
        # Calculate metrics
        dev_auc = roc_auc_score(y_dev, y_dev_proba)
        val_auc = roc_auc_score(y_val, y_val_proba)
        val_gini = calculate_gini(y_val, y_val_proba)
        val_ks, _ = calculate_ks_statistic(y_val, y_val_proba)
        
        results = {
            "dev_auc": round(dev_auc, 4),
            "val_auc": round(val_auc, 4),
            "val_gini": round(val_gini, 4),
            "val_ks": round(val_ks, 4),
            "auc_degradation": round(dev_auc - val_auc, 4)
        }
        
        # Check AUC threshold
        if val_auc < self.thresholds["min_auc"]:
            findings.append(self._create_finding(
                category="Discrimination",
                title="AUC Below Threshold",
                description=f"Validation AUC ({val_auc:.4f}) is below minimum threshold ({self.thresholds['min_auc']})",
                severity=FindingSeverity.CRITICAL,
                recommendation="Review model features and consider model redevelopment",
                evidence={"val_auc": val_auc, "threshold": self.thresholds["min_auc"]}
            ))
        
        # Check Gini threshold
        if val_gini < self.thresholds["min_gini"]:
            findings.append(self._create_finding(
                category="Discrimination",
                title="Gini Below Threshold",
                description=f"Validation Gini ({val_gini:.4f}) is below minimum threshold ({self.thresholds['min_gini']})",
                severity=FindingSeverity.HIGH,
                recommendation="Investigate feature predictive power",
                evidence={"val_gini": val_gini, "threshold": self.thresholds["min_gini"]}
            ))
        
        # Check KS threshold
        if val_ks < self.thresholds["min_ks"]:
            findings.append(self._create_finding(
                category="Discrimination",
                title="KS Statistic Below Threshold",
                description=f"KS Statistic ({val_ks:.4f}) is below minimum threshold ({self.thresholds['min_ks']})",
                severity=FindingSeverity.HIGH,
                recommendation="Review model rank ordering ability",
                evidence={"val_ks": val_ks, "threshold": self.thresholds["min_ks"]}
            ))
        
        # Check AUC degradation
        auc_drop = dev_auc - val_auc
        if auc_drop > self.thresholds["max_auc_degradation"]:
            findings.append(self._create_finding(
                category="Discrimination",
                title="Significant AUC Degradation",
                description=f"AUC dropped {auc_drop:.4f} from development to validation (threshold: {self.thresholds['max_auc_degradation']})",
                severity=FindingSeverity.HIGH,
                recommendation="Investigate potential overfitting",
                evidence={"dev_auc": dev_auc, "val_auc": val_auc, "degradation": auc_drop}
            ))
        
        return results, findings
    
    def _validate_calibration(
        self,
        y_val: pd.Series,
        y_val_proba: np.ndarray
    ) -> Tuple[Dict[str, Any], List[ValidationFinding]]:
        """Validate calibration metrics."""
        findings = []
        
        cal_analyzer = CalibrationAnalyzer()
        cal_report = cal_analyzer.analyze(y_val, y_val_proba)
        
        results = {
            "brier_score": round(cal_report.brier_score, 4),
            "log_loss": round(cal_report.log_loss, 4),
            "hl_statistic": round(cal_report.hosmer_lemeshow_statistic, 4),
            "hl_pvalue": round(cal_report.hosmer_lemeshow_pvalue, 4),
            "mean_predicted": round(cal_report.mean_predicted, 4),
            "mean_actual": round(cal_report.mean_actual, 4)
        }
        
        # Check Brier score
        if cal_report.brier_score > self.thresholds["max_brier"]:
            findings.append(self._create_finding(
                category="Calibration",
                title="Brier Score Exceeds Threshold",
                description=f"Brier Score ({cal_report.brier_score:.4f}) exceeds maximum ({self.thresholds['max_brier']})",
                severity=FindingSeverity.MEDIUM,
                recommendation="Review probability calibration",
                evidence={"brier_score": cal_report.brier_score}
            ))
        
        # Check Hosmer-Lemeshow
        if cal_report.hosmer_lemeshow_pvalue < self.thresholds["min_hl_pvalue"]:
            findings.append(self._create_finding(
                category="Calibration",
                title="Hosmer-Lemeshow Test Failed",
                description=f"H-L p-value ({cal_report.hosmer_lemeshow_pvalue:.4f}) indicates poor calibration",
                severity=FindingSeverity.MEDIUM,
                recommendation="Consider probability recalibration using Platt scaling or isotonic regression",
                evidence={"hl_pvalue": cal_report.hosmer_lemeshow_pvalue}
            ))
        
        # Check mean calibration
        mean_diff = abs(cal_report.mean_predicted - cal_report.mean_actual)
        if mean_diff > 0.02:  # 2% difference
            findings.append(self._create_finding(
                category="Calibration",
                title="Mean Prediction Bias",
                description=f"Mean predicted ({cal_report.mean_predicted:.4f}) differs from actual ({cal_report.mean_actual:.4f})",
                severity=FindingSeverity.LOW,
                recommendation="Monitor for systematic bias",
                evidence={"mean_predicted": cal_report.mean_predicted, "mean_actual": cal_report.mean_actual}
            ))
        
        return results, findings
    
    def _validate_stability(
        self,
        y_dev_proba: np.ndarray,
        y_val_proba: np.ndarray,
        y_oot_proba: Optional[np.ndarray] = None
    ) -> Tuple[Dict[str, Any], List[ValidationFinding]]:
        """Validate stability metrics."""
        findings = []
        
        stab_analyzer = StabilityAnalyzer()
        
        # Dev vs Val PSI
        psi_report = stab_analyzer.calculate_psi(y_dev_proba, y_val_proba)
        
        results = {
            "psi_dev_val": round(psi_report.psi, 4),
            "psi_interpretation": psi_report.psi_interpretation
        }
        
        # Check PSI threshold
        if psi_report.psi > self.thresholds["max_psi"]:
            severity = FindingSeverity.HIGH if psi_report.psi > 0.25 else FindingSeverity.MEDIUM
            findings.append(self._create_finding(
                category="Stability",
                title="Population Stability Index Exceeded",
                description=f"PSI ({psi_report.psi:.4f}) exceeds threshold ({self.thresholds['max_psi']})",
                severity=severity,
                recommendation="Investigate population shift between development and validation",
                evidence={"psi": psi_report.psi, "interpretation": psi_report.psi_interpretation}
            ))
        
        # OOT validation if available
        if y_oot_proba is not None:
            oot_psi_report = stab_analyzer.calculate_psi(y_dev_proba, y_oot_proba)
            results["psi_dev_oot"] = round(oot_psi_report.psi, 4)
            
            if oot_psi_report.psi > self.thresholds["max_psi"]:
                findings.append(self._create_finding(
                    category="Stability",
                    title="Out-of-Time PSI Exceeded",
                    description=f"OOT PSI ({oot_psi_report.psi:.4f}) indicates temporal instability",
                    severity=FindingSeverity.HIGH,
                    recommendation="Model may not be stable over time, consider time-based features",
                    evidence={"oot_psi": oot_psi_report.psi}
                ))
        
        return results, findings
    
    def _validate_data_quality(
        self,
        X_dev: pd.DataFrame,
        X_val: pd.DataFrame,
        y_dev: pd.Series,
        y_val: pd.Series
    ) -> List[ValidationFinding]:
        """Validate data quality aspects."""
        findings = []
        
        # Sample size check
        if len(y_dev) < 5000:
            findings.append(self._create_finding(
                category="Data Quality",
                title="Small Development Sample",
                description=f"Development sample ({len(y_dev)}) may be insufficient",
                severity=FindingSeverity.MEDIUM,
                recommendation="Consider acquiring more data for robust estimation",
                evidence={"dev_samples": len(y_dev)}
            ))
        
        # Default rate check
        dev_dr = y_dev.mean()
        val_dr = y_val.mean()
        dr_diff = abs(dev_dr - val_dr) / dev_dr if dev_dr > 0 else 0
        
        if dr_diff > 0.20:  # 20% relative difference
            findings.append(self._create_finding(
                category="Data Quality",
                title="Default Rate Difference",
                description=f"Default rates differ significantly (Dev: {dev_dr:.2%}, Val: {val_dr:.2%})",
                severity=FindingSeverity.MEDIUM,
                recommendation="Investigate population differences",
                evidence={"dev_default_rate": dev_dr, "val_default_rate": val_dr}
            ))
        
        # Minimum defaults check
        if y_dev.sum() < 500:
            findings.append(self._create_finding(
                category="Data Quality",
                title="Low Number of Defaults",
                description=f"Only {int(y_dev.sum())} defaults in development sample",
                severity=FindingSeverity.MEDIUM,
                recommendation="Results may have high variance",
                evidence={"n_defaults": int(y_dev.sum())}
            ))
        
        return findings
    
    def _validate_model_specifics(self, model: Any) -> List[ValidationFinding]:
        """Validate model-specific aspects."""
        findings = []
        
        # Check number of features
        n_features = len(model.feature_names_)
        
        if n_features > 20:
            findings.append(self._create_finding(
                category="Model Design",
                title="High Number of Features",
                description=f"Model uses {n_features} features, which may impact interpretability",
                severity=FindingSeverity.LOW,
                recommendation="Consider feature reduction for regulatory requirements",
                evidence={"n_features": n_features}
            ))
        
        if n_features < 3:
            findings.append(self._create_finding(
                category="Model Design",
                title="Low Number of Features",
                description=f"Model uses only {n_features} features",
                severity=FindingSeverity.LOW,
                recommendation="Verify sufficient predictive information captured",
                evidence={"n_features": n_features}
            ))
        
        return findings
    
    def _create_finding(
        self,
        category: str,
        title: str,
        description: str,
        severity: FindingSeverity,
        recommendation: str,
        evidence: Optional[Dict] = None
    ) -> ValidationFinding:
        """Create a validation finding."""
        self.finding_counter += 1
        return ValidationFinding(
            finding_id=f"F-{self.finding_counter:03d}",
            category=category,
            title=title,
            description=description,
            severity=severity,
            recommendation=recommendation,
            evidence=evidence
        )
    
    def _determine_status(
        self,
        findings: List[ValidationFinding]
    ) -> Tuple[ValidationStatus, str, List[str]]:
        """Determine overall validation status."""
        
        critical_count = sum(1 for f in findings if f.severity == FindingSeverity.CRITICAL)
        high_count = sum(1 for f in findings if f.severity == FindingSeverity.HIGH)
        
        conditions = []
        
        if critical_count > 0:
            status = ValidationStatus.FAILED
            recommendation = "Model REJECTED - Critical findings must be addressed"
        elif high_count > 2:
            status = ValidationStatus.FAILED
            recommendation = "Model REJECTED - Too many high severity findings"
        elif high_count > 0:
            status = ValidationStatus.PASSED_WITH_CONDITIONS
            recommendation = "Model APPROVED WITH CONDITIONS"
            conditions = [
                f.recommendation for f in findings 
                if f.severity == FindingSeverity.HIGH
            ]
        else:
            status = ValidationStatus.PASSED
            recommendation = "Model APPROVED for production use"
        
        return status, recommendation, conditions