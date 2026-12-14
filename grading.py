"""Authoritative rule-based quality grading engine separate from AI detection.

Implements the documented Academic Prototype Grading Decision Table (prototype-v2.0):
  1. 0 active detections -> Not Assessed / Manual Review Required
  2. Excess Rotten (> rotten_tol), Mold (> mold_tol), or Total Defective (> max_defective)
     -> Rejected / Rejected (applies even when size is unmeasured)
  3. Excess Sprouted (> sprouted_tol), Healthy < min_healthy, or any Undersized (< min_diameter_mm)
     -> Grade B / Needs Manual Review (Single: Undersized or Grade B / Review) -> Reinspection Required
  4. Any unreviewed low-confidence (< 0.45) or suspected-duplicate detection (when not inspector_verified)
     -> Needs Manual Review / Manual Review Required
  5. All condition tolerances satisfied, size NOT fully measured for all active onions
     -> Provisional Pass (Size Unmeasured) / Provisional Pass
  6. All condition tolerances satisfied, all active onions measured, NOT yet inspector_verified
     -> Provisional Pass (Awaiting Verification) / Provisional Pass
  7. All condition tolerances satisfied, all active onions measured, AND inspector_verified == True:
     - Single: diam >= grade_a_min_diameter_mm -> Grade A, else (>= min_diameter_mm) -> Grade B
     - Batch: grade_a_pct >= urs_min_grade_a_pct -> Grade A, else -> Grade B
     - Recommendation: Confirmed Accepted

URS remains disabled by default ('Not Assessed') unless explicitly enabled as a prototype-only rule.
"""

from __future__ import annotations

from typing import Any

GRADING_RULE_VERSION = "prototype-v2.0"
LOW_CONFIDENCE_REVIEW_THRESHOLD = 0.45


def validate_grading_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate configurable grading criteria and raise ValueError on invalid thresholds."""
    required_numeric = (
        "min_diameter_mm",
        "grade_a_min_diameter_mm",
        "min_healthy_pct",
        "max_defective_pct",
        "mold_tolerance_pct",
        "rotten_tolerance_pct",
        "sprouted_tolerance_pct",
        "urs_min_grade_a_pct",
    )
    cleaned: dict[str, Any] = {}
    cleaned["name"] = str(payload.get("name", "Prototype Standard Criteria")).strip() or "Prototype Standard Criteria"

    for key in required_numeric:
        if key not in payload:
            raise ValueError(f"Missing required grading parameter: {key}")
        try:
            value = float(payload[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Grading parameter '{key}' must be a number.") from exc
        cleaned[key] = value

    if cleaned["min_diameter_mm"] <= 0 or cleaned["min_diameter_mm"] > 200:
        raise ValueError("Minimum acceptable diameter must be between 0 and 200 mm.")
    if cleaned["grade_a_min_diameter_mm"] < cleaned["min_diameter_mm"] or cleaned["grade_a_min_diameter_mm"] > 250:
        raise ValueError("Grade A minimum diameter must be >= minimum acceptable diameter and <= 250 mm.")

    for pct_key in (
        "min_healthy_pct",
        "max_defective_pct",
        "mold_tolerance_pct",
        "rotten_tolerance_pct",
        "sprouted_tolerance_pct",
        "urs_min_grade_a_pct",
    ):
        if cleaned[pct_key] < 0 or cleaned[pct_key] > 100:
            raise ValueError(f"Percentage parameter '{pct_key}' must be between 0 and 100.")

    if cleaned["min_healthy_pct"] > 100.0 - cleaned["max_defective_pct"] + 1e-6:
        raise ValueError(
            "Inconsistent thresholds: min_healthy_pct cannot exceed (100 - max_defective_pct)."
        )

    for defect_key in ("mold_tolerance_pct", "rotten_tolerance_pct", "sprouted_tolerance_pct"):
        if cleaned[defect_key] > cleaned["max_defective_pct"] + 1e-6:
            raise ValueError(
                f"Inconsistent thresholds: {defect_key} ({cleaned[defect_key]}%) cannot exceed "
                f"max_defective_pct ({cleaned['max_defective_pct']}%)."
            )

    cleaned["enable_urs"] = bool(payload.get("enable_urs", False))
    return cleaned


def evaluate_individual_grade(
    det: dict[str, Any],
    grading_config: dict[str, Any],
    use_final_classes: bool = True,
) -> str:
    """Determine individual onion grade separate from batch-level grading."""
    if det.get("is_excluded"):
        return "Excluded"
    cls_name = det.get("final_class") if use_final_classes else det.get("ai_class")
    if cls_name not in ("Healthy", "Mold", "Rotten", "Sprouted"):
        cls_name = det.get("ai_class", "Healthy")

    if cls_name in ("Rotten", "Mold"):
        return f"Rejected ({cls_name})"
    if cls_name == "Sprouted":
        return "Sprouted (Review)"

    diam = det.get("estimated_diameter_mm")
    if diam is None:
        return "Healthy (Size Unmeasured)"
    diam_val = float(diam)
    min_diam = float(grading_config["min_diameter_mm"])
    grade_a_diam = float(grading_config["grade_a_min_diameter_mm"])
    if diam_val < min_diam:
        return "Undersized"
    if diam_val >= grade_a_diam:
        return "Grade A"
    return "Grade B"


def evaluate_quality_grading(
    detections: list[dict[str, Any]],
    grading_config: dict[str, Any],
    use_final_classes: bool = True,
    inspector_verified: bool = False,
) -> dict[str, Any]:
    """Compute quality metrics, provisional/confirmed grade, recommendation, and URS status.

    Excludes detections marked is_excluded=True from active counts and percentages while
    reporting excluded_count separately for audit transparency.
    """
    active_detections = [d for d in detections if not d.get("is_excluded")]
    excluded_count = len(detections) - len(active_detections)
    total = len(active_detections)

    counts = {"Healthy": 0, "Mold": 0, "Rotten": 0, "Sprouted": 0}
    diameters: list[float] = []
    undersized_count = 0
    grade_a_size_and_healthy_count = 0
    low_conf_count = 0
    suspected_dup_count = 0

    min_diam_cfg = float(grading_config["min_diameter_mm"])
    grade_a_diam_cfg = float(grading_config["grade_a_min_diameter_mm"])

    for det in active_detections:
        cls_name = det.get("final_class") if use_final_classes else det.get("ai_class")
        if cls_name not in counts:
            cls_name = det.get("ai_class", "Healthy")
        if cls_name in counts:
            counts[cls_name] += 1

        if not det.get("is_manual") and float(det.get("confidence", 1.0)) < LOW_CONFIDENCE_REVIEW_THRESHOLD:
            low_conf_count += 1
        if det.get("is_suspected_duplicate"):
            suspected_dup_count += 1

        diam = det.get("estimated_diameter_mm")
        if diam is not None:
            diam_val = float(diam)
            diameters.append(diam_val)
            if diam_val < min_diam_cfg:
                undersized_count += 1
            if cls_name == "Healthy" and diam_val >= grade_a_diam_cfg:
                grade_a_size_and_healthy_count += 1

    if total == 0:
        reason = (
            f"All {excluded_count} detection(s) were excluded by inspector review."
            if excluded_count > 0
            else "No onions were detected above the confidence threshold."
        )
        return {
            "rule_version": GRADING_RULE_VERSION,
            "total_onions": 0,
            "excluded_count": excluded_count,
            "healthy_count": 0,
            "mold_count": 0,
            "rotten_count": 0,
            "sprouted_count": 0,
            "healthy_pct": 0.0,
            "defective_pct": 0.0,
            "mold_pct": 0.0,
            "rotten_pct": 0.0,
            "sprouted_pct": 0.0,
            "avg_diameter_mm": None,
            "min_diameter_mm": None,
            "max_diameter_mm": None,
            "measured_count": 0,
            "unmeasured_count": 0,
            "measurement_coverage_pct": 0.0,
            "undersized_count": None,
            "undersized_pct": None,
            "grade_a_count": None,
            "grade_a_pct": None,
            "provisional_grade": "Not Assessed",
            "recommendation": "Manual Review Required",
            "urs_status": "Not Assessed",
            "requires_human_review": True,
            "reasons": [reason],
            "prototype_disclaimer": (
                "Thresholds are configurable academic prototype criteria, "
                "not official government procurement standards."
            ),
        }

    healthy = counts["Healthy"]
    mold = counts["Mold"]
    rotten = counts["Rotten"]
    sprouted = counts["Sprouted"]
    defective = mold + rotten + sprouted

    healthy_pct = round((healthy / total) * 100.0, 2)
    defective_pct = round((defective / total) * 100.0, 2)
    mold_pct = round((mold / total) * 100.0, 2)
    rotten_pct = round((rotten / total) * 100.0, 2)
    sprouted_pct = round((sprouted / total) * 100.0, 2)

    measured_count = len(diameters)
    unmeasured_count = total - measured_count
    measurement_coverage_pct = round((measured_count / total) * 100.0, 1)
    has_full_measurements = measured_count == total and total > 0
    has_any_measurements = measured_count > 0

    avg_diameter = round(sum(diameters) / measured_count, 2) if has_any_measurements else None
    min_diameter = round(min(diameters), 2) if has_any_measurements else None
    max_diameter = round(max(diameters), 2) if has_any_measurements else None

    undersized_pct = round((undersized_count / measured_count) * 100.0, 2) if has_any_measurements else None
    grade_a_pct = (
        round((grade_a_size_and_healthy_count / measured_count) * 100.0, 2)
        if has_full_measurements
        else None
    )

    reasons: list[str] = []
    reject_triggers: list[str] = []
    review_triggers: list[str] = []
    uncertainty_triggers: list[str] = []

    if rotten_pct > float(grading_config["rotten_tolerance_pct"]):
        reject_triggers.append(
            f"Rotten percentage ({rotten_pct}%) exceeds tolerance ({grading_config['rotten_tolerance_pct']}%)."
        )
    if mold_pct > float(grading_config["mold_tolerance_pct"]):
        reject_triggers.append(
            f"Mold percentage ({mold_pct}%) exceeds tolerance ({grading_config['mold_tolerance_pct']}%)."
        )
    if sprouted_pct > float(grading_config["sprouted_tolerance_pct"]):
        review_triggers.append(
            f"Sprouted percentage ({sprouted_pct}%) exceeds tolerance ({grading_config['sprouted_tolerance_pct']}%)."
        )
    if defective_pct > float(grading_config["max_defective_pct"]):
        reject_triggers.append(
            f"Total defective percentage ({defective_pct}%) exceeds maximum ({grading_config['max_defective_pct']}%)."
        )
    if healthy_pct < float(grading_config["min_healthy_pct"]):
        review_triggers.append(
            f"Healthy percentage ({healthy_pct}%) is below minimum ({grading_config['min_healthy_pct']}%)."
        )

    if not has_any_measurements:
        reasons.append("Size not measured (reference-marker calibration not provided).")
    elif not has_full_measurements:
        reasons.append(
            f"Partial size coverage: {measured_count} of {total} active onion(s) measured ({measurement_coverage_pct}%)."
        )

    if has_any_measurements and undersized_count > 0:
        review_triggers.append(
            f"{undersized_count} of {measured_count} measured onion(s) ({undersized_pct}%) below minimum diameter ({min_diam_cfg} mm)."
        )

    if not inspector_verified:
        if low_conf_count > 0:
            uncertainty_triggers.append(
                f"{low_conf_count} detection(s) below {int(LOW_CONFIDENCE_REVIEW_THRESHOLD * 100)}% confidence require inspector verification."
            )
        if suspected_dup_count > 0:
            uncertainty_triggers.append(
                f"{suspected_dup_count} suspected overlapping/duplicate detection(s) require inspector review."
            )

    requires_human_review = False

    # Rule Precedence Evaluation
    if total == 1:
        single_cls = next((k for k, v in counts.items() if v == 1), "Healthy")
        if single_cls in ("Rotten", "Mold"):
            provisional_grade = "Rejected"
            recommendation = "Rejected"
            reasons.append(f"Detected defect condition: {single_cls}.")
        elif single_cls == "Sprouted":
            provisional_grade = "Grade B / Review"
            recommendation = "Reinspection Required"
            requires_human_review = True
            reasons.append("Onion shows sprouting; manual review recommended.")
        elif uncertainty_triggers:
            provisional_grade = "Needs Manual Review"
            recommendation = "Manual Review Required"
            requires_human_review = True
            reasons.extend(uncertainty_triggers)
        elif not has_any_measurements:
            provisional_grade = "Provisional Pass (Size Unmeasured)"
            recommendation = "Provisional Pass"
            requires_human_review = not inspector_verified
        elif diameters[0] < min_diam_cfg:
            provisional_grade = "Undersized"
            recommendation = "Reinspection Required"
            requires_human_review = True
            reasons.append(f"Estimated diameter {diameters[0]} mm < minimum {min_diam_cfg} mm.")
        elif not inspector_verified:
            target_grade = "Grade A" if diameters[0] >= grade_a_diam_cfg else "Grade B"
            provisional_grade = f"Provisional {target_grade} (Unverified)"
            recommendation = "Provisional Pass"
            requires_human_review = True
            reasons.append(
                f"Eligible for {target_grade} ({diameters[0]} mm); confirm inspector verification to finalize Confirmed Accepted."
            )
        elif diameters[0] >= grade_a_diam_cfg:
            provisional_grade = "Grade A"
            recommendation = "Confirmed Accepted"
            reasons.append(f"Inspector verified healthy bulb ({diameters[0]} mm >= {grade_a_diam_cfg} mm Grade A threshold).")
        else:
            provisional_grade = "Grade B"
            recommendation = "Confirmed Accepted"
            reasons.append(
                f"Inspector verified healthy bulb ({diameters[0]} mm >= {min_diam_cfg} mm minimum, below {grade_a_diam_cfg} mm Grade A)."
            )
    else:
        if reject_triggers:
            provisional_grade = "Rejected"
            recommendation = "Rejected"
            reasons.extend(reject_triggers)
            reasons.extend(review_triggers)
        elif review_triggers:
            provisional_grade = "Needs Manual Review"
            recommendation = "Reinspection Required"
            requires_human_review = True
            reasons.extend(review_triggers)
        elif uncertainty_triggers:
            provisional_grade = "Needs Manual Review"
            recommendation = "Manual Review Required"
            requires_human_review = True
            reasons.extend(uncertainty_triggers)
        elif not has_full_measurements:
            provisional_grade = "Provisional Pass (Size Unmeasured)"
            recommendation = "Provisional Pass"
            requires_human_review = True
            reasons.append("Condition tolerances satisfied, but full reference-based size measurements are required for confirmed Grade A/B.")
        elif not inspector_verified:
            target_grade = (
                "Grade A"
                if (grade_a_pct is not None and grade_a_pct >= float(grading_config["urs_min_grade_a_pct"]))
                else "Grade B"
            )
            provisional_grade = f"Provisional {target_grade} (Unverified)"
            recommendation = "Provisional Pass"
            requires_human_review = True
            reasons.append(
                f"Condition & size criteria met for {target_grade}; explicit inspector verification is required before Confirmed Accepted."
            )
        else:
            if grade_a_pct is not None and grade_a_pct >= float(grading_config["urs_min_grade_a_pct"]):
                provisional_grade = "Grade A"
            else:
                provisional_grade = "Grade B"
            recommendation = "Confirmed Accepted"
            reasons.append("All configured condition and size criteria satisfied and verified by inspector.")

    # URS remains Not Assessed when disabled (default). Never claims official government compliance.
    urs_enabled = bool(grading_config.get("enable_urs", False))
    if not urs_enabled:
        urs_status = "Not Assessed"
    elif not has_full_measurements:
        urs_status = "Manual Review Required"
        reasons.append("Prototype URS enabled, but reference-based size measurements are incomplete.")
    else:
        urs_min_grade_a = float(grading_config["urs_min_grade_a_pct"])
        if recommendation == "Confirmed Accepted" and (grade_a_pct or 0.0) >= urs_min_grade_a and undersized_count == 0:
            urs_status = "Prototype URS PASS"
        else:
            urs_status = "Prototype URS FAIL"

    return {
        "rule_version": GRADING_RULE_VERSION,
        "total_onions": total,
        "excluded_count": excluded_count,
        "healthy_count": healthy,
        "mold_count": mold,
        "rotten_count": rotten,
        "sprouted_count": sprouted,
        "healthy_pct": healthy_pct,
        "defective_pct": defective_pct,
        "mold_pct": mold_pct,
        "rotten_pct": rotten_pct,
        "sprouted_pct": sprouted_pct,
        "avg_diameter_mm": avg_diameter,
        "min_diameter_mm": min_diameter,
        "max_diameter_mm": max_diameter,
        "measured_count": measured_count,
        "unmeasured_count": unmeasured_count,
        "measurement_coverage_pct": measurement_coverage_pct,
        "undersized_count": undersized_count if has_any_measurements else None,
        "undersized_pct": undersized_pct,
        "grade_a_count": grade_a_size_and_healthy_count if has_full_measurements else None,
        "grade_a_pct": grade_a_pct,
        "provisional_grade": provisional_grade,
        "recommendation": recommendation,
        "urs_status": urs_status,
        "requires_human_review": requires_human_review,
        "reasons": reasons,
        "prototype_disclaimer": (
            "Thresholds are configurable academic prototype criteria, "
            "not official government procurement standards."
        ),
    }
