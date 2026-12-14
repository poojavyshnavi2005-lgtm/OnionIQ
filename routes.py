"""REST API route blueprints for OnionIQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Blueprint, g, jsonify, request, send_from_directory

from .analytics import get_analytics_details, get_dashboard_summary
from .auth import authenticate_user, create_access_token, get_user_by_id, login_required
from .config import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_GRADING_CONFIG, REPORTS_DIR, UPLOADS_DIR
from .database import db_transaction, get_connection, utc_now_iso
from .grading import validate_grading_config
from .image_processing import ImageValidationError
from .inference import InferenceError, ModelLoadError, get_yolo_service
from .inspections import (
    compare_inspections,
    get_active_grading_config,
    get_inspection_detail,
    list_inspections,
    recalibrate_inspection_image,
    run_inspection_analysis,
    save_and_update_inspection,
)
from .reports import generate_inspection_report, get_report_by_code, list_reports

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _json_body() -> dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Authentication & Profile
# ---------------------------------------------------------------------------


@api_bp.route("/auth/login", methods=["POST"])
def login():
    data = _json_body()
    identifier = str(data.get("identifier") or data.get("email") or data.get("username") or "").strip()
    password = str(data.get("password") or "")

    if not identifier or not password:
        return jsonify({"error": "User ID/email and password are required.", "code": "MISSING_CREDENTIALS"}), 400

    user = authenticate_user(identifier, password)
    if user is None:
        return jsonify({"error": "Invalid user ID/email or password.", "code": "INVALID_CREDENTIALS"}), 401

    token = create_access_token(user["id"], user["username"])
    return jsonify({"token": token, "user": user}), 200


@api_bp.route("/auth/me", methods=["GET"])
@login_required
def auth_me():
    return jsonify({"user": g.current_user}), 200


@api_bp.route("/auth/profile", methods=["PUT"])
@login_required
def update_profile():
    data = _json_body()
    full_name = str(data.get("full_name", g.current_user["full_name"])).strip()
    location = str(data.get("location", g.current_user["location"])).strip()
    camera_pref = str(data.get("camera_preference", g.current_user["camera_preference"])).strip()
    include_crops = bool(data.get("report_include_crops", g.current_user["report_include_crops"]))

    if not full_name:
        return jsonify({"error": "Full name cannot be empty.", "code": "INVALID_PROFILE"}), 400
    if camera_pref not in ("auto", "camera", "upload"):
        camera_pref = "auto"

    with db_transaction() as tx:
        tx.execute(
            """
            UPDATE users
            SET full_name = ?, location = ?, camera_preference = ?, report_include_crops = ?
            WHERE id = ?
            """,
            (full_name, location, camera_pref, 1 if include_crops else 0, g.current_user["id"]),
        )

    updated = get_user_by_id(g.current_user["id"])
    return jsonify({"user": updated}), 200


# ---------------------------------------------------------------------------
# Inspections (Single, Batch, Save/Correct, Recalibrate, History, Compare)
# ---------------------------------------------------------------------------


@api_bp.route("/inspections/analyze", methods=["POST"])
@login_required
def analyze_inspection():
    uploaded = request.files.getlist("images") or request.files.getlist("image")
    if not uploaded:
        return jsonify({"error": "No image files were provided.", "code": "NO_IMAGE"}), 400

    files: list[tuple[str, bytes]] = []
    for f in uploaded:
        if not f or not f.filename:
            continue
        files.append((f.filename, f.read()))

    if not files:
        return jsonify({"error": "Selected image file(s) had empty filenames.", "code": "NO_IMAGE"}), 400

    inspection_type = str(request.form.get("inspection_type", "single")).strip().lower()
    batch_id = (request.form.get("batch_id") or "").strip() or None
    variety = (request.form.get("variety") or "Red Onion").strip() or "Red Onion"
    location = (request.form.get("location") or g.current_user["location"]).strip() or g.current_user["location"]
    inspected_at = (request.form.get("inspected_at") or "").strip() or None
    notes = (request.form.get("notes") or "").strip() or None
    auto_save = str(request.form.get("auto_save", "false")).strip().lower() in ("1", "true", "yes")

    try:
        confidence_threshold = float(request.form.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid confidence_threshold value.", "code": "INVALID_PARAM"}), 400

    ref_raw = (request.form.get("reference_marker_mm") or "").strip()
    reference_marker_mm: float | None = None
    if ref_raw:
        try:
            reference_marker_mm = float(ref_raw)
            if reference_marker_mm <= 0:
                raise ValueError()
        except ValueError:
            return jsonify({"error": "reference_marker_mm must be a positive number.", "code": "INVALID_PARAM"}), 400

    orig_id_raw = (request.form.get("original_inspection_id") or "").strip()
    original_inspection_id: int | None = None
    if orig_id_raw:
        try:
            original_inspection_id = int(orig_id_raw)
        except ValueError:
            return jsonify({"error": "Invalid original_inspection_id.", "code": "INVALID_PARAM"}), 400

    cal_raw = (request.form.get("calibration_json") or "").strip()
    calibration_map: dict[str, Any] = {}
    if cal_raw:
        try:
            parsed_cal = json.loads(cal_raw)
            if isinstance(parsed_cal, dict):
                if "p1" in parsed_cal and "p2" in parsed_cal:
                    calibration_map = {"0": parsed_cal}
                else:
                    calibration_map = parsed_cal
        except json.JSONDecodeError:
            return jsonify({"error": "Malformed calibration_json payload.", "code": "INVALID_CALIBRATION"}), 400

    try:
        result = run_inspection_analysis(
            files=files,
            inspector=g.current_user,
            inspection_type=inspection_type,
            batch_id=batch_id,
            variety=variety,
            location=location,
            inspected_at=inspected_at,
            confidence_threshold=confidence_threshold,
            reference_marker_mm=reference_marker_mm,
            calibration_map=calibration_map,
            notes=notes,
            original_inspection_id=original_inspection_id,
            auto_save=auto_save,
        )
        return jsonify(result), 201
    except ImageValidationError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "VALIDATION_ERROR"}), 400
    except ModelLoadError as exc:
        return jsonify({"error": str(exc), "code": "MODEL_UNAVAILABLE"}), 503
    except InferenceError as exc:
        return jsonify({"error": str(exc), "code": "INFERENCE_FAILED"}), 500


@api_bp.route("/inspections", methods=["GET"])
@login_required
def get_inspections():
    search = request.args.get("search", "")
    grade = request.args.get("grade", "")
    recommendation = request.args.get("recommendation", "")
    inspection_type = request.args.get("inspection_type", "")
    try:
        limit = min(100, max(1, int(request.args.get("limit", 50))))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return jsonify({"error": "Invalid pagination parameters.", "code": "INVALID_PARAM"}), 400

    data = list_inspections(
        search=search,
        grade=grade,
        recommendation=recommendation,
        inspection_type=inspection_type,
        limit=limit,
        offset=offset,
    )
    return jsonify(data), 200


@api_bp.route("/inspections/<int:inspection_id>", methods=["GET"])
@login_required
def get_inspection(inspection_id: int):
    detail = get_inspection_detail(inspection_id)
    if detail is None:
        return jsonify({"error": "Inspection not found.", "code": "NOT_FOUND"}), 404
    return jsonify(detail), 200


@api_bp.route("/inspections/<int:inspection_id>/save", methods=["POST"])
@login_required
def save_inspection(inspection_id: int):
    payload = _json_body()
    try:
        updated = save_and_update_inspection(inspection_id, payload, inspector_id=g.current_user["id"])
        return jsonify(updated), 200
    except ValueError as exc:
        code = "NOT_FOUND" if "not found" in str(exc).lower() else "VALIDATION_ERROR"
        status = 404 if code == "NOT_FOUND" else 400
        return jsonify({"error": str(exc), "code": code}), status


@api_bp.route("/inspections/<int:inspection_id>/recalibrate", methods=["POST"])
@login_required
def recalibrate_inspection(inspection_id: int):
    payload = _json_body()
    reset = bool(payload.get("reset", False))
    try:
        image_id = int(payload["image_id"])
        marker_length_mm = None if reset else float(payload["marker_length_mm"])
        p1 = None if reset else payload["p1"]
        p2 = None if reset else payload["p2"]
        coords_norm = bool(payload.get("coordinates_normalized", True))
    except (KeyError, TypeError, ValueError):
        return jsonify(
            {
                "error": "Provide image_id, marker_length_mm, p1 {x, y}, and p2 {x, y} (or reset: true).",
                "code": "INVALID_CALIBRATION",
            }
        ), 400

    try:
        updated = recalibrate_inspection_image(
            inspection_id=inspection_id,
            image_id=image_id,
            marker_length_mm=marker_length_mm,
            p1=p1,
            p2=p2,
            coordinates_normalized=coords_norm,
            reset=reset,
        )
        return jsonify(updated), 200
    except ValueError as exc:
        status = 404 if "not found" in str(exc).lower() else 400
        return jsonify({"error": str(exc), "code": "CALIBRATION_ERROR"}), status


@api_bp.route("/inspections/<int:parent_id>/compare/<int:child_id>", methods=["GET"])
@login_required
def compare_two_inspections(parent_id: int, child_id: int):
    comp = compare_inspections(parent_id, child_id)
    if comp is None:
        return jsonify({"error": "One or both inspections not found.", "code": "NOT_FOUND"}), 404
    return jsonify({"comparison": comp}), 200


# ---------------------------------------------------------------------------
# Dashboard & Analytics
# ---------------------------------------------------------------------------


@api_bp.route("/dashboard", methods=["GET"])
@login_required
def dashboard():
    return jsonify(get_dashboard_summary()), 200


@api_bp.route("/analytics", methods=["GET"])
@login_required
def analytics():
    try:
        days = min(365, max(1, int(request.args.get("days", 30))))
    except ValueError:
        days = 30
    return jsonify(get_analytics_details(days=days)), 200


# ---------------------------------------------------------------------------
# Grading & Model Configuration
# ---------------------------------------------------------------------------


@api_bp.route("/config/grading", methods=["GET"])
@login_required
def get_grading_config():
    return jsonify(
        {
            "config": get_active_grading_config(),
            "prototype_disclaimer": (
                "These thresholds are configurable prototype criteria for academic demonstration, "
                "not official government grading standards."
            ),
        }
    ), 200


@api_bp.route("/config/grading", methods=["PUT"])
@login_required
def update_grading_config():
    payload = _json_body()
    try:
        cleaned = validate_grading_config(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_GRADING_CONFIG"}), 400

    now = utc_now_iso()
    with db_transaction() as tx:
        tx.execute("UPDATE grading_configs SET is_active = 0 WHERE is_active = 1")
        tx.execute(
            """
            INSERT INTO grading_configs (
                name, min_diameter_mm, grade_a_min_diameter_mm,
                min_healthy_pct, max_defective_pct,
                mold_tolerance_pct, rotten_tolerance_pct, sprouted_tolerance_pct,
                enable_urs, urs_min_grade_a_pct, updated_by, updated_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                cleaned["name"],
                cleaned["min_diameter_mm"],
                cleaned["grade_a_min_diameter_mm"],
                cleaned["min_healthy_pct"],
                cleaned["max_defective_pct"],
                cleaned["mold_tolerance_pct"],
                cleaned["rotten_tolerance_pct"],
                cleaned["sprouted_tolerance_pct"],
                1 if cleaned["enable_urs"] else 0,
                cleaned["urs_min_grade_a_pct"],
                g.current_user["id"],
                now,
            ),
        )

    return jsonify({"config": get_active_grading_config()}), 200


@api_bp.route("/config/grading/reset", methods=["POST"])
@login_required
def reset_grading_config():
    cfg = DEFAULT_GRADING_CONFIG
    now = utc_now_iso()
    with db_transaction() as tx:
        tx.execute("UPDATE grading_configs SET is_active = 0 WHERE is_active = 1")
        tx.execute(
            """
            INSERT INTO grading_configs (
                name, min_diameter_mm, grade_a_min_diameter_mm,
                min_healthy_pct, max_defective_pct,
                mold_tolerance_pct, rotten_tolerance_pct, sprouted_tolerance_pct,
                enable_urs, urs_min_grade_a_pct, updated_by, updated_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                cfg["name"],
                cfg["min_diameter_mm"],
                cfg["grade_a_min_diameter_mm"],
                cfg["min_healthy_pct"],
                cfg["max_defective_pct"],
                cfg["mold_tolerance_pct"],
                cfg["rotten_tolerance_pct"],
                cfg["sprouted_tolerance_pct"],
                1 if cfg["enable_urs"] else 0,
                cfg["urs_min_grade_a_pct"],
                g.current_user["id"],
                now,
            ),
        )
    return jsonify({"config": get_active_grading_config()}), 200


@api_bp.route("/config/model", methods=["GET"])
@login_required
def get_model_config():
    return jsonify({"model": get_yolo_service().get_model_info()}), 200


# ---------------------------------------------------------------------------
# PDF Reports & QR Verification
# ---------------------------------------------------------------------------


@api_bp.route("/reports", methods=["GET"])
@login_required
def get_reports_list():
    search = request.args.get("search", "")
    try:
        limit = min(100, max(1, int(request.args.get("limit", 50))))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return jsonify({"error": "Invalid pagination parameters.", "code": "INVALID_PARAM"}), 400
    return jsonify(list_reports(search=search, limit=limit, offset=offset)), 200


@api_bp.route("/reports/generate/<int:inspection_id>", methods=["POST"])
@login_required
def create_report(inspection_id: int):
    # Ensure inspection is marked saved when a report is generated
    conn = get_connection()
    try:
        row = conn.execute("SELECT is_saved FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    finally:
        conn.close()

    if row is None:
        return jsonify({"error": "Inspection not found.", "code": "NOT_FOUND"}), 404

    if not row["is_saved"]:
        save_and_update_inspection(inspection_id, {})

    try:
        report = generate_inspection_report(inspection_id, g.current_user)
        return jsonify({"report": report}), 201
    except Exception as exc:
        return jsonify({"error": f"Failed to generate PDF report: {exc}", "code": "PDF_ERROR"}), 500


@api_bp.route("/reports/<report_code>/pdf", methods=["GET"])
def download_report_pdf(report_code: str):
    safe_code = Path(report_code).name
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT pdf_filename FROM reports WHERE upper(report_code) = upper(?)",
            (safe_code,),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return jsonify({"error": "Report not found.", "code": "REPORT_NOT_FOUND"}), 404

    pdf_path = REPORTS_DIR / row["pdf_filename"]
    if not pdf_path.exists():
        return jsonify({"error": "Report PDF file missing on disk.", "code": "FILE_MISSING"}), 404

    return send_from_directory(
        str(REPORTS_DIR),
        row["pdf_filename"],
        mimetype="application/pdf",
        as_attachment=True,
        download_name=row["pdf_filename"],
    )


@api_bp.route("/reports/verify/<report_code>", methods=["GET"])
def verify_report(report_code: str):
    report = get_report_by_code(report_code)
    if report is None:
        return jsonify(
            {
                "verified": False,
                "error": f"No stored report matches ID '{report_code}'.",
                "code": "REPORT_NOT_FOUND",
            }
        ), 404
    return jsonify(report), 200


# ---------------------------------------------------------------------------
# Safe Media Serving (originals, annotated, crops)
# ---------------------------------------------------------------------------


@api_bp.route("/media/<folder>/<filename>", methods=["GET"])
def serve_media(folder: str, filename: str):
    if folder not in ("originals", "annotated", "crops"):
        return jsonify({"error": "Invalid media folder.", "code": "INVALID_MEDIA"}), 400
    safe_name = Path(filename).name
    if safe_name != filename or ".." in filename:
        return jsonify({"error": "Invalid filename.", "code": "INVALID_FILENAME"}), 400
    target_dir = UPLOADS_DIR / folder
    if not (target_dir / safe_name).exists():
        return jsonify({"error": "Media file not found.", "code": "NOT_FOUND"}), 404
    return send_from_directory(str(target_dir), safe_name)
