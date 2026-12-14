"""OnionIQ Flask Application Entry Point."""

from __future__ import annotations

import logging

from flask import Flask, jsonify
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from onioniq.config import MAX_CONTENT_LENGTH, REPORTS_DIR
from onioniq.database import get_connection, init_db
from onioniq.inference import ModelLoadError, get_yolo_service
from onioniq.routes import api_bp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("onioniq")


def create_app(preload_model: bool = True) -> Flask:
    """Create and configure the OnionIQ Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

    # Allow local Flutter Web development origins (port 8080 and dynamic localhost ports)
    CORS(
        app,
        resources={
            r"/api/*": {"origins": "*"},
            r"/health": {"origins": "*"},
        },
        supports_credentials=False,
    )

    # Initialize SQLite tables and default demo account/config safely
    init_db()

    # Load YOLO11n model once at startup so requests reuse the singleton
    yolo = get_yolo_service()
    if preload_model:
        try:
            yolo.load()
            logger.info("YOLO11n model loaded successfully. Classes: %s", yolo.get_model_info()["classes"])
        except ModelLoadError as exc:
            logger.error("Model preload failed: %s", exc)

    app.register_blueprint(api_bp)

    @app.route("/health", methods=["GET"])
    def health():
        db_ok = False
        grading_config_ok = False
        try:
            conn = get_connection()
            conn.execute("SELECT 1").fetchone()
            db_ok = True
            cfg_row = conn.execute("SELECT id FROM grading_configs WHERE is_active = 1 LIMIT 1").fetchone()
            grading_config_ok = cfg_row is not None
            conn.close()
        except Exception:
            db_ok = False
            grading_config_ok = False

        report_storage_ok = False
        try:
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            report_storage_ok = REPORTS_DIR.is_dir()
        except Exception:
            report_storage_ok = False

        model_info = yolo.get_model_info()
        return jsonify(
            {
                "project": "OnionIQ",
                "status": "running",
                "database": "ok" if db_ok else "error",
                "model_loaded": model_info["loaded"],
                "model_version": model_info["model_version"],
                "last_inference_ok": model_info["last_inference_ok"],
                "last_inference_ms": model_info["last_inference_ms"],
                "grading_config_ok": grading_config_ok,
                "report_storage_ok": report_storage_ok,
                "classes": model_info["classes"],
            }
        ), 200

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        return jsonify({"error": "Uploaded payload exceeds maximum allowed size (32 MB).", "code": "PAYLOAD_TOO_LARGE"}), 413

    @app.errorhandler(404)
    def handle_not_found(_err):
        return jsonify({"error": "Endpoint not found.", "code": "NOT_FOUND"}), 404

    @app.errorhandler(500)
    def handle_server_error(_err):
        return jsonify({"error": "Internal server error.", "code": "INTERNAL_ERROR"}), 500

    return app


app = create_app(preload_model=True)

if __name__ == "__main__":
    # Disable debug reloader to prevent duplicate YOLO11n model loading in RAM
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
