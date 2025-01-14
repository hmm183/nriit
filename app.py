"""NRIIT AI Vision & Document Intelligence Suite - Flask Web Application."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    render_template,
    request,
)
from werkzeug.utils import secure_filename

from services.ai_service import AIService
from services.config import Config
from services.db import DataStore
from services.ocr_service import OCRService
from services.vision_service import (
    CameraUnavailableError,
    VisionService,
    answer_object_query,
)


def _allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Validate that an uploaded filename carries an accepted extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def _wants_json() -> bool:
    """Return True when the caller explicitly requested JSON."""
    if request.args.get("format") == "json":
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return (
        best == "application/json"
        and request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


def _save_temp_upload(file_storage: Any, upload_dir: Path) -> Path:
    """Persist an uploaded file using a collision-safe filename."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(file_storage.filename or "upload.bin") or "upload.bin"
    unique_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
    dest = upload_dir / unique_name
    file_storage.save(str(dest))
    return dest


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Build and configure the Flask application instance."""
    app = Flask(__name__, template_folder="templates")
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    upload_dir = Path(app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    store = DataStore(
        mongo_uri=app.config["MONGO_URI"],
        timeout_ms=app.config.get("MONGO_TIMEOUT_MS", 1500),
    )
    ai_service = AIService(
        api_key=app.config.get("GEMINI_API_KEY", ""),
        model_name=app.config.get("GEMINI_MODEL", "gemini-2.5-flash"),
    )
    ocr_service = OCRService(tesseract_cmd=app.config.get("TESSERACT_CMD"))
    vision_service = VisionService(
        model_path=app.config["YOLO_MODEL_PATH"],
        conf_threshold=app.config.get("YOLO_CONFIDENCE", 0.25),
    )

    app.extensions["store"] = store
    app.extensions["ai"] = ai_service
    app.extensions["ocr"] = ocr_service
    app.extensions["vision"] = vision_service
    app.config["LAST_DETECTIONS"] = []

    def build_status() -> dict[str, Any]:
        return {
            "status": "ok",
            "storage_backend": store.backend_name,
            "tesseract_available": ocr_service.tesseract_available,
            "gemini_configured": ai_service.is_configured,
            "yolo_model_path": app.config["YOLO_MODEL_PATH"],
            "yolo_model_exists": Path(app.config["YOLO_MODEL_PATH"]).is_file(),
        }

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(build_status()), 200

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html", system_status=build_status())

    @app.route("/video_feed", methods=["GET"])
    def video_feed():
        try:
            stream = vision_service.stream_camera_frames()
            first_chunk = next(stream)
        except CameraUnavailableError as exc:
            return jsonify({"error": str(exc)}), 503
        except StopIteration:
            return jsonify({"error": "Camera stream ended unexpectedly."}), 503

        def chained():
            yield first_chunk
            yield from stream

        return Response(chained(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/invoices", methods=["GET", "POST"])
    def invoices():
        extracted_result = None
        raw_ocr = ""
        error_msg = None

        if request.method == "POST":
            uploaded = request.files.get("file")
            if uploaded is None or not uploaded.filename:
                error_msg = "Please select an invoice image file to upload."
                if _wants_json():
                    return jsonify({"error": error_msg}), 400
                flash(error_msg, "error")
            elif not _allowed_file(uploaded.filename, app.config["IMAGE_EXTENSIONS"]):
                error_msg = "Unsupported format. Upload PNG, JPG, JPEG, BMP, TIFF, or WEBP."
                if _wants_json():
                    return jsonify({"error": error_msg}), 400
                flash(error_msg, "error")
            else:
                temp_path = _save_temp_upload(uploaded, upload_dir)
                try:
                    raw_ocr = ocr_service.extract_from_image(temp_path)
                    fields = ai_service.extract_invoice(raw_ocr)
                    saved = store.insert_invoice(
                        {
                            "filename": secure_filename(uploaded.filename),
                            **fields,
                            "ocr_preview": raw_ocr[:600],
                        }
                    )
                    extracted_result = saved
                    if _wants_json():
                        return jsonify({"invoice": saved, "raw_ocr": raw_ocr}), 200
                except Exception as exc:
                    error_msg = f"Failed to process invoice image: {exc}"
                    if _wants_json():
                        return jsonify({"error": error_msg}), 500
                    flash(error_msg, "error")
                finally:
                    if temp_path.exists():
                        temp_path.unlink(missing_ok=True)

        recent_invoices = store.list_invoices(limit=8)
        status_code = 400 if error_msg else 200
        return (
            render_template(
                "invoindex.html",
                result=extracted_result,
                raw_ocr=raw_ocr,
                recent_invoices=recent_invoices,
                error=error_msg,
            ),
            status_code,
        )

    @app.route("/medical", methods=["GET", "POST"])
    def medical():
        extracted_record = None
        raw_ocr = ""
        error_msg = None

        if request.method == "POST":
            uploaded = request.files.get("file")
            if uploaded is None or not uploaded.filename:
                error_msg = "Please select a medical report (PDF or image) to upload."
                if _wants_json():
                    return jsonify({"error": error_msg}), 400
                flash(error_msg, "error")
            elif not _allowed_file(uploaded.filename, app.config["MEDICAL_EXTENSIONS"]):
                error_msg = "Unsupported file type. Upload a PDF, PNG, JPG, JPEG, or TIFF file."
                if _wants_json():
                    return jsonify({"error": error_msg}), 400
                flash(error_msg, "error")
            else:
                temp_path = _save_temp_upload(uploaded, upload_dir)
                try:
                    raw_ocr = ocr_service.extract_from_document(temp_path)
                    fields = ai_service.extract_medical_record(raw_ocr)
                    saved = store.insert_medical_record(
                        {
                            "filename": secure_filename(uploaded.filename),
                            **fields,
                            "ocr_preview": raw_ocr[:600],
                        }
                    )
                    extracted_record = saved
                    if _wants_json():
                        return jsonify({"medical_record": saved, "raw_ocr": raw_ocr}), 200
                except Exception as exc:
                    error_msg = f"Failed to process medical document: {exc}"
                    if _wants_json():
                        return jsonify({"error": error_msg}), 500
                    flash(error_msg, "error")
                finally:
                    if temp_path.exists():
                        temp_path.unlink(missing_ok=True)

        recent_records = store.list_medical_records(limit=8)
        status_code = 400 if error_msg else 200
        return (
            render_template(
                "mediindex.html",
                result=extracted_record,
                raw_ocr=raw_ocr,
                recent_records=recent_records,
                error=error_msg,
            ),
            status_code,
        )

    @app.route("/chatbot", methods=["GET"])
    def chatbot_page():
        return render_template("chatbot.html", gemini_configured=ai_service.is_configured)

    @app.route("/ask-chatbot", methods=["POST"])
    def ask_chatbot():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        if not question:
            return jsonify({"error": "No question provided."}), 400

        answer, mode = ai_service.ask_chatbot(question)
        return jsonify({"answer": answer, "mode": mode}), 200

    @app.route("/medical-chat", methods=["GET", "POST"])
    def medical_chat():
        response_summary = None
        response_mode = None
        matched_record = None
        searched_name = ""
        error_msg = None

        if request.method == "POST":
            searched_name = request.form.get("user_name", "").strip()
            follow_up = request.form.get("question", "").strip()
            if not searched_name:
                error_msg = "Please enter a patient name."
            else:
                matched_record = store.find_patient_record(searched_name)
                result = ai_service.summarize_patient_care(
                    user_name=searched_name,
                    record=matched_record,
                    follow_up_question=follow_up,
                )
                response_summary = result["summary"]
                response_mode = result["mode"]

        known_patients = store.list_medical_records(limit=10)
        return (
            render_template(
                "medical_chat.html",
                user_name=searched_name,
                record=matched_record,
                response_text=response_summary,
                response_mode=response_mode,
                known_patients=known_patients,
                error=error_msg,
            ),
            400 if error_msg else 200,
        )

    @app.route("/real", methods=["GET", "POST"])
    def upload_image():
        if request.method == "POST":
            uploaded = request.files.get("image") or request.files.get("file")
            if uploaded is None or not uploaded.filename:
                return render_template("upload.html", error="No image selected."), 400
            if not _allowed_file(uploaded.filename, app.config["IMAGE_EXTENSIONS"]):
                return (
                    render_template(
                        "upload.html",
                        error="Unsupported image format. Use PNG, JPG, JPEG, BMP, or WEBP.",
                    ),
                    400,
                )

            temp_path = _save_temp_upload(uploaded, upload_dir)
            try:
                predictions, annotated_uri = vision_service.detect_image(temp_path)
                app.config["LAST_DETECTIONS"] = predictions
                if _wants_json():
                    return jsonify(
                        {
                            "predictions": predictions,
                            "annotated_image": annotated_uri,
                        }
                    ), 200
                return render_template(
                    "chat.html",
                    predictions=predictions,
                    annotated_image=annotated_uri,
                    filename=secure_filename(uploaded.filename),
                )
            except Exception as exc:
                return render_template("upload.html", error=f"Detection failed: {exc}"), 400
            finally:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)

        return render_template("upload.html")

    @app.route("/chat", methods=["POST"])
    def chat():
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        if not query:
            return jsonify({"error": "No query provided."}), 400

        predictions = app.config.get("LAST_DETECTIONS", [])
        reply = answer_object_query(query, predictions)
        return jsonify({"response": reply, "predictions_count": len(predictions)}), 200

    @app.errorhandler(413)
    def payload_too_large(_err):
        return jsonify({"error": "Uploaded file exceeds the 16 MB limit."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
