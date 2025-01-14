"""End-to-end and unit tests for the rebuilt NRIIT Flask application."""

from __future__ import annotations

import io
from pathlib import Path

import fitz
import pytest

from app import create_app
from services.ai_service import (
    extract_invoice_fields_heuristic,
    extract_medical_fields_heuristic,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"


@pytest.fixture()
def client(tmp_path):
    """Create an isolated test client with offline memory DB fallback."""
    test_app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-secret",
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "GEMINI_API_KEY": "",
            # Point at an unreachable high port so tests remain isolated from local MongoDB state.
            "MONGO_URI": "mongodb://127.0.0.1:29999/",
            "MONGO_TIMEOUT_MS": 150,
        }
    )
    return test_app.test_client()


def test_health_and_dashboard_routes(client):
    health_res = client.get("/health")
    assert health_res.status_code == 200
    payload = health_res.get_json()
    assert payload["status"] == "ok"
    assert payload["storage_backend"] == "memory"
    assert payload["yolo_model_exists"] is True

    for path in ("/", "/invoices", "/medical", "/chatbot", "/medical-chat", "/real"):
        res = client.get(path)
        assert res.status_code == 200, f"GET {path} returned {res.status_code}"


def test_invoice_heuristic_parser():
    sample_ocr = (
        "From: Acme Medical Supplies LLC\n"
        "Bill To: City General Clinic\n"
        "Tax: $18.50\n"
        "Grand Total: $245.00\n"
    )
    fields = extract_invoice_fields_heuristic(sample_ocr)
    assert fields["total_bill"] == "$245.00"
    assert fields["taxes"] == "$18.50"
    assert "Acme Medical Supplies" in fields["address_from"]
    assert "City General Clinic" in fields["address_to"]


def test_medical_heuristic_parser():
    sample_text = (
        "Patient Name: Jane Doe\n"
        "Symptoms: Persistent cough and fever\n"
        "Diagnosis: Acute Bronchitis\n"
        "Prescription: Azithromycin 500mg daily\n"
    )
    fields = extract_medical_fields_heuristic(sample_text)
    assert fields["patient_name"] == "Jane Doe"
    assert fields["diagnosis"] == "Acute Bronchitis"
    assert "Azithromycin" in fields["medication"]
    assert "cough" in fields["symptoms"]


def test_invoices_upload_sample_and_validation(client):
    bad = client.post("/invoices", data={}, headers={"Accept": "application/json"})
    assert bad.status_code == 400

    sample_invoice = SAMPLES_DIR / "invo.jpg"
    assert sample_invoice.is_file()
    with sample_invoice.open("rb") as fh:
        res = client.post(
            "/invoices?format=json",
            data={"file": (fh, "invo.jpg")},
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    data = res.get_json()
    assert "invoice" in data
    assert data["invoice"]["filename"] == "invo.jpg"
    assert len(data["raw_ocr"].strip()) > 0


def test_medical_pdf_upload_and_patient_chat_lookup(client):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Patient Name: Rahul Sharma\n"
        "Symptoms: Mild seasonal fatigue\n"
        "Diagnosis: Vitamin D Deficiency\n"
        "Prescription: Cholecalciferol 60000 IU weekly\n",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    upload_res = client.post(
        "/medical?format=json",
        data={"file": (io.BytesIO(pdf_bytes), "rahul_report.pdf")},
        content_type="multipart/form-data",
    )
    assert upload_res.status_code == 200
    record = upload_res.get_json()["medical_record"]
    assert record["patient_name"] == "Rahul Sharma"
    assert record["diagnosis"] == "Vitamin D Deficiency"

    lookup_res = client.post(
        "/medical-chat",
        data={"user_name": "rahul sharma", "question": "What medication was prescribed?"},
    )
    assert lookup_res.status_code == 200
    assert b"Vitamin D Deficiency" in lookup_res.data
    assert b"Cholecalciferol" in lookup_res.data


def test_chatbot_endpoint_validation_and_offline_notice(client):
    empty_res = client.post("/ask-chatbot", json={"question": ""})
    assert empty_res.status_code == 400

    ok_res = client.post("/ask-chatbot", json={"question": "Hello"})
    assert ok_res.status_code == 200
    payload = ok_res.get_json()
    assert payload["mode"] == "offline_notice"
    assert "GEMINI_API_KEY" in payload["answer"]


def test_yolo_real_detection_and_chat_qa(client):
    sample_scene = SAMPLES_DIR / "example.jpeg"
    assert sample_scene.is_file()
    with sample_scene.open("rb") as fh:
        res = client.post(
            "/real?format=json",
            data={"image": (fh, "example.jpeg")},
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["annotated_image"].startswith("data:image/jpeg;base64,")
    assert isinstance(payload["predictions"], list)
    assert any(pred["object"] == "cat" for pred in payload["predictions"])

    count_res = client.post("/chat", json={"query": "How many objects?"})
    assert count_res.status_code == 200
    assert "Detected" in count_res.get_json()["response"]

    conf_res = client.post("/chat", json={"query": "What has the highest confidence?"})
    assert conf_res.status_code == 200
    assert "Highest confidence detection" in conf_res.get_json()["response"]


def test_video_feed_without_camera_returns_503(client, monkeypatch):
    def fake_unavailable(*_args, **_kwargs):
        from services.vision_service import CameraUnavailableError

        raise CameraUnavailableError("No camera attached.")

    monkeypatch.setattr(
        client.application.extensions["vision"],
        "stream_camera_frames",
        fake_unavailable,
    )
    res = client.get("/video_feed")
    assert res.status_code == 503
    assert "No camera attached" in res.get_json()["error"]
