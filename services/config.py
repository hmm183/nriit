"""Application configuration with cross-platform binary and path resolution."""

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def resolve_tesseract_cmd() -> str | None:
    """Locate the Tesseract OCR executable across environment and OS defaults."""
    candidates = [
        os.getenv("TESSERACT_CMD", "").strip(),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def resolve_yolo_model() -> str:
    """Locate the preferred YOLOv5 weights file in the project directory."""
    env_path = os.getenv("YOLO_MODEL_PATH", "").strip()
    if env_path:
        return env_path

    for filename in ("yolov5su.pt", "yolov5s.pt"):
        candidate = BASE_DIR / filename
        if candidate.is_file():
            return str(candidate)
    return str(BASE_DIR / "yolov5su.pt")


class Config:
    """Central configuration object loaded from environment variables."""

    SECRET_KEY = os.getenv("SECRET_KEY", "nriit-dev-secret-change-in-production")
    UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploads")))
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/").strip()
    MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "1500"))

    TESSERACT_CMD = resolve_tesseract_cmd()
    YOLO_MODEL_PATH = resolve_yolo_model()
    YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.25"))

    IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tiff"}
    MEDICAL_EXTENSIONS = IMAGE_EXTENSIONS | {"pdf"}
