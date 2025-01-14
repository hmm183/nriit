"""Lazy YOLOv5 object detection, annotated previews, and camera stream helpers."""

from __future__ import annotations

import base64
from collections import Counter
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

import cv2
import numpy as np


class CameraUnavailableError(RuntimeError):
    """Raised when no local camera device can be opened."""


class VisionService:
    """Manages lazy YOLO loading, image inference, and query answering."""

    def __init__(self, model_path: str, conf_threshold: float = 0.25) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self._model: Any = None
        self._lock = Lock()

    def _get_model(self) -> Any:
        """Load the YOLO model once on first demand."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from ultralytics import YOLO

                    self._model = YOLO(self.model_path)
        return self._model

    def detect_image(self, image_path: str | Path) -> tuple[list[dict[str, Any]], str]:
        """Run YOLO inference on an image file and return detections + base64 JPEG."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Uploaded file is not a valid image.")

        model = self._get_model()
        results = model.predict(source=frame, conf=self.conf_threshold, verbose=False)
        result = results[0]
        boxes = result.boxes
        names = result.names

        predictions: list[dict[str, Any]] = []
        annotated = frame.copy()

        if boxes is not None and len(boxes) > 0:
            for xyxy, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                x1, y1, x2, y2 = [int(v) for v in xyxy.tolist()]
                label = str(names[int(cls_id)])
                confidence = round(float(conf.item()), 4)
                predictions.append(
                    {
                        "object": label,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                    }
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 2)
                caption = f"{label} {confidence:.2f}"
                cv2.putText(
                    annotated,
                    caption,
                    (x1, max(y1 - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (16, 185, 129),
                    2,
                )

        predictions.sort(key=lambda item: item["confidence"], reverse=True)
        ok, buf = cv2.imencode(".jpg", annotated)
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return predictions, data_uri

    def stream_camera_frames(self, camera_index: int = 0) -> Iterator[bytes]:
        """Yield MJPEG frames with live bounding boxes, or raise CameraUnavailableError."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailableError(
                "No camera device detected on this machine. Use /real to upload images instead."
            )

        model = self._get_model()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                results = model.predict(source=frame, conf=self.conf_threshold, verbose=False)
                boxes = results[0].boxes
                names = results[0].names
                if boxes is not None and len(boxes) > 0:
                    for xyxy, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
                        x1, y1, x2, y2 = [int(v) for v in xyxy.tolist()]
                        label = str(names[int(cls_id)])
                        score = float(conf.item())
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (16, 185, 129), 2)
                        cv2.putText(
                            frame,
                            f"{label} {score:.2f}",
                            (x1, max(y1 - 8, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (16, 185, 129),
                            2,
                        )
                encoded_ok, buffer = cv2.imencode(".jpg", frame)
                if not encoded_ok:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
        finally:
            cap.release()


def answer_object_query(query: str, predictions: list[dict[str, Any]]) -> str:
    """Answer natural-language questions about the latest YOLO detection output."""
    text = query.strip()
    if not text:
        return "Please enter a question about the detected objects."

    if not predictions:
        return "No objects have been detected yet. Upload an image on /real first."

    lowered = text.lower()
    counts = Counter(p["object"] for p in predictions)
    top = max(predictions, key=lambda p: p["confidence"])

    if "how many" in lowered or "count" in lowered:
        breakdown = ", ".join(f"{qty} {name}" for name, qty in counts.items())
        return f"Detected {len(predictions)} total object(s): {breakdown}."

    if "highest" in lowered or "confidence" in lowered or "most confident" in lowered or "sure" in lowered:
        return (
            f"Highest confidence detection: {top['object']} "
            f"({top['confidence']:.2%})."
        )

    if any(word in lowered for word in ("what", "list", "all", "objects", "see", "detected", "tell me")):
        summary = ", ".join(
            f"{p['object']} ({p['confidence']:.0%})" for p in predictions
        )
        return f"Detected objects: {summary}."

    for label in counts:
        if label.lower() in lowered:
            matching = [p for p in predictions if p["object"].lower() == label.lower()]
            best = max(matching, key=lambda p: p["confidence"])
            return (
                f"Found {len(matching)} instance(s) of '{label}' "
                f"(top confidence: {best['confidence']:.2%})."
            )

    summary = ", ".join(f"{qty}x {name}" for name, qty in counts.items())
    return (
        f"Current detections: {summary}. "
        "Try asking 'How many objects?', 'What is the highest confidence?', "
        "or ask about a specific detected label."
    )
