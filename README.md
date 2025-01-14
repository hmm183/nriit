# NRIIT AI Vision & Document Intelligence Suite

A modular Flask web application built during the NRIIT Hackathon combining **YOLOv5 object detection**, **invoice & medical report OCR**, **MongoDB record persistence (with automatic in-memory fallback)**, and **Gemini-assisted clinical & general Q&A**.

## Features

- **Live Vision & System Dashboard (`/`, `/video_feed`, `/health`)**: Streams live YOLOv5 detections from an attached camera (`/video_feed`, returning HTTP `503` cleanly when no camera is available) alongside live dependency status.
- **Image Object Detection & Query (`/real`, `/chat`)**: Runs lazy-loaded `yolov5su.pt` inference on uploaded images, renders annotated bounding boxes, and answers interactive count, label, and confidence queries.
- **Invoice OCR Extraction (`/invoices`)**: Extracts text from receipt/invoice images via OpenCV preprocessing + Tesseract OCR, structures `total_bill`, `taxes`, `address_from`, and `address_to` (using Gemini when configured or deterministic regex heuristics offline), and stores results.
- **Medical Report OCR (`/medical`)**: Extracts text from both native/scanned **PDFs** (via PyMuPDF + Tesseract fallback) and **images**, structuring `patient_name`, `diagnosis`, `medication`, and `symptoms`.
- **Patient Care Lookup (`/medical-chat`)**: Queries stored medical records by patient name (case-insensitive) and produces concise care summaries.
- **AI Assistant (`/chatbot`, `/ask-chatbot`)**: Interactive Q&A backed by `google-genai` (with clear offline notice mode when `GEMINI_API_KEY` is unset).

## Project Structure

```text
nriit/
├── app.py                  # Flask application factory & route handlers
├── api/
│   └── index.py            # WSGI entrypoint for Vercel (vercel.json)
├── services/
│   ├── ai_service.py       # Gemini client + invoice/medical heuristic extractors
│   ├── config.py           # Cross-platform binary & env configuration
│   ├── db.py               # MongoDB client with automatic in-memory fallback
│   ├── ocr_service.py      # Tesseract image OCR + PyMuPDF PDF extraction
│   └── vision_service.py   # Lazy YOLOv5 loader, frame annotator, camera & Q&A
├── templates/              # Shared Jinja layout + responsive UI views
├── samples/                # Sample invoice, medical, and scene images
├── tests/                  # Pytest integration & unit test suite
├── yolov5su.pt             # Pretrained YOLOv5s-u weights
├── requirements.txt
└── .env.example
```

## Setup & Running Locally

1. **Install Tesseract OCR** (needed only for image/scanned-PDF OCR; ensure `tesseract` is on `PATH` or set `TESSERACT_CMD` in `.env`).
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables** (optional):
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to add `GEMINI_API_KEY` or `MONGO_URI`. Without them, the app automatically operates with heuristic extraction and an in-memory record store.
4. **Start the server**:
   ```bash
   python app.py
   ```
   Visit `http://localhost:5000`.

## Routes Reference

| Endpoint | Methods | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Main dashboard & live camera viewer |
| `/health` | `GET` | JSON readiness check (`storage_backend`, `tesseract_available`, `gemini_configured`, `yolo_model_exists`) |
| `/video_feed` | `GET` | MJPEG live webcam YOLO stream (`503` JSON if no camera) |
| `/invoices` | `GET`, `POST` | Upload invoice image (`file`) -> OCR & field extraction |
| `/medical` | `GET`, `POST` | Upload PDF/image (`file`) -> clinical record extraction |
| `/medical-chat` | `GET`, `POST` | Look up patient record by `user_name` |
| `/chatbot` | `GET` | Interactive AI assistant UI |
| `/ask-chatbot` | `POST` | JSON `{ "question": "..." }` -> `{ "answer", "mode" }` |
| `/real` | `GET`, `POST` | Upload scene image (`image`) -> YOLOv5 detections & preview |
| `/chat` | `POST` | JSON `{ "query": "..." }` -> answer about last detected objects |

## Running Tests

```bash
pytest -v
```
