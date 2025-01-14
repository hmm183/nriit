"""Gemini AI client and deterministic heuristic extractors."""

from __future__ import annotations

import json
import re
from typing import Any


def _strip_json_fences(raw: str) -> str:
    """Remove optional Markdown code fences from LLM JSON output."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_invoice_fields_heuristic(raw_text: str) -> dict[str, str]:
    """Extract key invoice fields cleanly using regex heuristics on OCR text."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    total_match = re.search(
        r"(?:grand\s+total|total\s+amount|amount\s+due|balance\s+due|total)\s*[:\-]?\s*([$\u20b9\u20ac\u00a3]?\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?)",
        raw_text,
        flags=re.IGNORECASE,
    )
    tax_match = re.search(
        r"(?:sales\s+tax|gst|vat|cgst|sgst|tax(?:\s*\([^)]+\))?)\s*[:\-]?\s*([$\u20b9\u20ac\u00a3]?\s*[0-9][0-9,]*(?:\.[0-9]{1,2})?(?:\s*%)?)",
        raw_text,
        flags=re.IGNORECASE,
    )
    from_match = re.search(
        r"(?:from|vendor|seller|issued\s+by)\s*[:\-]\s*(.+)",
        raw_text,
        flags=re.IGNORECASE,
    )
    to_match = re.search(
        r"(?:bill\s*to|billed\s*to|ship\s*to|customer|to)\s*[:\-]\s*(.+)",
        raw_text,
        flags=re.IGNORECASE,
    )

    address_from = from_match.group(1).strip() if from_match else (lines[0] if lines else "Unknown")
    address_to = to_match.group(1).strip() if to_match else "Unknown"

    return {
        "total_bill": total_match.group(1).strip() if total_match else "Unknown",
        "taxes": tax_match.group(1).strip() if tax_match else "Unknown",
        "address_from": address_from,
        "address_to": address_to,
    }


def extract_medical_fields_heuristic(raw_text: str) -> dict[str, str]:
    """Extract patient name, diagnosis, and medication heuristically from clinical text."""
    name_match = re.search(
        r"(?:patient\s*name|patient|name)\s*[:\-]\s*([A-Za-z][A-Za-z\s.'-]{1,60}?)(?=\s*(?:\n|,|diagnosis|symptoms|age|gender|prescription|medication|$))",
        raw_text,
        flags=re.IGNORECASE,
    )
    diagnosis_match = re.search(
        r"(?:diagnosis|impression|assessment|condition)\s*[:\-]\s*([^\n,]{2,120})",
        raw_text,
        flags=re.IGNORECASE,
    )
    medication_match = re.search(
        r"(?:prescription|medications?|rx|treatment)\s*[:\-]\s*([^\n]{2,160})",
        raw_text,
        flags=re.IGNORECASE,
    )
    symptoms_match = re.search(
        r"(?:symptoms?|chief\s+complaint)\s*[:\-]\s*([^\n]{2,140})",
        raw_text,
        flags=re.IGNORECASE,
    )

    return {
        "patient_name": name_match.group(1).strip() if name_match else "Unknown",
        "diagnosis": diagnosis_match.group(1).strip() if diagnosis_match else "Unknown",
        "medication": medication_match.group(1).strip() if medication_match else "Unknown",
        "symptoms": symptoms_match.group(1).strip() if symptoms_match else "Not specified",
    }


class AIService:
    """Thin wrapper around Google Gemini with safe heuristic/offline fallbacks."""

    def __init__(self, api_key: str = "", model_name: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key.strip()
        self.model_name = model_name.strip() or "gemini-2.5-flash"
        self._client: Any = None
        self._legacy_model: Any = None
        self._init_error: str | None = None

    @property
    def is_configured(self) -> bool:
        """Return True when a Gemini API key is configured."""
        return bool(self.api_key)

    def _generate_raw(self, prompt: str) -> str:
        """Invoke Gemini using google-genai first, falling back to google-generativeai."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        try:
            from google import genai  # type: ignore

            if self._client is None:
                self._client = genai.Client(api_key=self.api_key)
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
            return (getattr(response, "text", None) or "").strip()
        except ImportError:
            import google.generativeai as legacy_genai  # type: ignore

            if self._legacy_model is None:
                legacy_genai.configure(api_key=self.api_key)
                self._legacy_model = legacy_genai.GenerativeModel(self.model_name)
            response = self._legacy_model.generate_content(prompt)
            return (getattr(response, "text", None) or "").strip()

    def ask_chatbot(self, question: str) -> tuple[str, str]:
        """Answer a general question; returns (answer_text, mode)."""
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        if not self.is_configured:
            return (
                "Gemini API key is not configured. Add GEMINI_API_KEY to your .env file "
                "to enable live AI responses. Offline OCR, YOLO detection, and record lookups "
                "remain fully functional.",
                "offline_notice",
            )

        try:
            answer = self._generate_raw(clean_q)
            return answer or "No response generated.", "gemini"
        except Exception as exc:
            return (
                f"Unable to reach Gemini right now ({exc}). "
                "Verify GEMINI_API_KEY and network access.",
                "error_fallback",
            )

    def extract_invoice(self, ocr_text: str) -> dict[str, Any]:
        """Parse structured invoice fields from OCR text."""
        heuristic = extract_invoice_fields_heuristic(ocr_text)
        if not self.is_configured or not ocr_text.strip():
            return {**heuristic, "extraction_mode": "heuristic"}

        prompt = (
            "Extract the following invoice fields from the OCR text as valid JSON with keys "
            "`total_bill`, `taxes`, `address_from`, and `address_to`. "
            'Use "Unknown" when a value cannot be determined. Return JSON only.\n\n'
            f"OCR Text:\n{ocr_text}"
        )
        try:
            raw = self._generate_raw(prompt)
            parsed = json.loads(_strip_json_fences(raw))
            return {
                "total_bill": str(parsed.get("total_bill") or heuristic["total_bill"]),
                "taxes": str(parsed.get("taxes") or heuristic["taxes"]),
                "address_from": str(parsed.get("address_from") or heuristic["address_from"]),
                "address_to": str(parsed.get("address_to") or heuristic["address_to"]),
                "extraction_mode": "gemini",
            }
        except Exception:
            return {**heuristic, "extraction_mode": "heuristic"}

    def extract_medical_record(self, ocr_text: str) -> dict[str, Any]:
        """Parse patient name, diagnosis, medication, and symptoms from clinical text."""
        heuristic = extract_medical_fields_heuristic(ocr_text)
        if not self.is_configured or not ocr_text.strip():
            return {**heuristic, "extraction_mode": "heuristic"}

        prompt = (
            "Extract clinical fields from the document text as valid JSON with keys "
            "`patient_name`, `diagnosis`, `medication`, and `symptoms`. "
            'Use "Unknown" when missing. Return JSON only.\n\n'
            f"Clinical Text:\n{ocr_text}"
        )
        try:
            raw = self._generate_raw(prompt)
            parsed = json.loads(_strip_json_fences(raw))
            return {
                "patient_name": str(parsed.get("patient_name") or heuristic["patient_name"]),
                "diagnosis": str(parsed.get("diagnosis") or heuristic["diagnosis"]),
                "medication": str(parsed.get("medication") or heuristic["medication"]),
                "symptoms": str(parsed.get("symptoms") or heuristic["symptoms"]),
                "extraction_mode": "gemini",
            }
        except Exception:
            return {**heuristic, "extraction_mode": "heuristic"}

    def summarize_patient_care(
        self,
        user_name: str,
        record: dict[str, Any] | None,
        follow_up_question: str = "",
    ) -> dict[str, str]:
        """Generate clinical context summary from stored patient records."""
        if record:
            diagnosis = str(record.get("diagnosis", "Unknown"))
            medication = str(record.get("medication", "None recorded"))
            symptoms = str(record.get("symptoms", "Not specified"))
            prev_tx = str(record.get("previous_treatments", "None recorded"))
        else:
            diagnosis = "No record found in database"
            medication = "None recorded"
            symptoms = "None recorded"
            prev_tx = "None recorded"

        offline_summary = (
            f"Record summary for {user_name}: Diagnosis — {diagnosis}. "
            f"Current/prescribed medication — {medication}. "
            f"Reported symptoms — {symptoms}. "
            "Always confirm diagnostic or treatment decisions with a licensed clinician."
        )

        if not self.is_configured:
            return {"summary": offline_summary, "mode": "record_lookup"}

        prompt = (
            f"Patient Name: {user_name}\n"
            f"Diagnosis: {diagnosis}\n"
            f"Medication: {medication}\n"
            f"Symptoms: {symptoms}\n"
            f"Previous Treatments: {prev_tx}\n"
            f"User Question: {follow_up_question or 'Provide a concise care summary and follow-up considerations.'}\n"
            "Respond concisely in plain text and include a reminder to consult a qualified physician."
        )
        try:
            ai_reply = self._generate_raw(prompt)
            return {"summary": ai_reply or offline_summary, "mode": "gemini"}
        except Exception:
            return {"summary": offline_summary, "mode": "record_lookup"}
