"""Data persistence layer using MongoDB with automatic in-memory fallback."""

from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from pymongo import MongoClient
from pymongo.errors import PyMongoError


def _serialize_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert MongoDB ObjectId values to strings for JSON/template rendering."""
    if doc is None:
        return None
    cleaned = dict(doc)
    if "_id" in cleaned:
        cleaned["_id"] = str(cleaned["_id"])
    return cleaned


class DataStore:
    """Stores invoice and medical records in MongoDB or a thread-safe memory store."""

    def __init__(self, mongo_uri: str, timeout_ms: int = 1500) -> None:
        self.mongo_uri = mongo_uri
        self.timeout_ms = timeout_ms
        self._lock = Lock()
        self._client: MongoClient | None = None
        self._mongo_available: bool | None = None
        self._memory_invoices: list[dict[str, Any]] = []
        self._memory_medical: list[dict[str, Any]] = []

    def _get_client(self) -> MongoClient | None:
        """Lazily probe MongoDB; return None if unreachable."""
        if self._mongo_available is False:
            return None
        if self._client is None:
            try:
                client = MongoClient(
                    self.mongo_uri,
                    serverSelectionTimeoutMS=self.timeout_ms,
                    connectTimeoutMS=self.timeout_ms,
                )
                client.admin.command("ping")
                self._client = client
                self._mongo_available = True
            except PyMongoError:
                self._mongo_available = False
                return None
        return self._client

    @property
    def backend_name(self) -> str:
        """Return 'mongodb' when connected or 'memory' when running in fallback mode."""
        return "mongodb" if self._get_client() is not None else "memory"

    def insert_invoice(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist an extracted invoice document and return the stored copy."""
        payload = {
            **record,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        client = self._get_client()
        if client is not None:
            try:
                res = client["invoice_data"]["invoices"].insert_one(dict(payload))
                payload["_id"] = str(res.inserted_id)
                return payload
            except PyMongoError:
                self._mongo_available = False

        with self._lock:
            payload["_id"] = f"mem-inv-{len(self._memory_invoices) + 1}"
            self._memory_invoices.append(copy.deepcopy(payload))
        return payload

    def list_invoices(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent invoice records newest-first."""
        client = self._get_client()
        if client is not None:
            try:
                cursor = (
                    client["invoice_data"]["invoices"]
                    .find()
                    .sort("_id", -1)
                    .limit(limit)
                )
                return [_serialize_doc(doc) for doc in cursor if doc]
            except PyMongoError:
                self._mongo_available = False

        with self._lock:
            return [copy.deepcopy(item) for item in reversed(self._memory_invoices[-limit:])]

    def insert_medical_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Persist an extracted medical record and return the stored copy."""
        payload = {
            **record,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        client = self._get_client()
        if client is not None:
            try:
                res = client["medical_data"]["medical_records"].insert_one(dict(payload))
                payload["_id"] = str(res.inserted_id)
                return payload
            except PyMongoError:
                self._mongo_available = False

        with self._lock:
            payload["_id"] = f"mem-med-{len(self._memory_medical) + 1}"
            self._memory_medical.append(copy.deepcopy(payload))
        return payload

    def list_medical_records(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent medical records newest-first."""
        client = self._get_client()
        if client is not None:
            try:
                cursor = (
                    client["medical_data"]["medical_records"]
                    .find()
                    .sort("_id", -1)
                    .limit(limit)
                )
                return [_serialize_doc(doc) for doc in cursor if doc]
            except PyMongoError:
                self._mongo_available = False

        with self._lock:
            return [copy.deepcopy(item) for item in reversed(self._memory_medical[-limit:])]

    def find_patient_record(self, patient_name: str) -> dict[str, Any] | None:
        """Find the most recent medical record matching patient_name (case-insensitive)."""
        target = patient_name.strip()
        if not target:
            return None

        client = self._get_client()
        if client is not None:
            try:
                doc = client["medical_data"]["medical_records"].find_one(
                    {"patient_name": {"$regex": f"^{re.escape(target)}$", "$options": "i"}},
                    sort=[("_id", -1)],
                )
                if doc is not None:
                    return _serialize_doc(doc)
            except PyMongoError:
                self._mongo_available = False

        target_lower = target.lower()
        with self._lock:
            for item in reversed(self._memory_medical):
                if str(item.get("patient_name", "")).strip().lower() == target_lower:
                    return copy.deepcopy(item)
        return None
