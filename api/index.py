"""Vercel serverless WSGI entrypoint exposing the Flask app."""

from app import app

__all__ = ["app"]
