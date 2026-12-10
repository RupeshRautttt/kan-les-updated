"""Kannada Lens OCR and translation package."""
from pathlib import Path

from dotenv import load_dotenv

# Loaded here as well as in config.py so the package works when imported
# directly (tests, scripts) and not only through the Flask app.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
