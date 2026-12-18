import os
import logging
import requests
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("GroqSTT")

class GroqSTT:
    """
    Groq Speech-to-Text (STT) integration using Whisper models.
    Supports Groq OpenAI-compatible audio transcriptions API endpoint.
    Default Model: whisper-large-v3-turbo
    """
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        self._explicit_api_key = api_key
        self._explicit_model_name = model_name
        self.endpoint_url = "https://api.groq.com/openai/v1/audio/transcriptions"
        self.refresh_config()

    def refresh_config(self):
        """Reload API key and model configuration from environment."""
        self.api_key = self._explicit_api_key or os.getenv("GROQ_API_KEY", "")
        self.model_name = self._explicit_model_name or os.getenv(
            "GROQ_STT_MODEL",
            "whisper-large-v3-turbo"
        )

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.startswith("gsk_"))

    def transcribe_bytes(self, audio_bytes: bytes, filename: str = "audio.wav") -> Optional[str]:
        """
        Transcribe audio raw bytes using Groq Speech-to-Text API.
        Default model: whisper-large-v3-turbo
        """
        if not self.is_configured():
            logger.warning("GROQ_API_KEY is not configured or invalid.")
            return None

        headers = {
            "Authorization": f"Bearer {self.api_key}"
        }

        try:
            ext = os.path.splitext(filename)[1].lower().lstrip(".")
            mime_map = {
                "wav": "audio/wav",
                "webm": "audio/webm",
                "ogg": "audio/ogg",
                "mp3": "audio/mpeg",
                "flac": "audio/flac",
            }
            mime_type = mime_map.get(ext, "audio/wav")
            files = {
                "file": (filename, audio_bytes, mime_type)
            }
            data = {
                "model": self.model_name,
                "response_format": "json"
            }

            logger.info(f"Sending STT transcription request to Groq ({self.model_name})...")
            response = requests.post(
                self.endpoint_url,
                headers=headers,
                files=files,
                data=data,
                timeout=12
            )

            if response.status_code == 200:
                res_data = response.json()
                transcript = res_data.get("text", "").strip()
                if transcript:
                    logger.info(f"Groq STT Transcribed successfully: '{transcript}'")
                    return transcript
            else:
                logger.error(f"Groq STT returned status {response.status_code}: {response.text[:200]}")

        except Exception as e:
            logger.error(f"Error calling Groq STT API: {e}")

        return None

    def transcribe_file(self, filepath: str) -> Optional[str]:
        """Transcribe an audio file from local disk path."""
        if not os.path.exists(filepath):
            logger.error(f"Audio file not found: {filepath}")
            return None

        try:
            filename = os.path.basename(filepath)
            with open(filepath, "rb") as f:
                audio_bytes = f.read()
            return self.transcribe_bytes(audio_bytes, filename=filename)
        except Exception as e:
            logger.error(f"Error reading file '{filepath}' for Groq STT: {e}")
            return None
