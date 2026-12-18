import os
import logging
import requests
from typing import Optional, Tuple
from dotenv import load_dotenv

from core.groq_stt import GroqSTT
from core.nvidia_stt import NvidiaSTT

load_dotenv()
logger = logging.getLogger("UniversalSTT")

STT_PROVIDER_CATALOG = {
    "groq": {
        "label": "Groq Whisper",
        "models": ["whisper-large-v3-turbo", "whisper-large-v3", "distil-whisper-large-v3-en"],
    },
    "nvidia": {
        "label": "NVIDIA Riva Parakeet ASR",
        "models": ["nvidia/parakeet-ctc-0_6b-asr", "nvidia/canary-1b-asr"],
    },
    "openai": {
        "label": "OpenAI / Custom Whisper API",
        "models": ["gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"],
    },
    "gemini": {
        "label": "Google Gemini Audio Transcription",
        "models": ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"],
    },
    "web_speech": {
        "label": "Browser Web Speech API",
        "models": ["browser-speech-recognition"],
    },
}


def detect_audio_format(audio_bytes: bytes) -> Tuple[str, str]:
    """Detect (filename, mime_type) from audio container magic bytes."""
    if len(audio_bytes) >= 4:
        if audio_bytes[:4] == b"RIFF":
            return "audio.wav", "audio/wav"
        if audio_bytes[:4] == b"OggS":
            return "audio.ogg", "audio/ogg"
        if audio_bytes[:4] == b"fLaC":
            return "audio.flac", "audio/flac"
        if audio_bytes[:4] == b"\x1a\x45\xdf\xa3":
            return "audio.webm", "audio/webm"
        if audio_bytes[:3] == b"ID3" or (audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0):
            return "audio.mp3", "audio/mpeg"
    return "audio.webm", "audio/webm"


class UniversalSTT:
    """
    Universal Speech-to-Text router supporting:
    - groq (Groq Whisper)
    - nvidia (NVIDIA Parakeet ASR)
    - openai (OpenAI / OpenAI-compatible /v1/audio/transcriptions)
    - gemini (Google Gemini multimodal audio transcription)
    - web_speech (Browser-side SpeechRecognition)
    """

    def __init__(self, groq_stt: Optional[GroqSTT] = None, nvidia_stt: Optional[NvidiaSTT] = None):
        self.groq_stt = groq_stt or GroqSTT()
        self.nvidia_stt = nvidia_stt or NvidiaSTT()
        self.refresh_config()

    def refresh_config(self):
        """Reload all STT API keys, base URLs, and model names from environment."""
        self.groq_stt.refresh_config()
        self.nvidia_stt.refresh_config()

        self.stt_model = os.getenv("STT_MODEL", "").strip()
        self.stt_base_url = (
            os.getenv("STT_BASE_URL", "").strip()
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        ).rstrip("/")
        self.stt_api_key = (
            os.getenv("STT_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    def is_any_configured(self) -> bool:
        is_local = any(h in self.stt_base_url for h in ("localhost", "127.0.0.1"))
        return bool(
            self.groq_stt.is_configured()
            or self.nvidia_stt.is_configured()
            or self.stt_api_key
            or is_local
            or self.gemini_api_key
        )

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        provider: str = "groq",
        model: Optional[str] = None,
        sample_rate_hz: int = 16000,
    ) -> Tuple[Optional[str], str]:
        """Transcribe audio bytes using requested STT provider with automatic fallback."""
        if not audio_bytes:
            return None, ""

        prov = (provider or "groq").strip().lower()
        chosen_model = (model or self.stt_model).strip() or None
        filename, mime_type = detect_audio_format(audio_bytes)

        # Build prioritized provider chain
        all_provs = ["groq", "nvidia", "openai", "gemini"]
        if prov == "web_speech":
            chain = all_provs
        else:
            chain = [prov] + [p for p in all_provs if p != prov]

        for idx, p in enumerate(chain):
            m = chosen_model if idx == 0 else None
            if p == "groq" and self.groq_stt.is_configured():
                if m:
                    self.groq_stt.model_name = m
                txt = self.groq_stt.transcribe_bytes(audio_bytes, filename=filename)
                if txt:
                    return txt, self.groq_stt.model_name
            elif p == "nvidia" and self.nvidia_stt.is_configured():
                if m:
                    self.nvidia_stt.model_name = m
                txt = self.nvidia_stt.transcribe_bytes(audio_bytes, sample_rate_hz=sample_rate_hz)
                if txt:
                    return txt, self.nvidia_stt.model_name
            elif p == "openai":
                txt, used = self._transcribe_openai(audio_bytes, filename, mime_type, model=m)
                if txt:
                    return txt, used
            elif p == "gemini" and self.gemini_api_key:
                txt, used = self._transcribe_gemini(audio_bytes, mime_type, model=m)
                if txt:
                    return txt, used

        return None, ""

    def _transcribe_openai(
        self,
        audio_bytes: bytes,
        filename: str,
        mime_type: str,
        model: Optional[str] = None,
    ) -> Tuple[Optional[str], str]:
        base = self.stt_base_url or "https://api.openai.com/v1"
        endpoint = base if base.endswith("/audio/transcriptions") else f"{base}/audio/transcriptions"
        is_local = any(h in base for h in ("localhost", "127.0.0.1"))
        if not self.stt_api_key and not is_local:
            return None, ""

        chosen_model = model or "gpt-4o-mini-transcribe"
        headers = {}
        if self.stt_api_key:
            headers["Authorization"] = f"Bearer {self.stt_api_key}"

        try:
            logger.info(f"Sending STT request to OpenAI-compatible endpoint ({chosen_model})...")
            resp = requests.post(
                endpoint,
                headers=headers,
                files={"file": (filename, audio_bytes, mime_type)},
                data={"model": chosen_model},
                timeout=20,
            )
            if resp.status_code == 200:
                text = (resp.json().get("text") or "").strip()
                if text:
                    return text, chosen_model
            else:
                logger.error(f"OpenAI-compatible STT returned {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            logger.error(f"OpenAI-compatible STT error: {e}")
        return None, ""

    def _transcribe_gemini(
        self,
        audio_bytes: bytes,
        mime_type: str,
        model: Optional[str] = None,
    ) -> Tuple[Optional[str], str]:
        if not self.gemini_api_key:
            return None, ""
        chosen_model = model or "gemini-2.5-flash"
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.gemini_api_key)
            logger.info(f"Transcribing audio via Gemini ({chosen_model})...")
            resp = client.models.generate_content(
                model=chosen_model,
                contents=[
                    types.Part.from_text(
                        text="Transcribe the spoken audio accurately in its original language. Return only the transcript text."
                    ),
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                ],
            )
            text = (resp.text or "").strip()
            if text:
                return text, chosen_model
        except Exception as e:
            logger.error(f"Gemini STT error: {e}")
        return None, ""
