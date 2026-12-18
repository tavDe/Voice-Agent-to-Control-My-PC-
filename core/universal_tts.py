import io
import os
import wave
import base64
import logging
import requests
from typing import Optional
from dotenv import load_dotenv

from core.maya_tts import MayaTTS
from core.nvidia_tts import NvidiaTTS, LANGUAGE_VOICE_MAP

load_dotenv()
logger = logging.getLogger("UniversalTTS")

TTS_PROVIDER_CATALOG = {
    "maya": {
        "label": "Maya1 Expressive TTS",
        "models": ["maya-research/maya1"],
        "voices": ["default"],
    },
    "nvidia": {
        "label": "NVIDIA Chatterbox / Edge / Offline SAPI",
        "models": ["resembleai/chatterbox-multilingual-tts"],
        "voices": ["en-US-AriaNeural", "hi-IN-SwaraNeural", "es-ES-ElviraNeural"],
    },
    "openai": {
        "label": "OpenAI / OpenAI-Compatible TTS",
        "models": ["gpt-4o-mini-tts", "tts-1-hd", "tts-1", "kokoro"],
        "voices": ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"],
    },
    "elevenlabs": {
        "label": "ElevenLabs TTS",
        "models": ["eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5"],
        "voices": ["JBFqnCBsd6RMkjVDRZzb", "21m00Tcm4TlvDq8ikWAM", "EXAVITQu4vr4xnSDxMaL", "pNInz6obpgDQGcFmaJgB"],
    },
    "gemini": {
        "label": "Google Gemini Native TTS",
        "models": ["gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"],
        "voices": ["Kore", "Puck", "Charon", "Fenrir", "Aoede", "Zephyr"],
    },
    "edge": {
        "label": "Microsoft Edge Neural TTS",
        "models": ["edge-tts-neural"],
        "voices": ["en-US-AriaNeural", "en-GB-SoniaNeural", "hi-IN-SwaraNeural", "es-ES-ElviraNeural"],
    },
    "sapi": {
        "label": "Windows Offline SAPI",
        "models": ["system-speech-sapi"],
        "voices": ["default"],
    },
    "browser": {
        "label": "Browser Web Speech API",
        "models": ["browser-speech-synthesis"],
        "voices": ["browser-default"],
    },
}


class UniversalTTS:
    """
    Universal Text-to-Speech router supporting:
    - maya (Maya1 expressive TTS)
    - nvidia (NVIDIA NIM Chatterbox -> EdgeTTS -> Windows SAPI)
    - openai (OpenAI / OpenAI-compatible /v1/audio/speech: OpenAI, Kokoro-FastAPI, LocalAI, AllTalk)
    - elevenlabs (ElevenLabs REST API)
    - gemini (Google Gemini native audio TTS)
    - edge (Microsoft Edge TTS)
    - sapi (Windows offline System.Speech)
    - browser (Client-side window.speechSynthesis)
    """

    def __init__(self, maya_tts: Optional[MayaTTS] = None, nvidia_tts: Optional[NvidiaTTS] = None):
        self.maya_tts = maya_tts or MayaTTS()
        self.nvidia_tts = nvidia_tts or NvidiaTTS()
        self.refresh_config()

    def refresh_config(self):
        """Reload all TTS provider keys, URLs, models, and voices from environment."""
        self.maya_tts.refresh_config()
        self.nvidia_tts.refresh_config()

        self.tts_model = os.getenv("TTS_MODEL", "").strip()
        self.tts_voice = os.getenv("TTS_VOICE", "").strip()
        self.tts_base_url = (
            os.getenv("TTS_BASE_URL", "").strip()
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        ).rstrip("/")
        self.tts_api_key = (
            os.getenv("TTS_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        self.elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        self.elevenlabs_voice_id = os.getenv("ELEVENLABS_VOICE_ID", "").strip() or "JBFqnCBsd6RMkjVDRZzb"
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()

    def is_provider_configured(self, provider: str) -> bool:
        prov = (provider or "").lower()
        if prov in ("maya", "maya1"):
            return self.maya_tts.is_configured()
        if prov == "nvidia":
            return self.nvidia_tts.is_configured()
        if prov == "openai":
            is_local = any(h in self.tts_base_url for h in ("localhost", "127.0.0.1"))
            return bool(self.tts_api_key or is_local)
        if prov == "elevenlabs":
            return bool(self.elevenlabs_api_key)
        if prov == "gemini":
            return bool(self.gemini_api_key)
        if prov in ("edge", "sapi", "browser"):
            return True
        return False

    def synthesize(
        self,
        text: str,
        provider: str = "maya",
        model: Optional[str] = None,
        voice: Optional[str] = None,
        language: str = "en",
        description: Optional[str] = None,
        allow_fallback: bool = True,
    ) -> Optional[bytes]:
        """Synthesize speech using the requested TTS provider/model with optional fallback."""
        if not text or not text.strip():
            return None

        prov = (provider or "maya").strip().lower()
        if prov == "maya1":
            prov = "maya"

        if prov == "browser":
            return None

        chosen_model = (model or self.tts_model).strip() or None
        chosen_voice = (voice or self.tts_voice).strip() or None

        audio: Optional[bytes] = None
        if prov == "openai":
            audio = self._synthesize_openai(text, model=chosen_model, voice=chosen_voice)
        elif prov == "elevenlabs":
            audio = self._synthesize_elevenlabs(text, model=chosen_model, voice=chosen_voice)
        elif prov == "gemini":
            audio = self._synthesize_gemini(text, model=chosen_model, voice=chosen_voice)
        elif prov == "maya":
            if self.maya_tts.is_configured():
                audio = self.maya_tts.synthesize(text, description=description, language=language)
        elif prov == "edge":
            edge_voice = chosen_voice or LANGUAGE_VOICE_MAP.get(language.lower(), "en-US-AriaNeural")
            audio = self.nvidia_tts._fallback_synthesize(text, voice=edge_voice)
        elif prov == "sapi":
            audio = self.nvidia_tts._windows_sapi_synthesize(text)
        else:
            audio = self.nvidia_tts.synthesize(text, voice=chosen_voice, language=language)

        if audio or not allow_fallback:
            return audio

        # Fallback chain: NVIDIA/Edge/SAPI -> Maya
        if prov != "nvidia":
            audio = self.nvidia_tts.synthesize(text, voice=None, language=language)
        if not audio and prov != "maya" and self.maya_tts.is_configured():
            audio = self.maya_tts.synthesize(text, description=description, language=language)
        return audio

    def _synthesize_openai(
        self,
        text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> Optional[bytes]:
        base = self.tts_base_url or "https://api.openai.com/v1"
        endpoint = base if base.endswith("/audio/speech") else f"{base}/audio/speech"
        is_local = any(h in base for h in ("localhost", "127.0.0.1"))
        if not self.tts_api_key and not is_local:
            logger.warning("OpenAI/Custom TTS API key is not configured.")
            return None

        headers = {"Content-Type": "application/json"}
        if self.tts_api_key:
            headers["Authorization"] = f"Bearer {self.tts_api_key}"

        payload = {
            "model": model or "gpt-4o-mini-tts",
            "input": text.strip(),
            "voice": voice or "alloy",
            "response_format": "mp3",
        }
        try:
            logger.info(f"Synthesizing TTS via OpenAI-compatible endpoint ({payload['model']} / {payload['voice']})...")
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=20)
            if resp.status_code == 200 and len(resp.content) > 100:
                return resp.content
            logger.error(f"OpenAI-compatible TTS returned {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            logger.error(f"OpenAI-compatible TTS error: {e}")
        return None

    def _synthesize_elevenlabs(
        self,
        text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> Optional[bytes]:
        if not self.elevenlabs_api_key:
            logger.warning("ELEVENLABS_API_KEY is not configured.")
            return None

        voice_id = voice or self.elevenlabs_voice_id
        endpoint = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": self.elevenlabs_api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text.strip(),
            "model_id": model or "eleven_multilingual_v2",
        }
        try:
            logger.info(f"Synthesizing TTS via ElevenLabs ({payload['model_id']} / voice={voice_id})...")
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=20)
            if resp.status_code == 200 and len(resp.content) > 100:
                return resp.content
            logger.error(f"ElevenLabs TTS returned {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            logger.error(f"ElevenLabs TTS error: {e}")
        return None

    def _synthesize_gemini(
        self,
        text: str,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> Optional[bytes]:
        if not self.gemini_api_key:
            logger.warning("GEMINI_API_KEY is not configured for Gemini TTS.")
            return None

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.gemini_api_key)
            chosen_model = model or "gemini-2.5-flash-preview-tts"
            chosen_voice = voice or "Kore"
            logger.info(f"Synthesizing TTS via Gemini ({chosen_model} / voice={chosen_voice})...")

            resp = client.models.generate_content(
                model=chosen_model,
                contents=text.strip(),
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=chosen_voice
                            )
                        )
                    ),
                ),
            )
            candidates = getattr(resp, "candidates", None) or []
            for cand in candidates:
                parts = getattr(getattr(cand, "content", None), "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        raw = inline.data
                        if isinstance(raw, str):
                            raw = base64.b64decode(raw)
                        if len(raw) > 4 and raw[:4] == b"RIFF":
                            return raw
                        # Wrap raw 24kHz 16-bit mono PCM into WAV
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(24000)
                            wf.writeframes(raw)
                        return buf.getvalue()
        except Exception as e:
            logger.error(f"Gemini TTS error: {e}")
        return None
