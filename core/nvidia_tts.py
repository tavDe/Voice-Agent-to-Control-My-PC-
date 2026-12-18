import os
import io
import logging
import requests
import asyncio
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("NvidiaTTS")

# Language to Neural TTS Voice Mapping (EdgeTTS / Chatterbox)
LANGUAGE_VOICE_MAP = {
    "hi": "hi-IN-SwaraNeural",
    "hindi": "hi-IN-SwaraNeural",
    "es": "es-ES-ElviraNeural",
    "spanish": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural",
    "french": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "german": "de-DE-KatjaNeural",
    "ja": "ja-JP-NanamiNeural",
    "japanese": "ja-JP-NanamiNeural",
    "mr": "mr-IN-AarohiNeural",
    "marathi": "mr-IN-AarohiNeural",
    "ta": "ta-IN-PallaviNeural",
    "tamil": "ta-IN-PallaviNeural",
    "bn": "bn-IN-TanishaaNeural",
    "bengali": "bn-IN-TanishaaNeural",
    "gu": "gu-IN-DhwaniNeural",
    "gujarati": "gu-IN-DhwaniNeural",
    "ar": "ar-SA-ZariyahNeural",
    "arabic": "ar-SA-ZariyahNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "russian": "ru-RU-SvetlanaNeural",
    "en": "en-US-AriaNeural",
    "english": "en-US-AriaNeural"
}

class NvidiaTTS:
    """
    Multilingual Text-to-Speech (TTS) integration.
    Supports NVIDIA NIM API Chatterbox Multilingual TTS and EdgeTTS neural voices for 99+ languages.
    """
    def __init__(self, api_key: Optional[str] = None, endpoint_url: Optional[str] = None):
        self._explicit_api_key = api_key
        self._explicit_endpoint_url = endpoint_url
        self.refresh_config()

    def refresh_config(self):
        """Reload NVIDIA TTS configuration from environment."""
        self.api_key = self._explicit_api_key or os.getenv("NVIDIA_API_KEY", "")
        self.function_id = os.getenv("NVIDIA_TTS_FUNCTION_ID", "ddacc747-1269-4fab-bfd9-8f593dead106")
        self.endpoint_url = self._explicit_endpoint_url or os.getenv(
            "NVIDIA_TTS_URL",
            f"https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/{self.function_id}"
        )
        self.model_name = os.getenv("NVIDIA_TTS_MODEL", "resembleai/chatterbox-multilingual-tts")

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.startswith("nvapi-"))

    def synthesize(self, text: str, voice: Optional[str] = None, language: str = "en") -> Optional[bytes]:
        """
        Synthesize text to speech audio bytes (WAV/MP3 format).
        Automatically maps detected language (e.g., 'hi' for Hindi) to a matching neural voice.
        """
        if not text or not text.strip():
            return None

        chosen_voice = voice
        if not chosen_voice or chosen_voice in ["default", "en-US-Standard-A", "Zira"]:
            chosen_voice = LANGUAGE_VOICE_MAP.get(language.lower(), "en-US-AriaNeural")

        if self.is_configured():
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "audio/wav",
                "Content-Type": "application/json"
            }

            payload = {
                "text": text,
                "input": text,
                "model": self.model_name,
                "voice": chosen_voice,
                "language": language,
                "encoding": "WAV",
                "sample_rate_hz": 22050
            }

            # Test primary NVCF / NIM endpoints with a short timeout
            endpoints_to_try = [
                self.endpoint_url,
                "https://integrate.api.nvidia.com/v1/audio/speech"
            ]

            for url in endpoints_to_try:
                try:
                    logger.info(f"Synthesizing speech via NVIDIA TTS API for lang [{language}] voice [{chosen_voice}]...")
                    response = requests.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=2.0
                    )

                    if response.status_code == 200 and len(response.content) > 100:
                        logger.info("NVIDIA TTS synthesis successful.")
                        return response.content
                except Exception as e:
                    logger.debug(f"NVIDIA TTS endpoint '{url}' error: {e}")

        # Fallback synthesis using EdgeTTS with neural voice for language
        return self._fallback_synthesize(text, voice=chosen_voice)

    def _fallback_synthesize(self, text: str, voice: str = "en-US-AriaNeural") -> Optional[bytes]:
        """Fallback synthesis using edge-tts with language-specific neural voice."""
        try:
            # pyrefly: ignore [missing-import]
            import edge_tts
            import concurrent.futures
            logger.info(f"Synthesizing speech via edge-tts with neural voice [{voice}]...")
            
            async def _edge_synth():
                communicate = edge_tts.Communicate(text, voice)
                out_bytes = b""
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        out_bytes += chunk["data"]
                return out_bytes

            def _run_in_thread():
                return asyncio.run(_edge_synth())

            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_run_in_thread)
                    audio_bytes = future.result()
            else:
                audio_bytes = _run_in_thread()

            if audio_bytes:
                return audio_bytes
        except Exception as e:
            logger.error(f"EdgeTTS synthesis error: {e}")

        return self._windows_sapi_synthesize(text)

    def _windows_sapi_synthesize(self, text: str) -> Optional[bytes]:
        """Offline Windows SAPI WAV fallback when cloud TTS and edge-tts are unavailable."""
        if os.name != "nt":
            return None
        import base64
        import subprocess
        import tempfile

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            ps_script = (
                "$ProgressPreference = 'SilentlyContinue'\n"
                "Add-Type -AssemblyName System.Speech\n"
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$synth.SetOutputToWaveFile($env:JARVIS_TTS_OUT)\n"
                "$synth.Speak($env:JARVIS_TTS_TEXT)\n"
                "$synth.Dispose()\n"
            )
            encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
            env = os.environ.copy()
            env["JARVIS_TTS_OUT"] = tmp_path
            env["JARVIS_TTS_TEXT"] = text[:2000]

            res = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                env=env,
                capture_output=True,
                timeout=15
            )
            if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 100:
                with open(tmp_path, "rb") as f:
                    return f.read()
        except Exception as e:
            logger.debug(f"Windows SAPI fallback TTS error: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        return None


    def synthesize_to_file(self, text: str, filepath: str, language: str = "en") -> bool:
        """Synthesize text and save to a local audio file."""
        audio_data = self.synthesize(text, language=language)
        if audio_data:
            try:
                with open(filepath, "wb") as f:
                    f.write(audio_data)
                return True
            except Exception as e:
                logger.error(f"Failed to write audio file '{filepath}': {e}")
                return False
        return False
