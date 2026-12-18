import os
import io
import wave
import logging
import base64
import requests
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("NvidiaSTT")

class NvidiaSTT:
    """
    NVIDIA Speech-to-Text (STT) integration using Parakeet CTC 0.6B ASR.
    Supports NVIDIA NVCF / NIM endpoints and Riva clients.
    Model: nvidia/parakeet-ctc-0_6b-asr
    """
    def __init__(
        self,
        api_key: Optional[str] = None,
        function_id: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        self._explicit_api_key = api_key
        self._explicit_function_id = function_id
        self._explicit_model_name = model_name
        self.refresh_config()

    def refresh_config(self):
        """Reload NVIDIA STT configuration from environment."""
        self.api_key = self._explicit_api_key or os.getenv("NVIDIA_API_KEY", "")
        self.function_id = self._explicit_function_id or os.getenv(
            "NVIDIA_STT_FUNCTION_ID",
            "d8dd4e9b-fbf5-4fb0-9dba-8cf436c8d965"
        )
        self.model_name = self._explicit_model_name or os.getenv(
            "NVIDIA_STT_MODEL",
            "nvidia/parakeet-ctc-0_6b-asr"
        )
        self.endpoint_url = f"https://api.nvcf.nvidia.com/v2/nvcf/pexec/functions/{self.function_id}"

    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.startswith("nvapi-"))

    def transcribe_bytes(self, audio_bytes: bytes, sample_rate_hz: int = 16000) -> Optional[str]:
        """
        Transcribe WAV/audio raw bytes using NVIDIA Parakeet CTC 0.6B ASR.
        """
        if not self.is_configured():
            logger.warning("NVIDIA_API_KEY is not configured or invalid.")
            return None

        # Prepare headers
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json"
        }

        # Try NVCF REST execution first
        try:
            b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
            payload = {
                "audio": b64_audio,
                "encoding": "WAV",
                "sample_rate_hz": sample_rate_hz,
                "language_code": "en-US",
                "model": self.model_name
            }

            logger.info(f"Sending STT transcription request to NVIDIA Parakeet ({self.model_name})...")
            response = requests.post(
                self.endpoint_url,
                json=payload,
                headers=headers,
                timeout=12
            )

            if response.status_code == 200:
                res_data = response.json()
                transcript = (
                    res_data.get("transcript") or 
                    res_data.get("text") or 
                    (res_data.get("results", [{}])[0].get("alternatives", [{}])[0].get("transcript"))
                )
                if transcript:
                    logger.info(f"NVIDIA STT Transcribed successfully: '{transcript}'")
                    return transcript.strip()
            
            # If REST returns non-200 or no transcript, check alternative multipart format
            files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
            resp_multi = requests.post(
                "https://integrate.api.nvidia.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files=files,
                data={"model": self.model_name},
                timeout=12
            )
            if resp_multi.status_code == 200:
                text = resp_multi.json().get("text", "")
                if text:
                    return text.strip()

        except Exception as e:
            logger.error(f"Error calling NVIDIA STT API: {e}")

        # Try gRPC via riva.client if available
        try:
            import riva.client
            auth = riva.client.Auth(
                uri="grpc.nvcf.nvidia.com:443",
                use_ssl=True,
                metadata_args=[
                    ["function-id", self.function_id],
                    ["authorization", f"Bearer {self.api_key}"]
                ]
            )
            asr_service = riva.client.ASRService(auth)
            config = riva.client.RecognitionConfig(
                language_code="en-US",
                sample_rate_hertz=sample_rate_hz
            )
            riva_resp = asr_service.offline_recognize(audio_bytes, config)
            if riva_resp.results:
                transcript = riva_resp.results[0].alternatives[0].transcript
                if transcript:
                    return transcript.strip()
        except Exception as e:
            logger.debug(f"gRPC Riva client fallback error: {e}")

        return None

    def transcribe_file(self, filepath: str) -> Optional[str]:
        """Transcribe an audio file from local disk path."""
        if not os.path.exists(filepath):
            logger.error(f"Audio file not found: {filepath}")
            return None

        try:
            with open(filepath, "rb") as f:
                audio_bytes = f.read()
            return self.transcribe_bytes(audio_bytes)
        except Exception as e:
            logger.error(f"Error reading file '{filepath}' for STT: {e}")
            return None
