import os
import io
import logging
import requests
from typing import Optional
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("MayaTTS")

DEFAULT_DESCRIPTION = os.getenv(
    "MAYA_VOICE_DESCRIPTION", 
    "Friendly and expressive AI assistant voice with clear tone, warm timbre, and natural conversational pacing."
)

class MayaTTS:
    """
    Integration for maya-research/maya1 expressive Text-to-Speech (TTS) model.
    Supports inline emotion tags (<laugh>, <whisper>, <sigh>, <angry>, <gasp>, <cry>)
    and natural language voice character descriptions.
    
    Can operate in Local Inference Mode (via Hugging Face + SNAC codec decoder)
    or Remote Endpoint Mode (via vLLM / HTTP API).
    """
    def __init__(
        self,
        api_url: Optional[str] = None,
        model_id: Optional[str] = None,
        default_description: Optional[str] = None
    ):
        self._explicit_api_url = api_url
        self._explicit_model_id = model_id
        self._explicit_description = default_description
        self._local_model = None
        self._local_tokenizer = None
        self._snac_decoder = None
        self._is_local_loaded = False
        self.refresh_config()

    def refresh_config(self):
        """Reload Maya TTS URL, model ID, and mode from environment."""
        self.api_url = self._explicit_api_url or os.getenv("MAYA_API_URL", "")
        self.model_id = self._explicit_model_id or os.getenv("MAYA_MODEL_ID", "maya-research/maya1")
        self.default_description = self._explicit_description or os.getenv("MAYA_VOICE_DESCRIPTION", DEFAULT_DESCRIPTION)
        self.engine_mode = os.getenv("MAYA_TTS_ENGINE", "auto").lower()

    def is_configured(self) -> bool:
        """Returns True if Maya TTS can be used locally or remotely."""
        if self.api_url and self.api_url.startswith("http"):
            return True
        
        # Local inference is only considered configured if engine_mode is explicitly 'local'
        if self.engine_mode == "local":
            try:
                import torch
                import transformers
                import snac
                return True
            except Exception:
                return False
        return False

    def _load_local_model(self):
        """Lazy load of the local HuggingFace transformers model and SNAC decoder."""
        if self._is_local_loaded:
            return True

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from snac import SNAC

            logger.info(f"Loading local Maya1 TTS model '{self.model_id}'...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

            self._local_tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._local_model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None
            )

            logger.info("Loading SNAC 24kHz audio codec decoder...")
            self._snac_decoder = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
            self._is_local_loaded = True
            logger.info("Maya1 TTS local model loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load local Maya1 TTS model: {e}")
            self._is_local_loaded = False
            return False

    def synthesize(
        self,
        text: str,
        description: Optional[str] = None,
        language: str = "en"
    ) -> Optional[bytes]:
        """
        Synthesizes text to speech using Maya1 model.
        
        Args:
            text: Text to speak (can include emotion tags like <laugh>, <whisper>, <sigh>, etc.)
            description: Voice character description prompt
            language: Target language code
            
        Returns:
            WAV audio bytes or None if synthesis failed.
        """
        if not text or not text.strip():
            return None

        desc = description or self.default_description
        formatted_prompt = f'<description="{desc}"> {text.strip()}'

        # 1. Try Remote API / vLLM Endpoint if configured
        if self.api_url and (self.engine_mode in ["api", "remote", "auto"]):
            try:
                logger.info(f"Synthesizing via Maya TTS API endpoint: {self.api_url}")
                response = requests.post(
                    self.api_url,
                    json={
                        "prompt": formatted_prompt,
                        "model": self.model_id,
                        "text": text,
                        "description": desc
                    },
                    headers={"Content-Type": "application/json"},
                    timeout=15
                )
                if response.status_code == 200 and len(response.content) > 100:
                    return response.content
            except Exception as e:
                logger.warning(f"Maya TTS API request failed: {e}")

        # 2. Try Local Inference if enabled or auto
        if self.engine_mode in ["local", "auto"]:
            try:
                import torch
                import soundfile as sf
                
                if not self._load_local_model():
                    return None

                device = self._local_model.device
                inputs = self._local_tokenizer(formatted_prompt, return_tensors="pt").to(device)
                
                with torch.inference_mode():
                    outputs = self._local_model.generate(
                        **inputs,
                        max_new_tokens=500,
                        do_sample=True,
                        temperature=0.4,
                        top_p=0.9
                    )

                generated_tokens = outputs[0, inputs.input_ids.shape[1]:]
                
                # Decode SNAC tokens to audio waveform
                # (Assuming SNAC tokens structured output from Maya1 model)
                with torch.inference_mode():
                    audio_hat = self._snac_decoder.decode(generated_tokens)
                
                audio_np = audio_hat.squeeze().cpu().numpy()
                buf = io.BytesIO()
                sf.write(buf, audio_np, samplerate=24000, format='WAV')
                return buf.getvalue()

            except Exception as e:
                logger.error(f"Local Maya TTS synthesis error: {e}")

        return None

    def synthesize_to_file(self, text: str, filepath: str, description: Optional[str] = None) -> bool:
        """Synthesize text to audio and save directly to file."""
        audio_bytes = self.synthesize(text, description=description)
        if audio_bytes:
            try:
                with open(filepath, "wb") as f:
                    f.write(audio_bytes)
                return True
            except Exception as e:
                logger.error(f"Failed to write audio file '{filepath}': {e}")
                return False
        return False
