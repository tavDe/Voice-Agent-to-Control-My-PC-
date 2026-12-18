import os
import io
import time
import re
import logging
from typing import Dict, Any, Optional
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("SDXLTurboGenerator")

DEFAULT_MODEL_ID = "stabilityai/sdxl-turbo"

class SDXLTurboGenerator:
    """
    Text-to-Image generator using Stability AI's SDXL-Turbo (stabilityai/sdxl-turbo).
    Supports:
    1. Local PyTorch + Diffusers pipeline (CUDA GPU or CPU)
    2. Hugging Face Inference API / Serverless Router (via HF_TOKEN)
    """

    def __init__(self, output_dir: str = "generated_images", model_id: str = DEFAULT_MODEL_ID):
        self.model_id = model_id
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self._pipe = None
        self._device = None
        self.refresh_config()

    def refresh_config(self):
        """Reload Hugging Face token and mode from environment."""
        self.hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HUGGING_FACE_HUB_TOKEN") or ""
        self.mode = os.getenv("SDXL_TURBO_MODE", "auto").lower()

    def _sanitize_filename(self, text: str, max_len: int = 30) -> str:
        """Create a safe filename slug from prompt."""
        slug = re.sub(r'[^a-zA-Z0-9_\- ]', '', text).strip().replace(' ', '_')
        return slug[:max_len] if slug else "image"

    def _load_local_pipeline(self):
        """Lazy loader for local Diffusers pipeline."""
        if self._pipe is not None:
            return self._pipe

        try:
            import torch
            from diffusers import AutoPipelineForText2Image

            logger.info(f"Loading local SDXL-Turbo pipeline from '{self.model_id}'...")
            if torch.cuda.is_available():
                self._device = "cuda"
                self._pipe = AutoPipelineForText2Image.from_pretrained(
                    self.model_id,
                    torch_dtype=torch.float16,
                    variant="fp16"
                ).to("cuda")
            else:
                self._device = "cpu"
                self._pipe = AutoPipelineForText2Image.from_pretrained(
                    self.model_id,
                    torch_dtype=torch.float32
                ).to("cpu")

            logger.info(f"Local SDXL-Turbo loaded successfully on device '{self._device}'.")
            return self._pipe
        except Exception as e:
            logger.error(f"Failed to load local SDXL-Turbo pipeline: {e}")
            raise

    def generate_via_api(self, prompt: str, num_inference_steps: int = 1, guidance_scale: float = 0.0, width: int = 512, height: int = 512, seed: Optional[int] = None) -> Image.Image:
        """Generate image via Hugging Face Inference API / Serverless Router."""
        import requests

        if not self.hf_token:
            raise ValueError("HF_TOKEN or HUGGINGFACE_API_KEY is required for Hugging Face API mode. Add HF_TOKEN to your .env file.")

        headers = {
            "Authorization": f"Bearer {self.hf_token}",
            "Content-Type": "application/json"
        }

        # Hugging Face Router endpoint
        endpoint = f"https://router.huggingface.co/hf-inference/models/{self.model_id}"

        payload = {
            "inputs": prompt,
            "parameters": {
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "width": width,
                "height": height
            }
        }
        if seed is not None:
            payload["parameters"]["seed"] = seed

        logger.info(f"Sending request to Hugging Face Inference Router for '{self.model_id}'...")
        response = requests.post(endpoint, headers=headers, json=payload, timeout=60)

        if response.status_code == 200 and "image" in response.headers.get("content-type", ""):
            return Image.open(io.BytesIO(response.content))
        else:
            # Fallback to InferenceClient if router returns non-image
            try:
                from huggingface_hub import InferenceClient
                client = InferenceClient(api_key=self.hf_token)
                img = client.text_to_image(prompt, model=self.model_id)
                if isinstance(img, Image.Image):
                    return img
            except Exception as client_err:
                logger.warning(f"InferenceClient fallback also failed: {client_err}")

            error_msg = f"Hugging Face API returned status {response.status_code}: {response.text[:300]}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

    def generate_via_local(self, prompt: str, num_inference_steps: int = 1, guidance_scale: float = 0.0, width: int = 512, height: int = 512, seed: Optional[int] = None) -> Image.Image:
        """Generate image via local Diffusers pipeline."""
        import torch

        pipe = self._load_local_pipeline()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self._device).manual_seed(seed)

        result = pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator
        )
        return result.images[0]

    def generate(
        self,
        prompt: str,
        num_inference_steps: int = 1,
        guidance_scale: float = 0.0,
        width: int = 512,
        height: int = 512,
        seed: Optional[int] = None,
        filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate an image from text prompt using SDXL Turbo and save to disk.
        """
        if not prompt or not prompt.strip():
            return {"status": "error", "message": "No prompt provided for image generation."}

        clean_prompt = prompt.strip()
        start_time = time.time()
        img: Optional[Image.Image] = None
        method_used = ""

        # Determine generation method
        if self.mode == "api":
            img = self.generate_via_api(clean_prompt, num_inference_steps, guidance_scale, width, height, seed)
            method_used = f"Hugging Face API ({self.model_id})"
        elif self.mode == "local":
            img = self.generate_via_local(clean_prompt, num_inference_steps, guidance_scale, width, height, seed)
            method_used = f"Local Diffusers ({self._device})"
        else: # 'auto'
            # Try API if token is set, else local pipeline
            if self.hf_token:
                try:
                    img = self.generate_via_api(clean_prompt, num_inference_steps, guidance_scale, width, height, seed)
                    method_used = f"Hugging Face API ({self.model_id})"
                except Exception as api_err:
                    logger.warning(f"API generation failed ({api_err}), falling back to local diffusers pipeline...")
                    img = self.generate_via_local(clean_prompt, num_inference_steps, guidance_scale, width, height, seed)
                    method_used = f"Local Diffusers fallback ({self._device})"
            else:
                img = self.generate_via_local(clean_prompt, num_inference_steps, guidance_scale, width, height, seed)
                method_used = f"Local Diffusers ({self._device})"

        if img is None:
            return {"status": "error", "message": "Failed to generate image."}

        # Prepare save path
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        if not filename:
            slug = self._sanitize_filename(clean_prompt)
            filename = f"sdxl_turbo_{timestamp_str}_{slug}.png"
        elif not filename.endswith(".png"):
            filename = f"{filename}.png"

        save_path = os.path.join(self.output_dir, filename)
        img.save(save_path, "PNG")
        elapsed = round(time.time() - start_time, 2)

        logger.info(f"Image saved to '{save_path}' in {elapsed}s using {method_used}")

        return {
            "status": "success",
            "model": self.model_id,
            "prompt": clean_prompt,
            "filepath": save_path,
            "filename": filename,
            "url": f"/generated_images/{filename}",
            "dimensions": [img.width, img.height],
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generation_time_secs": elapsed,
            "method": method_used,
            "message": f"Successfully generated image '{filename}' in {elapsed}s using SDXL-Turbo ({self.model_id})."
        }
