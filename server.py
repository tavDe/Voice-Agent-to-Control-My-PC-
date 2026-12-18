import os
import json
import time
import uuid
import base64
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Set, Optional
from dotenv import load_dotenv, set_key, unset_key
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.agent_brain import AgentBrain, SessionHistoryManager
from core.system_tools import SystemTools
from core.groq_stt import GroqSTT
from core.nvidia_stt import NvidiaSTT
from core.nvidia_tts import NvidiaTTS
from core.maya_tts import MayaTTS
from core.universal_tts import UniversalTTS, TTS_PROVIDER_CATALOG
from core.universal_stt import UniversalSTT, STT_PROVIDER_CATALOG

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VoiceBotServer")

ENV_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
MANAGED_API_KEYS = [
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "ELEVENLABS_API_KEY",
    "TTS_API_KEY",
    "STT_API_KEY",
    "TAVILY_API_KEY",
    "HF_TOKEN",
]

LLM_PROVIDER_CATALOG = {
    "gemini": {
        "label": "Google Gemini",
        "models": ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
    },
    "groq": {
        "label": "Groq",
        "models": ["groq/compound", "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"],
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "models": [
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "thinkingmachines/inkling",
        ],
    },
    "openai": {
        "label": "OpenAI / OpenRouter / Custom Compatible",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "anthropic/claude-3.5-sonnet",
            "deepseek/deepseek-chat",
        ],
    },
    "ollama": {
        "label": "Ollama (Local)",
        "models": ["gemma3:4b", "llama3.2", "qwen2.5:7b", "mistral"],
    },
}

# Initialize Agent Brain (no shared global history file for Web HUD), System Tools, STT & TTS
brain = AgentBrain(
    provider=os.getenv("DEFAULT_LLM_PROVIDER", "gemini"),
    model_name=os.getenv("DEFAULT_LLM_MODEL") or None,
    history_file=None,
)
session_history = SessionHistoryManager(
    sessions_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sessions"),
    max_history_messages=brain.max_history_messages,
)
system_tools = brain.system_tools
groq_stt = GroqSTT()
nvidia_stt = NvidiaSTT()
nvidia_tts = NvidiaTTS()
maya_tts = MayaTTS()
universal_tts = UniversalTTS(maya_tts=maya_tts, nvidia_tts=nvidia_tts)
universal_stt = UniversalSTT(groq_stt=groq_stt, nvidia_stt=nvidia_stt)


# Track active models and last prompt
current_tts_model = os.getenv("DEFAULT_TTS_MODEL", "maya").lower()
current_tts_model_name = os.getenv("TTS_MODEL", "").strip()
current_tts_voice = os.getenv("TTS_VOICE", "").strip()
current_stt_model = os.getenv("DEFAULT_STT_MODEL", "groq").lower()
current_stt_model_name = os.getenv("STT_MODEL", "").strip()
last_server_prompt = ""
last_server_prompt_time = 0.0


def _mask_secret(value: str) -> str:
    """Return a masked representation of an API key without exposing the secret."""
    if not value:
        return ""
    if len(value) <= 8:
        return "•" * len(value)
    return f"{value[:4]}{'•' * 6}{value[-4:]}"


def _refresh_all_services():
    """Reload environment configuration across all AI/STT/TTS/Tool services."""
    brain.refresh_config()
    universal_stt.refresh_config()
    universal_tts.refresh_config()
    if system_tools is not brain.system_tools:
        system_tools.refresh_config()


def _persist_env_updates(updates: Dict[str, Optional[str]], removals: List[str]):
    """Persist runtime configuration updates to the local .env file."""
    if not os.path.exists(ENV_FILE_PATH):
        with open(ENV_FILE_PATH, "w", encoding="utf-8") as f:
            f.write("# Custom Personal AI Agent Configuration\n")
    for key in removals:
        try:
            unset_key(ENV_FILE_PATH, key)
        except Exception as e:
            logger.warning(f"Could not unset {key} in .env: {e}")
    for key, val in updates.items():
        if val is not None:
            try:
                set_key(ENV_FILE_PATH, key, val)
            except Exception as e:
                logger.warning(f"Could not save {key} to .env: {e}")


# WebSocket Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[WebSocket, str] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[websocket] = session_id
        logger.info(f"New WebSocket client connected (session={session_id[:8]}...). Active: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.pop(websocket, None)
        logger.info(f"WebSocket client disconnected. Active: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections.keys()):
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.error(f"Error broadcasting to client: {e}")

    async def send_to_session(self, session_id: str, message: dict):
        for connection, sid in list(self.active_connections.items()):
            if sid == session_id:
                try:
                    await connection.send_json(message)
                except Exception as e:
                    logger.error(f"Error sending message to session {session_id[:8]}...: {e}")


manager = ConnectionManager()


# Background telemetry task
async def background_telemetry_loop():
    while True:
        try:
            if manager.active_connections:
                status = await asyncio.to_thread(system_tools.get_system_status)
                await manager.broadcast({
                    "type": "system_telemetry",
                    "data": status
                })
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Telemetry error: {e}")
        await asyncio.sleep(2.5)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    telemetry_task = asyncio.create_task(background_telemetry_loop())
    try:
        yield
    finally:
        telemetry_task.cancel()
        try:
            await telemetry_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Voice Bot System Agent", lifespan=lifespan)

# Restrict CORS to local origins by default (override with ALLOWED_ORIGINS env var if needed)
_env_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_env_origins,
    allow_origin_regex=None if _env_origins else r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_ui_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/index.html", "/app.js", "/style.css"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response

# Request Models
class ChatRequest(BaseModel):
    message: str
    provider: Optional[str] = None
    model_name: Optional[str] = None
    session_id: Optional[str] = None


def _resolve_session_id(request: Request, explicit_id: Optional[str] = None) -> Optional[str]:
    """Extract and validate per-user session_id from explicit param, query string, or X-Session-Id header."""
    candidates = [
        explicit_id,
        request.query_params.get("session_id"),
        request.headers.get("x-session-id"),
    ]
    for cand in candidates:
        sid = SessionHistoryManager.sanitize_session_id(cand)
        if sid:
            return sid
    return None

class SettingsRequest(BaseModel):
    provider: Optional[str] = None
    model_name: Optional[str] = None
    tts_model: Optional[str] = None
    tts_model_name: Optional[str] = None
    tts_voice: Optional[str] = None
    stt_model: Optional[str] = None
    stt_model_name: Optional[str] = None

class ConfigUpdateRequest(BaseModel):
    bot_name: Optional[str] = None
    provider: Optional[str] = None
    model_name: Optional[str] = None
    tts_model: Optional[str] = None
    tts_model_name: Optional[str] = None
    tts_voice: Optional[str] = None
    tts_base_url: Optional[str] = None
    stt_model: Optional[str] = None
    stt_model_name: Optional[str] = None
    stt_base_url: Optional[str] = None
    keys: Optional[Dict[str, str]] = None
    clear_keys: Optional[List[str]] = None
    openai_base_url: Optional[str] = None
    maya_api_url: Optional[str] = None
    maya_tts_engine: Optional[str] = None
    persist_env: bool = True

class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = None
    tts_model: Optional[str] = None
    tts_model_name: Optional[str] = None
    language: Optional[str] = "en"
    description: Optional[str] = None

class AudioSTTRequest(BaseModel):
    audio_base64: str
    stt_model: Optional[str] = None
    stt_model_name: Optional[str] = None
    sample_rate: int = 16000

class ImageGenerateRequest(BaseModel):
    prompt: str
    steps: Optional[int] = 1
    guidance_scale: Optional[float] = 0.0
    width: Optional[int] = 512
    height: Optional[int] = 512
    open_image: Optional[bool] = False

def _build_config_snapshot() -> dict:
    """Build non-secret runtime configuration snapshot for UI."""
    keys_status = {}
    for key_name in MANAGED_API_KEYS:
        val = os.getenv(key_name, "").strip()
        keys_status[key_name] = {
            "configured": bool(val),
            "masked": _mask_secret(val)
        }
    return {
        "status": "success",
        "bot_name": brain.bot_name,
        "provider": brain.provider,
        "model": brain.model_name,
        "tts_model": current_tts_model,
        "tts_model_name": current_tts_model_name,
        "tts_voice": current_tts_voice,
        "tts_base_url": os.getenv("TTS_BASE_URL", ""),
        "stt_model": current_stt_model,
        "stt_model_name": current_stt_model_name,
        "stt_base_url": os.getenv("STT_BASE_URL", ""),
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "maya_api_url": os.getenv("MAYA_API_URL", ""),
        "maya_tts_engine": os.getenv("MAYA_TTS_ENGINE", "auto"),
        "keys": keys_status,
        "catalog": {
            "llm": LLM_PROVIDER_CATALOG,
            "tts": TTS_PROVIDER_CATALOG,
            "stt": STT_PROVIDER_CATALOG,
        },
    }

# REST Endpoints
@app.get("/api/system-status")
async def get_status():
    return await asyncio.to_thread(system_tools.get_system_status)

@app.get("/api/config")
async def get_config_endpoint():
    return _build_config_snapshot()

@app.post("/api/config")
async def update_config_endpoint(req: ConfigUpdateRequest):
    global current_tts_model, current_tts_model_name, current_tts_voice
    global current_stt_model, current_stt_model_name
    env_updates: Dict[str, Optional[str]] = {}
    env_removals: List[str] = []

    if req.bot_name is not None:
        cleaned_bot = req.bot_name.strip() or "Personal AI"
        os.environ["BOT_NAME"] = cleaned_bot
        env_updates["BOT_NAME"] = cleaned_bot

    if req.clear_keys:
        for key_name in req.clear_keys:
            if key_name in MANAGED_API_KEYS:
                os.environ.pop(key_name, None)
                env_removals.append(key_name)

    if req.keys:
        for key_name, key_val in req.keys.items():
            if key_name not in MANAGED_API_KEYS:
                continue
            cleaned = (key_val or "").strip()
            if cleaned:
                os.environ[key_name] = cleaned
                env_updates[key_name] = cleaned

    optional_env_fields = {
        "OPENAI_BASE_URL": req.openai_base_url,
        "TTS_BASE_URL": req.tts_base_url,
        "STT_BASE_URL": req.stt_base_url,
        "MAYA_API_URL": req.maya_api_url,
    }
    for env_key, raw_val in optional_env_fields.items():
        if raw_val is not None:
            cleaned_val = raw_val.strip().rstrip("/") if env_key.endswith("_URL") else raw_val.strip()
            if cleaned_val:
                os.environ[env_key] = cleaned_val
                env_updates[env_key] = cleaned_val
            else:
                os.environ.pop(env_key, None)
                env_removals.append(env_key)

    if req.maya_tts_engine is not None and req.maya_tts_engine.strip():
        engine_val = req.maya_tts_engine.strip().lower()
        os.environ["MAYA_TTS_ENGINE"] = engine_val
        env_updates["MAYA_TTS_ENGINE"] = engine_val

    if req.tts_model_name is not None:
        current_tts_model_name = req.tts_model_name.strip()
        if current_tts_model_name:
            os.environ["TTS_MODEL"] = current_tts_model_name
            env_updates["TTS_MODEL"] = current_tts_model_name
        else:
            os.environ.pop("TTS_MODEL", None)
            env_removals.append("TTS_MODEL")

    if req.tts_voice is not None:
        current_tts_voice = req.tts_voice.strip()
        if current_tts_voice:
            os.environ["TTS_VOICE"] = current_tts_voice
            env_updates["TTS_VOICE"] = current_tts_voice
        else:
            os.environ.pop("TTS_VOICE", None)
            env_removals.append("TTS_VOICE")

    if req.stt_model_name is not None:
        current_stt_model_name = req.stt_model_name.strip()
        if current_stt_model_name:
            os.environ["STT_MODEL"] = current_stt_model_name
            env_updates["STT_MODEL"] = current_stt_model_name
        else:
            os.environ.pop("STT_MODEL", None)
            env_removals.append("STT_MODEL")

    _refresh_all_services()

    if req.provider:
        brain.set_provider(req.provider, req.model_name)
        env_updates["DEFAULT_LLM_PROVIDER"] = brain.provider
        env_updates["DEFAULT_LLM_MODEL"] = brain.model_name
    elif req.model_name is not None and req.model_name.strip():
        brain.set_provider(brain.provider, req.model_name.strip())
        env_updates["DEFAULT_LLM_MODEL"] = brain.model_name

    if req.tts_model:
        current_tts_model = req.tts_model.strip().lower()
        env_updates["DEFAULT_TTS_MODEL"] = current_tts_model
    if req.stt_model:
        current_stt_model = req.stt_model.strip().lower()
        env_updates["DEFAULT_STT_MODEL"] = current_stt_model

    if req.persist_env:
        _persist_env_updates(env_updates, env_removals)

    snapshot = _build_config_snapshot()
    await manager.broadcast({
        "type": "config_updated",
        "bot_name": brain.bot_name,
        "provider": brain.provider,
        "model": brain.model_name,
        "tts_model": current_tts_model,
        "tts_model_name": current_tts_model_name,
        "tts_voice": current_tts_voice,
        "stt_model": current_stt_model,
        "stt_model_name": current_stt_model_name,
    })
    return snapshot

@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest, request: Request):
    if req.provider and (req.provider != brain.provider or (req.model_name and req.model_name != brain.model_name)):
        brain.set_provider(req.provider, req.model_name)
    sid = _resolve_session_id(request, req.session_id)
    hist = session_history.get_history(sid) if sid else []
    result = await asyncio.to_thread(brain.process_query, req.message, hist)
    if sid and result.get("text_response", "").strip():
        session_history.append_turn(sid, req.message, result["text_response"])
    return result

@app.post("/api/generate-image")
async def generate_image_endpoint(req: ImageGenerateRequest):
    """
    Generate an image from prompt using SDXL Turbo (stabilityai/sdxl-turbo).
    """
    res = await asyncio.to_thread(
        system_tools.generate_image,
        prompt=req.prompt,
        steps=req.steps or 1,
        guidance_scale=req.guidance_scale or 0.0,
        width=req.width or 512,
        height=req.height or 512,
        open_image=req.open_image or False
    )
    return res

@app.post("/api/settings")
async def settings_endpoint(req: SettingsRequest):
    global current_tts_model, current_tts_model_name, current_tts_voice
    global current_stt_model, current_stt_model_name
    if req.provider:
        brain.set_provider(req.provider, req.model_name)
    elif req.model_name:
        brain.set_provider(brain.provider, req.model_name)
    if req.tts_model:
        current_tts_model = req.tts_model.lower()
    if req.tts_model_name is not None:
        current_tts_model_name = req.tts_model_name.strip()
    if req.tts_voice is not None:
        current_tts_voice = req.tts_voice.strip()
    if req.stt_model:
        current_stt_model = req.stt_model.lower()
    if req.stt_model_name is not None:
        current_stt_model_name = req.stt_model_name.strip()
    return {
        "status": "success",
        "bot_name": brain.bot_name,
        "provider": brain.provider,
        "model": brain.model_name,
        "tts_model": current_tts_model,
        "tts_model_name": current_tts_model_name,
        "tts_voice": current_tts_voice,
        "stt_model": current_stt_model,
        "stt_model_name": current_stt_model_name,
    }

@app.get("/api/history")
async def get_history_endpoint(request: Request, session_id: Optional[str] = None):
    sid = _resolve_session_id(request, session_id)
    return {"status": "success", "history": session_history.get_history(sid) if sid else []}

@app.post("/api/history/clear")
async def clear_history_endpoint(request: Request, session_id: Optional[str] = None):
    sid = _resolve_session_id(request, session_id)
    if sid:
        session_history.clear_history(sid)
    return {"status": "success", "message": "Conversation history cleared."}

# STT & TTS REST Endpoints
@app.post("/api/stt")
async def stt_endpoint(request: Request):
    """
    Speech-to-Text Endpoint supporting Groq Whisper-large-v3-turbo and NVIDIA Parakeet ASR.
    Accepts either multipart/form-data (file upload) or application/json (AudioSTTRequest).
    """
    try:
        audio_bytes = None
        requested_stt = current_stt_model
        requested_stt_model_name = current_stt_model_name
        content_type = request.headers.get("content-type", "").lower()

        if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is not None and hasattr(upload, "read"):
                audio_bytes = await upload.read()
            form_model = form.get("stt_model")
            if isinstance(form_model, str) and form_model.strip():
                requested_stt = form_model.strip().lower()
            form_model_name = form.get("stt_model_name")
            if isinstance(form_model_name, str) and form_model_name.strip():
                requested_stt_model_name = form_model_name.strip()
        else:
            raw_body = await request.body()
            if raw_body:
                try:
                    data = json.loads(raw_body)
                except json.JSONDecodeError:
                    return JSONResponse({"status": "error", "message": "Invalid JSON payload."}, status_code=400)
                if data.get("audio_base64"):
                    audio_bytes = base64.b64decode(data["audio_base64"])
                if data.get("stt_model"):
                    requested_stt = str(data["stt_model"]).lower()
                if data.get("stt_model_name"):
                    requested_stt_model_name = str(data["stt_model_name"]).strip()

        if not audio_bytes:
            return JSONResponse({"status": "error", "message": "No audio file or base64 data provided."}, status_code=400)

        transcript, used_model = await asyncio.to_thread(
            universal_stt.transcribe_bytes,
            audio_bytes,
            provider=requested_stt,
            model=requested_stt_model_name or None,
        )

        if transcript:
            return {"status": "success", "transcript": transcript, "model": used_model}
        else:
            return {"status": "warning", "transcript": "", "message": "Could not transcribe audio via STT engine."}
    except Exception as e:
        logger.error(f"STT endpoint error: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest):
    """
    Universal Text-to-Speech Endpoint supporting Maya1, NVIDIA Chatterbox, OpenAI/Custom,
    ElevenLabs, Gemini Native TTS, Edge TTS, Windows SAPI, and Browser Speech.
    """
    try:
        requested_tts = (req.tts_model or current_tts_model).lower()
        if requested_tts == "browser":
            return Response(status_code=204)

        audio_bytes = await asyncio.to_thread(
            universal_tts.synthesize,
            req.text,
            provider=requested_tts,
            model=(req.tts_model_name or current_tts_model_name or None),
            voice=(req.voice or current_tts_voice or None),
            language=req.language or "en",
            description=req.description,
        )

        if audio_bytes:
            media_type = "audio/mpeg"
            if len(audio_bytes) > 4 and audio_bytes[:4] == b"RIFF":
                media_type = "audio/wav"
            return Response(content=audio_bytes, media_type=media_type)
        else:
            return JSONResponse({"status": "error", "message": "TTS synthesis failed."}, status_code=500)
    except Exception as e:
        logger.error(f"TTS endpoint error: {e}")
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

# WebSocket endpoint
@app.websocket("/ws/voice")
async def websocket_voice_endpoint(websocket: WebSocket):
    global current_tts_model, current_tts_model_name, current_tts_voice
    global current_stt_model, current_stt_model_name
    global last_server_prompt, last_server_prompt_time

    requested_sid = websocket.query_params.get("session_id")
    session_id = SessionHistoryManager.sanitize_session_id(requested_sid) or uuid.uuid4().hex
    await manager.connect(websocket, session_id)
    try:
        # Send initial status with ONLY this session's conversation history
        await websocket.send_json({
            "type": "connection_established",
            "session_id": session_id,
            "bot_name": brain.bot_name,
            "provider": brain.provider,
            "model": brain.model_name,
            "tts_model": current_tts_model,
            "tts_model_name": current_tts_model_name,
            "tts_voice": current_tts_voice,
            "stt_model": current_stt_model,
            "stt_model_name": current_stt_model_name,
            "stt_configured": universal_stt.is_any_configured(),
            "tts_configured": True,
            "conversation_history": session_history.get_history(session_id)
        })

        while True:
            data = await websocket.receive_json()
            try:
                event_type = data.get("type")

                if event_type == "audio_stream" or event_type == "user_audio":
                    # Audio blob in base64 sent over WebSocket
                    b64_data = data.get("audio", "")
                    if b64_data:
                        audio_bytes = base64.b64decode(b64_data)
                        transcript, _ = await asyncio.to_thread(
                            universal_stt.transcribe_bytes,
                            audio_bytes,
                            provider=current_stt_model,
                            model=current_stt_model_name or None,
                        )
                        if transcript:
                            event_type = "user_speech"
                            data["type"] = "user_speech"
                            data["text"] = transcript


                if event_type == "user_speech" or event_type == "text_prompt":
                    prompt_text = data.get("text", "").strip()
                    if not prompt_text:
                        continue

                    now = time.time()
                    if prompt_text.lower() == last_server_prompt.lower() and (now - last_server_prompt_time) < 4.0:
                        logger.warning(f"Ignoring duplicate prompt received within 4s: '{prompt_text}'")
                        continue

                    last_server_prompt = prompt_text
                    last_server_prompt_time = now

                    await manager.send_to_session(session_id, {
                        "type": "user_transcript",
                        "text": prompt_text
                    })

                    await manager.send_to_session(session_id, {"type": "agent_thinking"})

                    # Process in a background thread using ONLY this user's session history
                    user_hist = session_history.get_history(session_id)
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(None, lambda: brain.process_query(prompt_text, history=user_hist))

                    # Broadcast tool calls only to this session
                    for tc in result.get("tool_calls", []):
                        await manager.send_to_session(session_id, {
                            "type": "tool_executed",
                            "tool": tc.get("tool"),
                            "args": tc.get("args"),
                            "result": tc.get("result")
                        })

                    spoken_text = result.get("text_response", "")
                    detected_lang = result.get("detected_language", "en")
                    if spoken_text.strip():
                        session_history.append_turn(session_id, prompt_text, spoken_text)

                    # Generate TTS audio using selected provider/model
                    b64_audio_resp = None
                    if spoken_text:
                        tts_bytes = await asyncio.to_thread(
                            universal_tts.synthesize,
                            spoken_text,
                            provider=current_tts_model,
                            model=current_tts_model_name or None,
                            voice=current_tts_voice or None,
                            language=detected_lang,
                        )
                        if tts_bytes:
                            b64_audio_resp = base64.b64encode(tts_bytes).decode("utf-8")
                            logger.info(f"TTS Audio generated successfully ({len(tts_bytes)} bytes) using [{current_tts_model}]. Sending to Web HUD session...")
                        else:
                            logger.info(f"TTS returned no server audio for [{current_tts_model}]. Client will use browser speech.")

                    # Send final text response & audio only to this user's session
                    await manager.send_to_session(session_id, {
                        "type": "agent_response",
                        "text": spoken_text,
                        "provider": result.get("provider"),
                        "detected_language": detected_lang,
                        "audio": b64_audio_resp,
                        "tts_model": current_tts_model
                    })


                elif event_type == "trigger_tool":
                    tool_name = data.get("tool")
                    tool_args = data.get("args", {})
                    res = await asyncio.to_thread(system_tools.execute_tool, tool_name, tool_args)
                    await manager.send_to_session(session_id, {
                        "type": "tool_executed",
                        "tool": tool_name,
                        "args": tool_args,
                        "result": res
                    })

                elif event_type == "set_provider":
                    provider = data.get("provider", "gemini")
                    model_name = data.get("model_name")
                    brain.set_provider(provider, model_name)
                    await manager.broadcast({
                        "type": "provider_changed",
                        "provider": brain.provider,
                        "model": brain.model_name
                    })

                elif event_type == "set_audio_models":
                    if data.get("tts_model"):
                        current_tts_model = str(data["tts_model"]).lower()
                    if "tts_model_name" in data and data["tts_model_name"] is not None:
                        current_tts_model_name = str(data["tts_model_name"]).strip()
                    if "tts_voice" in data and data["tts_voice"] is not None:
                        current_tts_voice = str(data["tts_voice"]).strip()
                    if data.get("stt_model"):
                        current_stt_model = str(data["stt_model"]).lower()
                    if "stt_model_name" in data and data["stt_model_name"] is not None:
                        current_stt_model_name = str(data["stt_model_name"]).strip()
                    await manager.broadcast({
                        "type": "audio_models_changed",
                        "tts_model": current_tts_model,
                        "tts_model_name": current_tts_model_name,
                        "tts_voice": current_tts_voice,
                        "stt_model": current_stt_model,
                        "stt_model_name": current_stt_model_name,
                    })

                elif event_type == "clear_history":
                    session_history.clear_history(session_id)
                    await manager.send_to_session(session_id, {
                        "type": "history_cleared",
                        "message": "Conversation history cleared."
                    })

            except Exception as inner_e:
                logger.error(f"Error handling WebSocket event '{event_type}': {inner_e}", exc_info=True)
                await manager.send_to_session(session_id, {
                    "type": "agent_response",
                    "text": f"An internal error occurred: {str(inner_e)}",
                    "provider": brain.provider,
                    "audio": None
                })

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)

# Mount generated_images and screenshots directories for static file access
gen_img_dir = os.path.join(os.path.dirname(__file__), "generated_images")
os.makedirs(gen_img_dir, exist_ok=True)
app.mount("/generated_images", StaticFiles(directory=gen_img_dir), name="generated_images")

screenshots_dir = os.path.join(os.path.dirname(__file__), "screenshots")
os.makedirs(screenshots_dir, exist_ok=True)
app.mount("/screenshots", StaticFiles(directory=screenshots_dir), name="screenshots")

# Mount web directory for static HTML dashboard
web_dir = os.path.join(os.path.dirname(__file__), "web")
if os.path.exists(web_dir):
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
