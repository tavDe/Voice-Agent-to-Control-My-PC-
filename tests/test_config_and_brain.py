import os
import sys
import tempfile
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import server
from core.agent_brain import AgentBrain
from core.system_tools import SystemTools
from core.universal_stt import UniversalSTT, detect_audio_format
from core.universal_tts import UniversalTTS


def test_agent_brain_provider_selection():
    hist = os.path.join(tempfile.gettempdir(), "jarvis_test_prov_hist.json")
    brain = AgentBrain(provider="nemotron", history_file=hist)
    assert brain.provider == "nvidia"
    assert brain.model_name == "nvidia/nemotron-3-ultra-550b-a55b"

    brain.set_provider("openai", "custom-model-v1")
    assert brain.provider == "openai"
    assert brain.model_name == "custom-model-v1"

    brain.set_provider("gemini", "gemini-2.5-flash")
    assert brain.provider == "gemini"
    assert brain.model_name == "gemini-2.5-flash"


def test_config_api_masks_keys_and_updates_runtime_model():
    client = TestClient(server.app)
    orig_provider = server.brain.provider
    orig_model = server.brain.model_name
    orig_openai_key = os.environ.get("OPENAI_API_KEY")
    orig_openai_url = os.environ.get("OPENAI_BASE_URL")

    try:
        res = client.post(
            "/api/config",
            json={
                "provider": "openai",
                "model_name": "gpt-4o-mini",
                "openai_base_url": "https://openrouter.ai/api/v1",
                "keys": {"OPENAI_API_KEY": "sk-test-secret-9999"},
                "persist_env": False,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["provider"] == "openai"
        assert data["model"] == "gpt-4o-mini"
        assert data["openai_base_url"] == "https://openrouter.ai/api/v1"
        assert data["keys"]["OPENAI_API_KEY"]["configured"] is True
        assert "sk-test-secret-9999" not in str(data)
        assert data["keys"]["OPENAI_API_KEY"]["masked"].endswith("9999")

        get_res = client.get("/api/config")
        assert get_res.status_code == 200
        assert "sk-test-secret-9999" not in get_res.text
    finally:
        # Restore original environment and server state
        if orig_openai_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = orig_openai_key
        if orig_openai_url is None:
            os.environ.pop("OPENAI_BASE_URL", None)
        else:
            os.environ["OPENAI_BASE_URL"] = orig_openai_url
        server._refresh_all_services()
        server.brain.set_provider(orig_provider, orig_model)


def test_stt_endpoint_accepts_json_and_multipart():
    client = TestClient(server.app)
    res_json = client.post("/api/stt", json={"audio_base64": ""})
    assert res_json.status_code == 400

    res_form = client.post("/api/stt", data={"stt_model": "groq"})
    assert res_form.status_code == 400

    res_multipart = client.post(
        "/api/stt",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"stt_model": "groq"},
    )
    assert res_multipart.status_code == 400


def test_tts_endpoint_returns_audio():
    client = TestClient(server.app)
    res = client.post("/api/tts", json={"text": "System ready.", "tts_model": "nvidia", "language": "en"})
    assert res.status_code == 200
    assert len(res.content) > 100


def test_clipboard_handles_quotes_safely():
    tools = SystemTools()
    with patch("core.system_tools.subprocess.run") as mock_run:
        res = tools.set_clipboard_text("Hello 'world' & \"quotes\"")
        assert res["status"] == "success"
        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["input"] == "Hello 'world' & \"quotes\""


def test_config_catalog_and_audio_model_updates():
    client = TestClient(server.app)
    orig_tts = server.current_tts_model
    orig_tts_name = server.current_tts_model_name
    orig_tts_voice = server.current_tts_voice
    orig_stt = server.current_stt_model
    orig_stt_name = server.current_stt_model_name

    try:
        get_res = client.get("/api/config")
        assert get_res.status_code == 200
        catalog = get_res.json().get("catalog", {})
        assert "openai" in catalog["tts"]
        assert "elevenlabs" in catalog["tts"]
        assert "gemini" in catalog["tts"]
        assert "openai" in catalog["stt"]
        assert "gemini" in catalog["stt"]

        post_res = client.post(
            "/api/config",
            json={
                "tts_model": "openai",
                "tts_model_name": "gpt-4o-mini-tts",
                "tts_voice": "coral",
                "stt_model": "openai",
                "stt_model_name": "gpt-4o-transcribe",
                "persist_env": False,
            },
        )
        assert post_res.status_code == 200
        body = post_res.json()
        assert body["tts_model"] == "openai"
        assert body["tts_model_name"] == "gpt-4o-mini-tts"
        assert body["tts_voice"] == "coral"
        assert body["stt_model"] == "openai"
        assert body["stt_model_name"] == "gpt-4o-transcribe"
    finally:
        server.current_tts_model = orig_tts
        server.current_tts_model_name = orig_tts_name
        server.current_tts_voice = orig_tts_voice
        server.current_stt_model = orig_stt
        server.current_stt_model_name = orig_stt_name
        for k in ("TTS_MODEL", "TTS_VOICE", "STT_MODEL"):
            os.environ.pop(k, None)
        server._refresh_all_services()


def test_universal_tts_openai_elevenlabs_and_browser():
    tts = UniversalTTS()
    assert tts.synthesize("Hello", provider="browser") is None

    mock_resp = MagicMock(status_code=200, content=b"ID3" + b"\x00" * 200)
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test", "ELEVENLABS_API_KEY": "el-test"}, clear=False):
        tts.refresh_config()
        with patch("core.universal_tts.requests.post", return_value=mock_resp) as mock_post:
            audio_oa = tts.synthesize("Hello", provider="openai", model="gpt-4o-mini-tts", voice="nova", allow_fallback=False)
            assert audio_oa and len(audio_oa) > 100
            assert mock_post.call_args[1]["json"]["model"] == "gpt-4o-mini-tts"
            assert mock_post.call_args[1]["json"]["voice"] == "nova"

            audio_el = tts.synthesize("Hello", provider="elevenlabs", model="eleven_multilingual_v2", voice="voice123", allow_fallback=False)
            assert audio_el and len(audio_el) > 100
            assert "voice123" in mock_post.call_args[0][0]


def test_universal_stt_format_detection_and_openai():
    assert detect_audio_format(b"RIFF\x00\x00\x00\x00") == ("audio.wav", "audio/wav")
    assert detect_audio_format(b"\x1a\x45\xdf\xa3\x00\x00") == ("audio.webm", "audio/webm")
    assert detect_audio_format(b"OggS\x00\x00") == ("audio.ogg", "audio/ogg")

    stt = UniversalSTT()
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"text": "open notepad"}
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False):
        stt.refresh_config()
        with patch("core.universal_stt.requests.post", return_value=mock_resp):
            transcript, used = stt.transcribe_bytes(b"RIFF" + b"\x00" * 20, provider="openai", model="gpt-4o-transcribe")
            assert transcript == "open notepad"
            assert used == "gpt-4o-transcribe"


def test_browser_tts_endpoint_returns_204():
    client = TestClient(server.app)
    res = client.post("/api/tts", json={"text": "Hello", "tts_model": "browser"})
    assert res.status_code == 204


def test_bot_name_customization_in_config_and_brain():
    client = TestClient(server.app)
    orig_bot = os.environ.get("BOT_NAME")
    try:
        res = client.post(
            "/api/config",
            json={"bot_name": "FRIDAY", "persist_env": False},
        )
        assert res.status_code == 200
        assert res.json()["bot_name"] == "FRIDAY"
        assert server.brain.bot_name == "FRIDAY"
        assert "You are FRIDAY," in server.brain.system_instruction
    finally:
        if orig_bot is None:
            os.environ.pop("BOT_NAME", None)
        else:
            os.environ["BOT_NAME"] = orig_bot
        server._refresh_all_services()


def test_websocket_handshake_and_audio_models():
    client = TestClient(server.app)
    orig_tts = server.current_tts_model
    orig_tts_name = server.current_tts_model_name
    orig_tts_voice = server.current_tts_voice
    orig_stt = server.current_stt_model
    orig_stt_name = server.current_stt_model_name
    try:
        with client.websocket_connect("/ws/voice") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "connection_established"
            assert "tts_model_name" in hello
            assert "bot_name" in hello

            ws.send_json({
                "type": "set_audio_models",
                "tts_model": "openai",
                "tts_model_name": "gpt-4o-mini-tts",
                "tts_voice": "alloy",
                "stt_model": "groq",
                "stt_model_name": "whisper-large-v3-turbo",
            })
            ack = ws.receive_json()
            assert ack["type"] == "audio_models_changed"
            assert ack["tts_model"] == "openai"
            assert ack["tts_model_name"] == "gpt-4o-mini-tts"
    finally:
        server.current_tts_model = orig_tts
        server.current_tts_model_name = orig_tts_name
        server.current_tts_voice = orig_tts_voice
        server.current_stt_model = orig_stt
        server.current_stt_model_name = orig_stt_name
