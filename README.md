# 🎙️ Custom Personal AI Agent

An intelligent, multi-modal **Voice-Controlled Custom Personal AI Agent** designed for personal computer automation, real-time system telemetry, image generation, web intelligence, and multilingual voice interaction on Windows.

Powered by a resilient multi-provider LLM brain (**Google Gemini**, **Groq**, **NVIDIA NIM**, **OpenAI / OpenRouter / Custom**, and local **Ollama**), universal Speech-to-Text (**Groq Whisper**, **NVIDIA Parakeet**, **OpenAI / Custom Whisper**, **Google Gemini Audio**, **Browser Web Speech**), and neural Text-to-Speech (**Maya1**, **NVIDIA Chatterbox / Edge TTS**, **OpenAI / Custom**, **ElevenLabs**, **Google Gemini TTS**, **Windows SAPI**, and **Browser Speech**).

---

## 🌟 Key Features

- **🗣️ Universal Multi-Engine Voice Pipeline**:
  - **Speech-to-Text (STT)**: Supports **Groq Whisper** (`whisper-large-v3-turbo`, `whisper-large-v3`), **NVIDIA Parakeet ASR**, **OpenAI / Custom Whisper API** (`gpt-4o-transcribe`, `whisper-1`, or local Faster-Whisper), **Google Gemini Audio STT**, **Browser Web Speech API**, and local `RealtimeSTT`.
  - **Text-to-Speech (TTS)**: Supports **Maya1 Expressive TTS**, **NVIDIA Chatterbox / Edge TTS / Offline Windows SAPI**, **OpenAI / Custom TTS** (`gpt-4o-mini-tts`, `tts-1-hd`, Kokoro-FastAPI), **ElevenLabs TTS** (`eleven_multilingual_v2`, `eleven_flash_v2_5`), **Google Gemini Native TTS** (`gemini-2.5-flash-preview-tts`), and **Browser Web Speech API**.
  - **Live Multilingual Translation**: Detects input language (e.g., English, Hindi, Spanish, French, German, Japanese, Tamil, Bengali, Gujarati) and responds in the matching language and voice.

- **🖥️ Full PC System Automation (Windows)**:
  - **System Telemetry**: Real-time CPU, RAM, Disk usage, battery, and OS status monitoring.
  - **Vision & Screen Capture**: Capture screenshots into `screenshots/` with preview links in the Web HUD.
  - **Image Generation**: Generate images from prompts via Stability AI SDXL-Turbo (`stabilityai/sdxl-turbo`) locally or via Hugging Face Inference Router.
  - **Application & URL Control**: Launch Windows apps via Registry App Paths, Start Menu, and `PATH`, or open URLs.
  - **GUI, Clipboard & Shell Automation**: Mouse click/scroll, typing, hotkeys, clipboard read/write, file operations, PowerShell execution (with destructive-command filter), and Tavily Web Search.

- **🧠 Resilient Agent Brain & Bring-Your-Own-Key (BYOK) UI**:
  - Multi-LLM provider fallback chain: **Gemini $\rightarrow$ Groq $\rightarrow$ NVIDIA NIM $\rightarrow$ OpenAI/Custom $\rightarrow$ Local Ollama**.
  - **In-UI API Keys & Custom Model Modal**: Add, update, or clear API keys, customize your **Assistant Name**, and pick preset or custom LLM/TTS/STT models from the Web HUD without restarting the server.

- **🔐 Per-User Session Chat History Isolation**:
  - Each browser/client gets its own persistent `session_id` (stored in browser `localStorage`) and isolated history file under `data/sessions/<session_id>.json`.
  - Chat transcripts, agent responses, tool execution logs, and history clears are routed strictly to the active session so different users never see each other's chat history.

- **🖥️ Glassmorphic Web HUD**:
  - Dark-mode HUD (`http://localhost:8000`) with audio waveform visualizer, server clip recorder, active model badges, real-time telemetry cards, and execution logs.

---

## 🏗️ Architecture

The application separates client interfaces, session-scoped FastAPI transport, universal audio routing, multi-provider LLM orchestration, and local Windows automation tools:

```mermaid
flowchart TD
    subgraph Client ["Client Interfaces"]
        WEB["🌐 Web HUD (HTML/CSS/JS + localStorage session_id)"]
        CLI["💻 Standalone CLI (main.py --cli + VoiceEngine)"]
    end

    subgraph Server ["FastAPI Server (server.py on 127.0.0.1)"]
        WS["⚡ Session-Scoped WebSocket (/ws/voice)"]
        REST["🔌 REST API (/api/chat, /api/config, /api/history, /api/stt, /api/tts, /api/generate-image)"]
        TEL["📊 Telemetry Loop (2.5s broadcast)"]
        SESS["🗂️ SessionHistoryManager (data/sessions/)"]
        STATIC["📦 Static Mounts (/, /screenshots, /generated_images)"]
    end

    subgraph Brain ["Core Agent Brain (core/agent_brain.py)"]
        AB["🧠 AgentBrain (Dynamic System Prompt + Language Detection)"]
        LLM["5-Tier Fallback: Gemini → Groq → NVIDIA NIM → OpenAI/Custom → Ollama"]
    end

    subgraph Audio ["Universal Audio Routers"]
        STT["🎙️ UniversalSTT (Groq / NVIDIA / OpenAI / Gemini / Web Speech)"]
        TTS["🔊 UniversalTTS (Maya1 / NVIDIA / OpenAI / ElevenLabs / Gemini / Edge / SAPI / Browser)"]
    end

    subgraph Tools ["System Control & Generative Tools"]
        SYS["💻 SystemTelemetry, Volume & Media (core/system_tools.py)"]
        GUI["🖱️ GUI Automation, Web Actions & App Launcher"]
        SCR["📸 Screenshots & 🎨 SDXL-Turbo (core/image_generator.py)"]
        WEB_SRCH["🔍 Web Search (Tavily) & 📁 File/Clipboard Ops"]
    end

    WEB <-->|"session_id WebSocket"| WS
    WEB <-->|"X-Session-Id / REST"| REST
    CLI <-->|"Local Audio/Text"| AB
    TEL -->|"System Metrics"| WS
    WS <-->|"Audio Bytes"| STT
    REST <-->|"Audio Bytes"| STT
    WS <-->|"Per-User History"| SESS
    REST <-->|"Per-User History"| SESS
    WS --> AB
    REST --> AB
    AB -->|"Fallback Chain"| LLM
    AB -->|"Tool Calls"| Tools
    AB -->|"Spoken Text + Lang"| TTS
    TTS -->|"Audio Stream"| WS
    TTS -->|"Audio Stream"| REST
```

### Request & Data Flow

1. **Session Isolation**: On first load, the Web HUD creates a browser-scoped `session_id` in `localStorage` and sends it on `/ws/voice?session_id=...` and REST headers (`X-Session-Id`). `SessionHistoryManager` persists each user's sliding-window turns separately under `data/sessions/<session_id>.json`, and `ConnectionManager.send_to_session` ensures transcripts, tool outputs, and responses are never broadcast to other sessions.
2. **Voice / Text Processing**: Audio clips are transcribed by `UniversalSTT` (or Browser Web Speech), passed with only that session's history into `AgentBrain.process_query`, which executes any requested tools (`SystemTools` / `SDXLTurboGenerator`), detects the response language, and synthesizes speech via `UniversalTTS`.
3. **Configuration & Telemetry**: `POST /api/config` updates runtime provider/model settings and masked API keys (optionally persisting to local `.env`), while a background loop streams host CPU/RAM/disk/battery telemetry to connected HUD clients.

---

## 📁 Repository Structure

```text
.
├── main.py                              # Entry point (Web HUD server or --cli mode)
├── server.py                            # FastAPI backend, REST API & session-scoped WebSockets
├── core/                                # Core AI, Audio & System Modules
│   ├── agent_brain.py                   # Multi-provider LLM orchestration, fallbacks & SessionHistoryManager
│   ├── system_tools.py                  # Windows telemetry, apps, shell, GUI, files, clipboard & Tavily
│   ├── image_generator.py               # SDXL-Turbo image generation (local Diffusers or HF Router)
│   ├── universal_stt.py                 # Unified STT router across cloud & OpenAI-compatible APIs
│   ├── universal_tts.py                 # Unified TTS router across cloud, local & browser voices
│   ├── groq_stt.py                      # Groq Whisper STT integration
│   ├── nvidia_stt.py                    # NVIDIA Riva Parakeet STT integration
│   ├── nvidia_tts.py                    # NVIDIA Chatterbox / Edge / Windows SAPI TTS integration
│   ├── maya_tts.py                      # Maya1 expressive TTS integration
│   └── voice_engine.py                  # Local microphone/speaker loop for CLI mode
├── web/                                 # Web HUD Frontend
│   ├── index.html                       # Dark-mode HUD & API Keys/Models modal
│   ├── style.css                        # Glassmorphic styling & animations
│   └── app.js                           # Session-scoped WebSocket client, voice & UI logic
├── tests/                               # Automated pytest suite
│   ├── test_audio_model_selection.py
│   ├── test_config_and_brain.py
│   ├── test_conversation_history.py
│   ├── test_maya_tts.py
│   ├── test_nvidia_stt_tts.py
│   └── test_system_tools.py
├── .env.example                         # Environment variable template
├── .gitignore                           # Ignores .env, data/, screenshots, generated_images, venvs
├── pytest.ini                           # Pytest configuration
├── requirements.txt                     # Python dependencies
└── LICENSE                              # MIT License
```

---

## 🚀 Quick Start

### 1. Prerequisites

- **OS**: Windows 10 / 11 recommended (required for full Windows Registry app launching, PowerShell automation, volume/media keys, and SAPI TTS).
- **Python**: 3.10+ (Python 3.11 / 3.12 / 3.14).
- **Git**: Installed on your system.

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/tavDe/Voice-Agent-to-Control-My-PC-.git
cd Voice-Agent-to-Control-My-PC-

# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration

Copy `.env.example` to `.env` and fill in the API keys for the providers you plan to use (or leave them blank and configure them inside the Web HUD via **⚙️ API Keys & Models**):

```powershell
Copy-Item .env.example .env
```

Example minimal `.env`:

```env
BOT_NAME=Personal AI
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
NVIDIA_API_KEY=
OPENAI_API_KEY=
TAVILY_API_KEY=
HF_TOKEN=

DEFAULT_LLM_PROVIDER=gemini
DEFAULT_LLM_MODEL=gemini-3.5-flash-lite
DEFAULT_TTS_MODEL=maya
DEFAULT_STT_MODEL=groq
```

---

## 💻 Running the Application

### Mode 1: Web HUD Interface (Recommended)

```bash
python main.py
```

By default, the server binds to `127.0.0.1:8000` and opens `http://localhost:8000` in your default browser.

- Optional flags: `python main.py --port 8080 --host 127.0.0.1`
- Click **⚙️ API Keys & Models** in the top bar to set your **Custom Bot Name**, configure API keys, choose LLM/TTS/STT models, or point to OpenAI-compatible endpoints (OpenRouter, vLLM, LM Studio, Kokoro-FastAPI, Faster-Whisper).
- Use the **Microphone** button (Browser Web Speech) or **Record Clip** (Server STT), or type commands directly.
- Each browser profile keeps its own isolated chat history (`Clear Memory` only clears your current session).

### Mode 2: Standalone Terminal CLI

```bash
python main.py --cli
```

Interactively issue voice or text commands from your terminal (`/clear` resets CLI conversation memory).

---

## 🛠️ Available System Tools

| Tool Category | Tool Name | Description |
| :--- | :--- | :--- |
| **System Status** | `get_system_status` | CPU %, RAM usage, Disk space, Battery, and OS version |
| **Applications & URLs** | `open_app_or_url` | Launches Windows apps (Registry, Start Menu, `PATH`) or opens URLs |
| **Shell Commands** | `execute_shell_command` | Runs PowerShell commands (with basic destructive-command filter) |
| **Volume & Media** | `control_volume` / `media_control` | System volume (`mute`, `unmute`, `up`, `down`) and media keys |
| **Vision** | `take_screenshot` | Captures screen image to `screenshots/` |
| **Image Generation** | `generate_image` | Generates images using SDXL-Turbo (`stabilityai/sdxl-turbo`) |
| **File System** | `file_operations` | Reads, writes, appends, checks existence, or lists directories |
| **Clipboard** | `get_clipboard_text` / `set_clipboard_text` | Reads or writes text to the Windows clipboard |
| **GUI & Web Automation** | `gui_action` / `web_action` | Mouse click, typing, hotkeys, scrolling, and browser search |
| **Web Intelligence** | `web_search_tavily` | Real-time web search via Tavily API |

---

## 🔒 Security & Privacy Notes

- **Never Commit Secrets or Runtime Artifacts**: `.env`, `data/`, `screenshots/*.png`, and `generated_images/*.png` are ignored in `.gitignore`. Keep your API keys out of version control.
- **Local-First Binding & CORS**: `main.py` binds to `127.0.0.1` by default and `server.py` restricts CORS to `localhost` / `127.0.0.1` (override with `--host` / `HOST` or `ALLOWED_ORIGINS` only on trusted networks).
- **Host Control Caution**: Because the agent can run PowerShell commands, file operations, and GUI actions on the host machine, never expose this server to the public internet without adding authentication and network isolation.
- **Per-User History Isolation**: Web HUD chat history is keyed per browser `session_id` in `data/sessions/` and is not shared across different users or unauthenticated `/api/history` requests.

---

## 🧪 Running Tests

Run the full automated test suite with `pytest`:

```bash
pytest
```

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

## 👨‍💻 Author

Developed by **Abhishek (tavDe)** — [GitHub Profile](https://github.com/tavDe)
