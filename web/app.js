// Custom Personal AI Agent Web HUD Client Logic
let socket = null;
let recognition = null;
let isMicActive = true;
let isTtsEnabled = true;
let isSpeaking = false;
let isProcessing = false;
let lastProcessedText = "";
let lastProcessedTime = 0;
let synth = window.speechSynthesis;

let currentBotName = "Personal AI";
const SESSION_STORAGE_KEY = "personal_ai_session_id";

function getOrCreateSessionId() {
    try {
        const existing = localStorage.getItem(SESSION_STORAGE_KEY);
        if (existing && /^[A-Za-z0-9_-]{8,64}$/.test(existing)) {
            return existing;
        }
        const generated = (window.crypto && typeof window.crypto.randomUUID === "function")
            ? window.crypto.randomUUID()
            : `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
        localStorage.setItem(SESSION_STORAGE_KEY, generated);
        return generated;
    } catch (e) {
        return `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
    }
}

const clientSessionId = getOrCreateSessionId();
let activeConfigState = {
    provider: "gemini",
    model: "gemini-3.5-flash-lite",
    tts_model: "maya",
    tts_model_name: "",
    tts_voice: "",
    stt_model: "groq",
    stt_model_name: ""
};

// Canvas Visualizer setup
const canvas = document.getElementById("visualizerCanvas");
const ctx = canvas ? canvas.getContext("2d") : null;
let animFrameId = null;

document.addEventListener("DOMContentLoaded", () => {
    fetchInitialConfig();
    initWebSocket();
    initSpeechRecognition();
    setupCanvas();
    setupEventListeners();
});

async function fetchInitialConfig() {
    try {
        const res = await fetch("/api/config", { cache: "no-store" });
        if (!res.ok) return;
        const cfg = await res.json();
        if (cfg.catalog) modelCatalog = cfg.catalog;
        if (cfg.bot_name) applyBotName(cfg.bot_name);
        updateHeaderSelectionDisplay(cfg);
    } catch (err) {
        console.debug("Initial config fetch skipped:", err);
    }
}

// -------------------------------------------------------------
// 1. WebSocket Communication
// -------------------------------------------------------------
function initWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/voice?session_id=${encodeURIComponent(clientSessionId)}`;
    
    socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        updateStatus("CONNECTED", true);
        appendLog("system", `WebSocket connected to ${currentBotName} Agent Core.`);
    };

    socket.onmessage = (event) => {
        try {
            const msg = JSON.parse(event.data);
            handleIncomingMessage(msg);
        } catch (e) {
            console.error("Error parsing WebSocket message:", e);
        }
    };

    socket.onclose = () => {
        updateStatus("DISCONNECTED", false);
        appendLog("system", "WebSocket disconnected. Reconnecting in 3s...");
        setTimeout(initWebSocket, 3000);
    };

    socket.onerror = (err) => {
        console.error("WebSocket error:", err);
    };
}

function handleIncomingMessage(msg) {
    switch (msg.type) {
        case "system_telemetry":
            updateTelemetry(msg.data);
            break;

        case "user_transcript":
            setVoiceStatus(`User said: "${msg.text}"`);
            appendLog("user", msg.text);
            break;

        case "agent_thinking":
            isProcessing = true;
            stopSpeechRecognition();
            setVoiceStatus(`${currentBotName} is thinking & executing tools...`);
            break;

        case "tool_executed":
            appendToolLog(msg.tool, msg.args, msg.result);
            break;

        case "agent_response":
            setVoiceStatus(`${currentBotName}: "${msg.text}"`);
            appendLog("agent", msg.text);
            if (isTtsEnabled) {
                const lang = msg.detected_language || "en";
                if (msg.audio) {
                    playAudioBase64(msg.audio, msg.text, lang);
                } else {
                    speakText(msg.text, lang);
                }
            } else {
                isProcessing = false;
                restartSpeechRecognitionDelayed(500);
            }
            break;


        case "connection_established":
            applyBotName(msg.bot_name || "Personal AI");
            updateHeaderSelectionDisplay(msg);
            appendLog("system", `Active Brain: ${activeConfigState.provider} (${activeConfigState.model}) | Active TTS: ${activeConfigState.tts_model} | Active STT: ${activeConfigState.stt_model}`);

            if (msg.conversation_history && Array.isArray(msg.conversation_history) && msg.conversation_history.length > 0) {
                appendLog("system", `Loaded ${msg.conversation_history.length} messages from conversation history memory:`);
                msg.conversation_history.forEach(item => {
                    if (item.role === "user") {
                        appendLog("user", item.content);
                    } else if (item.role === "assistant") {
                        appendLog("agent", item.content);
                    }
                });
            }
            break;

        case "config_updated":
            applyBotName(msg.bot_name || currentBotName);
            updateHeaderSelectionDisplay(msg);
            appendLog("system", `Configuration updated -> Bot: ${currentBotName} | Brain: ${activeConfigState.provider} (${activeConfigState.model}) | TTS: ${activeConfigState.tts_model}${activeConfigState.tts_model_name ? ' (' + activeConfigState.tts_model_name + ')' : ''} | STT: ${activeConfigState.stt_model}${activeConfigState.stt_model_name ? ' (' + activeConfigState.stt_model_name + ')' : ''}`);
            break;

        case "history_cleared":
            const logStream = document.getElementById("logStream");
            if (logStream) logStream.innerHTML = "";
            appendLog("system", "Conversation history memory cleared.");
            break;

        case "audio_models_changed":
            updateHeaderSelectionDisplay(msg);
            appendLog("system", `Updated Audio Models -> TTS: ${activeConfigState.tts_model.toUpperCase()}${activeConfigState.tts_model_name ? ' (' + activeConfigState.tts_model_name + ')' : ''}, STT: ${activeConfigState.stt_model.toUpperCase()}${activeConfigState.stt_model_name ? ' (' + activeConfigState.stt_model_name + ')' : ''}`);
            break;

        case "provider_changed":
            updateHeaderSelectionDisplay(msg);
            appendLog("system", `Switched LLM Provider to: ${activeConfigState.provider} (${activeConfigState.model})`);
            break;
    }
}

function applyBotName(name) {
    const clean = (name || "Personal AI").trim() || "Personal AI";
    const prevName = currentBotName;
    currentBotName = clean;
    document.title = `${clean} - Voice AI System Agent`;
    const headerBotName = document.getElementById("headerBotName");
    if (headerBotName) headerBotName.innerText = clean;
    const initWelcome = document.getElementById("initBotWelcome");
    if (initWelcome) initWelcome.innerText = `${clean} Voice Bot Initialized. Standing by for voice or text instructions.`;
    document.querySelectorAll(".agent-entry .timestamp").forEach(ts => {
        if (ts.innerText && prevName && ts.innerText.includes(` ${prevName}:`)) {
            ts.innerText = ts.innerText.replace(` ${prevName}:`, ` ${clean}:`);
        }
    });
}

function updateHeaderSelectionDisplay(cfg) {
    if (!cfg) return;
    if (cfg.provider !== undefined) activeConfigState.provider = cfg.provider || activeConfigState.provider;
    if (cfg.model !== undefined) activeConfigState.model = cfg.model || "";
    if (cfg.tts_model !== undefined) activeConfigState.tts_model = cfg.tts_model || activeConfigState.tts_model;
    if (cfg.tts_model_name !== undefined) activeConfigState.tts_model_name = cfg.tts_model_name || "";
    if (cfg.tts_voice !== undefined) activeConfigState.tts_voice = cfg.tts_voice || "";
    if (cfg.stt_model !== undefined) activeConfigState.stt_model = cfg.stt_model || activeConfigState.stt_model;
    if (cfg.stt_model_name !== undefined) activeConfigState.stt_model_name = cfg.stt_model_name || "";

    const llmEl = document.getElementById("activeLlmDisplay");
    if (llmEl) {
        llmEl.innerText = activeConfigState.model
            ? `${activeConfigState.provider} · ${activeConfigState.model}`
            : activeConfigState.provider;
        llmEl.title = llmEl.innerText;
    }

    const ttsEl = document.getElementById("activeTtsDisplay");
    if (ttsEl) {
        const ttsDetail = activeConfigState.tts_model_name || (modelCatalog.tts?.[activeConfigState.tts_model]?.models?.[0]) || "";
        const voiceSuffix = activeConfigState.tts_voice ? ` (${activeConfigState.tts_voice})` : "";
        ttsEl.innerText = ttsDetail
            ? `${activeConfigState.tts_model} · ${ttsDetail}${voiceSuffix}`
            : `${activeConfigState.tts_model}${voiceSuffix}`;
        ttsEl.title = ttsEl.innerText;
    }

    const sttEl = document.getElementById("activeSttDisplay");
    if (sttEl) {
        const sttDetail = activeConfigState.stt_model_name || (modelCatalog.stt?.[activeConfigState.stt_model]?.models?.[0]) || "";
        sttEl.innerText = sttDetail
            ? `${activeConfigState.stt_model} · ${sttDetail}`
            : activeConfigState.stt_model;
        sttEl.title = sttEl.innerText;
    }
}

function updateStatus(text, isConnected) {
    const statusText = document.getElementById("statusText");
    const statusBadge = document.getElementById("connectionStatus");
    if (statusText) statusText.innerText = text;
    if (statusBadge) {
        statusBadge.style.borderColor = isConnected ? "rgba(0, 245, 212, 0.4)" : "rgba(255, 0, 85, 0.4)";
    }
}

function stopSpeechRecognition() {
    if (recognition) {
        try { recognition.abort(); } catch (e) {}
    }
}

function restartSpeechRecognitionDelayed(delayMs = 500) {
    setTimeout(() => {
        if (isMicActive && !isSpeaking && !isProcessing) {
            try {
                if (recognition) recognition.start();
            } catch (e) {}
        }
    }, delayMs);
}

// -------------------------------------------------------------
// 2. Speech Recognition (Web Speech API & NVIDIA STT)
// -------------------------------------------------------------
function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        setVoiceStatus("Browser Speech Recognition not supported. Use text input box below.");
        return;
    }

    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.lang = "en-US";

    recognition.onresult = (event) => {
        if (!isMicActive || isSpeaking || isProcessing) return;
        const lastIndex = event.results.length - 1;
        const transcript = event.results[lastIndex][0].transcript.trim();
        
        if (transcript) {
            const now = Date.now();
            if (transcript.toLowerCase() === lastProcessedText.toLowerCase() && (now - lastProcessedTime) < 5000) {
                console.warn("Ignoring duplicate speech input to prevent loop:", transcript);
                return;
            }
            lastProcessedText = transcript;
            lastProcessedTime = now;
            console.log("Recognized speech:", transcript);
            sendUserSpeech(transcript);
        }
    };

    recognition.onerror = (event) => {
        console.warn("Speech recognition error:", event.error);
    };

    recognition.onend = () => {
        if (isMicActive && !isSpeaking && !isProcessing) {
            try { recognition.start(); } catch (e) {}
        }
    };

    try {
        recognition.start();
    } catch (e) {
        console.warn("Could not start SpeechRecognition automatically:", e);
    }
}

function sendUserSpeech(text) {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({
            type: "user_speech",
            text: text
        }));
    }
}

function sendPrompt(text) {
    if (!text.trim()) return;
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({
            type: "text_prompt",
            text: text
        }));
    }
}

function triggerQuickTool(toolName, toolArgs) {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({
            type: "trigger_tool",
            tool: toolName,
            args: toolArgs
        }));
    }
}

// -------------------------------------------------------------
// 3. Audio Playback & Speech Synthesis
// -------------------------------------------------------------
let userInteracted = false;
let currentAudioBlobUrl = null;

function unlockAudioContext() {
    userInteracted = true;
    const player = document.getElementById("ttsAudioPlayer");
    if (player && player.paused) {
        // Play silent or brief buffer to unlock audio playback on iOS/Chromium
        player.src = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
        player.play().catch(() => {});
    }
    if (synth && synth.paused) {
        synth.resume();
    }
}

document.addEventListener("click", unlockAudioContext, { once: true });
document.addEventListener("keydown", unlockAudioContext, { once: true });
document.addEventListener("touchstart", unlockAudioContext, { once: true });

function playAudioBase64(b64Audio, fallbackText = "", lang = "en") {
    try {
        isSpeaking = true;
        stopSpeechRecognition();

        const binaryString = window.atob(b64Audio);
        const bytes = new Uint8Array(binaryString.length);
        for (let i = 0; i < binaryString.length; i++) {
            bytes[i] = binaryString.charCodeAt(i);
        }
        
        // Detect WAV vs MP3 from magic bytes (RIFF = 0x52 0x49 0x46 0x46)
        let mimeType = "audio/mpeg";
        if (bytes.length > 4 && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
            mimeType = "audio/wav";
        }

        const blob = new Blob([bytes], { type: mimeType });
        if (currentAudioBlobUrl) {
            URL.revokeObjectURL(currentAudioBlobUrl);
        }
        currentAudioBlobUrl = URL.createObjectURL(blob);

        const player = document.getElementById("ttsAudioPlayer") || new Audio();
        player.src = currentAudioBlobUrl;
        player.volume = 1.0;

        const onFinished = () => {
            isSpeaking = false;
            isProcessing = false;
            restartSpeechRecognitionDelayed(600);
        };

        player.onended = () => {
            console.log("TTS Audio playback finished.");
            onFinished();
        };

        player.onerror = (err) => {
            console.warn("TTS Audio element error during playback:", err);
            if (fallbackText) {
                speakText(fallbackText, lang);
            } else {
                onFinished();
            }
        };

        const playPromise = player.play();
        if (playPromise !== undefined) {
            playPromise.then(() => {
                console.log("TTS Audio playback playing smoothly.");
            }).catch(e => {
                console.warn("Audio autoplay blocked by browser or failed, falling back to Web Speech synth:", e);
                appendLog("system", "⚠️ Browser blocked audio autoplay. Click 'Test Voice 🔊' to enable audio permissions.");
                if (fallbackText) {
                    speakText(fallbackText, lang);
                } else {
                    onFinished();
                }
            });
        }
    } catch (e) {
        console.error("Error playing audio response:", e);
        if (fallbackText) {
            speakText(fallbackText, lang);
        } else {
            isSpeaking = false;
            isProcessing = false;
            restartSpeechRecognitionDelayed(600);
        }
    }
}

function speakText(text, lang = "en") {
    if (!synth) {
        isSpeaking = false;
        isProcessing = false;
        restartSpeechRecognitionDelayed(600);
        return;
    }
    
    isSpeaking = true;
    stopSpeechRecognition();
    
    try {
        if (synth.paused) {
            synth.resume();
        }
        synth.cancel();
    } catch (e) {}

    const utterance = new SpeechSynthesisUtterance(text);
    
    const langMap = {
        "hi": "hi-IN",
        "es": "es-ES",
        "fr": "fr-FR",
        "de": "de-DE",
        "ja": "ja-JP",
        "mr": "mr-IN",
        "ta": "ta-IN",
        "bn": "bn-IN",
        "gu": "gu-IN",
        "ar": "ar-SA",
        "ru": "ru-RU",
        "en": "en-US"
    };
    utterance.lang = langMap[lang.toLowerCase()] || "en-US";
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    utterance.volume = 1.0;

    const finishHandler = () => {
        isSpeaking = false;
        isProcessing = false;
        restartSpeechRecognitionDelayed(600);
    };

    utterance.onend = finishHandler;
    utterance.onerror = (err) => {
        console.warn("SpeechSynthesis error:", err);
        finishHandler();
    };

    synth.speak(utterance);
}


// -------------------------------------------------------------
// 4. Telemetry Updates
// -------------------------------------------------------------
function updateTelemetry(data) {
    if (!data || data.status === "error") return;

    // CPU
    const cpuVal = document.getElementById("cpuValue");
    const cpuBar = document.getElementById("cpuBar");
    if (cpuVal) cpuVal.innerText = `${data.cpu_usage_percent}%`;
    if (cpuBar) cpuBar.style.width = `${data.cpu_usage_percent}%`;

    // RAM
    if (data.ram) {
        const ramVal = document.getElementById("ramValue");
        const ramBar = document.getElementById("ramBar");
        if (ramVal) ramVal.innerText = `${data.ram.used_gb} / ${data.ram.total_gb} GB (${data.ram.percent}%)`;
        if (ramBar) ramBar.style.width = `${data.ram.percent}%`;
    }

    // Disk
    if (data.disk) {
        const diskVal = document.getElementById("diskValue");
        const diskBar = document.getElementById("diskBar");
        if (diskVal) diskVal.innerText = `${data.disk.used_gb} / ${data.disk.total_gb} GB (${data.disk.percent}%)`;
        if (diskBar) diskBar.style.width = `${data.disk.percent}%`;
    }

    // Battery
    if (data.battery && data.battery.percent !== undefined) {
        const battVal = document.getElementById("batteryValue");
        const battBar = document.getElementById("batteryBar");
        const state = data.battery.power_plugged ? " (Plugged In)" : "";
        if (battVal) battVal.innerText = `${data.battery.percent}%${state}`;
        if (battBar) battBar.style.width = `${data.battery.percent}%`;
    }
}

// -------------------------------------------------------------
// 5. Canvas Voice Visualizer
// -------------------------------------------------------------
function setupCanvas() {
    if (!canvas || !ctx) return;
    canvas.width = 220;
    canvas.height = 220;

    let step = 0;
    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const centerX = canvas.width / 2;
        const centerY = canvas.height / 2;
        const radius = 70 + Math.sin(step * 0.05) * 6;

        ctx.beginPath();
        ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(0, 242, 255, 0.3)";
        ctx.lineWidth = 2;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(centerX, centerY, radius + 15, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(157, 78, 221, 0.2)";
        ctx.lineWidth = 1;
        ctx.stroke();

        step++;
        animFrameId = requestAnimationFrame(draw);
    }
    draw();
}

// -------------------------------------------------------------
// 6. UI Logging & Events
// -------------------------------------------------------------
function appendLog(type, text) {
    const stream = document.getElementById("logStream");
    if (!stream) return;

    const entry = document.createElement("div");
    entry.className = `log-entry ${type}-entry`;

    const time = new Date().toLocaleTimeString();
    const label = type === "user" ? "You" : (type === "agent" ? currentBotName : "System");
    
    entry.innerHTML = `<span class="timestamp">[${time}] ${label}:</span> ${escapeHtml(text)}`;
    stream.appendChild(entry);
    stream.scrollTop = stream.scrollHeight;
}

function appendToolLog(toolName, args, result) {
    const stream = document.getElementById("logStream");
    if (!stream) return;

    const entry = document.createElement("div");
    entry.className = "log-entry tool-entry";
    const time = new Date().toLocaleTimeString();

    let imageHtml = "";
    if (result && typeof result === "object") {
        if (result.url) {
            imageHtml = `
                <div class="tool-image-preview">
                    <a href="${escapeHtml(result.url)}" target="_blank" title="Click to view full image">
                        <img src="${escapeHtml(result.url)}" alt="Generated Image" class="agent-generated-img">
                    </a>
                    <div class="img-meta">🎨 SDXL-Turbo | ${escapeHtml(result.dimensions ? result.dimensions.join('x') : '')} | ${escapeHtml(result.generation_time_secs ? result.generation_time_secs + 's' : '')}</div>
                </div>
            `;
        } else if (result.filepath && result.filepath.endsWith(".png") && result.filepath.includes("screenshots")) {
            const filename = result.filepath.split(/[\\/]/).pop();
            imageHtml = `
                <div class="tool-image-preview">
                    <a href="/screenshots/${escapeHtml(filename)}" target="_blank">
                        <img src="/screenshots/${escapeHtml(filename)}" alt="Screenshot" class="agent-generated-img">
                    </a>
                </div>
            `;
        }
    }

    const resultStr = typeof result === "object" ? JSON.stringify(result, null, 2) : String(result);
    entry.innerHTML = `
        <span class="timestamp">[${time}] TOOL EXECUTED:</span> <strong>${escapeHtml(toolName)}</strong>
        <div class="tool-result">Args: ${escapeHtml(JSON.stringify(args))}<br>Result: <pre>${escapeHtml(resultStr.substring(0, 300))}</pre></div>
        ${imageHtml}
    `;

    stream.appendChild(entry);
    stream.scrollTop = stream.scrollHeight;
}

function setVoiceStatus(text) {
    const el = document.getElementById("voiceStatusText");
    if (el) el.innerText = text;
}

function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function setupEventListeners() {
    const toggleMicBtn = document.getElementById("toggleMicBtn");
    const micBtnText = document.getElementById("micBtnText");
    const micBadge = document.getElementById("micStateBadge");

    if (toggleMicBtn) {
        toggleMicBtn.addEventListener("click", () => {
            isMicActive = !isMicActive;
            if (micBtnText) micBtnText.innerText = isMicActive ? "Mute Mic" : "Unmute Mic";
            if (micBadge) {
                micBadge.innerText = isMicActive ? "MIC ACTIVE" : "MIC MUTED";
                micBadge.style.background = isMicActive ? "rgba(0, 245, 212, 0.15)" : "rgba(255, 0, 85, 0.15)";
                micBadge.style.color = isMicActive ? "var(--accent-green)" : "var(--accent-red)";
            }

            if (recognition) {
                if (isMicActive) {
                    try { recognition.start(); } catch (e) {}
                } else {
                    try { recognition.stop(); } catch (e) {}
                }
            }
        });
    }

    const speakResponseToggle = document.getElementById("speakResponseToggle");
    if (speakResponseToggle) {
        speakResponseToggle.addEventListener("click", () => {
            isTtsEnabled = !isTtsEnabled;
            speakResponseToggle.querySelector("span").innerText = `TTS Audio: ${isTtsEnabled ? "ON" : "OFF"}`;
        });
    }

    const sendPromptBtn = document.getElementById("sendPromptBtn");
    const textPromptInput = document.getElementById("textPromptInput");

    if (sendPromptBtn && textPromptInput) {
        sendPromptBtn.addEventListener("click", () => {
            sendPrompt(textPromptInput.value);
            textPromptInput.value = "";
        });

        textPromptInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                sendPrompt(textPromptInput.value);
                textPromptInput.value = "";
            }
        });
    }

    const clearLogBtn = document.getElementById("clearLogBtn");
    if (clearLogBtn) {
        clearLogBtn.addEventListener("click", () => {
            const stream = document.getElementById("logStream");
            if (stream) stream.innerHTML = "";
        });
    }

    const clearHistoryBtn = document.getElementById("clearHistoryBtn");
    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener("click", () => {
            if (socket && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ type: "clear_history" }));
            } else {
                fetch(`/api/history/clear?session_id=${encodeURIComponent(clientSessionId)}`, {
                    method: "POST",
                    headers: { "X-Session-Id": clientSessionId }
                })
                    .then(res => res.json())
                    .then(data => {
                        const stream = document.getElementById("logStream");
                        if (stream) stream.innerHTML = "";
                        appendLog("system", "Conversation history cleared.");
                    })
                    .catch(err => console.error("Error clearing history:", err));
            }
        });
    }

    const testVoiceBtn = document.getElementById("testVoiceBtn");
    if (testVoiceBtn) {
        testVoiceBtn.addEventListener("click", () => {
            unlockAudioContext();
            appendLog("system", "🔊 Testing voice synthesizer...");
            // Call REST TTS endpoint directly to verify audio output immediately
            fetch("/api/tts", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    text: "Online and operational. Voice synthesis is working properly.",
                    tts_model: activeConfigState.tts_model || "maya",
                    tts_model_name: activeConfigState.tts_model_name || null,
                    voice: activeConfigState.tts_voice || null,
                    language: "en"
                })
            })
            .then(res => {
                if (res.status === 204) {
                    appendLog("system", "Speaking via Browser Web Speech API.");
                    speakText("Online and operational. Voice synthesis is working properly.", "en");
                    return null;
                }
                if (!res.ok) throw new Error("TTS endpoint returned status " + res.status);
                return res.blob();
            })
            .then(blob => {
                if (!blob) return;
                const url = URL.createObjectURL(blob);
                const player = document.getElementById("ttsAudioPlayer") || new Audio();
                player.src = url;
                player.volume = 1.0;
                player.play()
                    .then(() => appendLog("system", "✅ Audio playback successful! You should hear the voice now."))
                    .catch(err => {
                        console.warn("Playback error:", err);
                        appendLog("system", "⚠️ Audio playback error: " + err.message);
                    });
            })
            .catch(err => {
                console.error("Test voice fetch failed:", err);
                appendLog("system", "Fallback to browser speech: Online and operational.");
                speakText("Online and operational. Voice synthesis is working properly.", "en");
            });
        });
    }

    setupServerAudioRecorder();
    setupConfigModal();
}

// -------------------------------------------------------------
// 6b. Server STT Audio Recorder (MediaRecorder -> /ws/voice audio_stream)
// -------------------------------------------------------------
let mediaRecorder = null;
let recordedChunks = [];
let isRecordingClip = false;

function setupServerAudioRecorder() {
    const recordBtn = document.getElementById("recordAudioBtn");
    const recordText = document.getElementById("recordAudioText");
    if (!recordBtn) return;

    recordBtn.addEventListener("click", async () => {
        if (!isRecordingClip) {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                appendLog("system", "⚠️ Microphone MediaRecorder is not supported in this browser.");
                return;
            }
            try {
                stopSpeechRecognition();
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                recordedChunks = [];
                mediaRecorder = new MediaRecorder(stream);
                mediaRecorder.ondataavailable = (e) => {
                    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
                };
                mediaRecorder.onstop = async () => {
                    stream.getTracks().forEach(t => t.stop());
                    const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || "audio/webm" });
                    const reader = new FileReader();
                    reader.onloadend = () => {
                        const result = reader.result || "";
                        const base64Audio = String(result).split(",")[1] || "";
                        if (base64Audio && socket && socket.readyState === WebSocket.OPEN) {
                            setVoiceStatus("Transcribing audio via Server STT...");
                            socket.send(JSON.stringify({
                                type: "audio_stream",
                                audio: base64Audio
                            }));
                        }
                    };
                    reader.readAsDataURL(blob);
                };
                mediaRecorder.start();
                isRecordingClip = true;
                recordBtn.classList.add("recording-active");
                if (recordText) recordText.innerText = "Stop & Send";
                setVoiceStatus("Recording clip for Server STT... Click 'Stop & Send' when done.");
            } catch (err) {
                console.error("Microphone recording failed:", err);
                appendLog("system", "⚠️ Microphone access denied or unavailable.");
            }
        } else {
            isRecordingClip = false;
            recordBtn.classList.remove("recording-active");
            if (recordText) recordText.innerText = "Record Clip";
            if (mediaRecorder && mediaRecorder.state !== "inactive") {
                mediaRecorder.stop();
            }
        }
    });
}

// -------------------------------------------------------------
// 7. API Keys & Custom Model Configuration Modal
// -------------------------------------------------------------
let modelCatalog = {
    llm: {
        gemini: { models: ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"] },
        groq: { models: ["groq/compound", "llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"] },
        nvidia: { models: ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/llama-3.1-nemotron-70b-instruct", "thinkingmachines/inkling"] },
        openai: { models: ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "anthropic/claude-3.5-sonnet", "deepseek/deepseek-chat"] },
        ollama: { models: ["gemma3:4b", "llama3.2", "qwen2.5:7b", "mistral"] }
    },
    tts: {
        maya: { models: ["maya-research/maya1"], voices: ["default"] },
        nvidia: { models: ["resembleai/chatterbox-multilingual-tts"], voices: ["en-US-AriaNeural", "hi-IN-SwaraNeural", "es-ES-ElviraNeural"] },
        openai: { models: ["gpt-4o-mini-tts", "tts-1-hd", "tts-1", "kokoro"], voices: ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"] },
        elevenlabs: { models: ["eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5"], voices: ["JBFqnCBsd6RMkjVDRZzb", "21m00Tcm4TlvDq8ikWAM", "EXAVITQu4vr4xnSDxMaL"] },
        gemini: { models: ["gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"], voices: ["Kore", "Puck", "Charon", "Fenrir", "Aoede", "Zephyr"] },
        edge: { models: ["edge-tts-neural"], voices: ["en-US-AriaNeural", "en-GB-SoniaNeural", "hi-IN-SwaraNeural"] },
        sapi: { models: ["system-speech-sapi"], voices: ["default"] },
        browser: { models: ["browser-speech-synthesis"], voices: ["browser-default"] }
    },
    stt: {
        groq: { models: ["whisper-large-v3-turbo", "whisper-large-v3", "distil-whisper-large-v3-en"] },
        nvidia: { models: ["nvidia/parakeet-ctc-0_6b-asr", "nvidia/canary-1b-asr"] },
        openai: { models: ["gpt-4o-transcribe", "gpt-4o-mini-transcribe", "whisper-1"] },
        gemini: { models: ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"] },
        web_speech: { models: ["browser-speech-recognition"] }
    }
};

const pendingClearedKeys = new Set();

function populatePresetDropdown(selectEl, models, currentVal, datalistEl = null) {
    if (!selectEl) return;
    const list = Array.isArray(models) ? models : [];
    const optionsHtml = list.map((m, idx) =>
        `<option value="${escapeHtml(m)}">${idx === 0 ? "★ Best: " : ""}${escapeHtml(m)}</option>`
    ).join("") + `<option value="__custom__">Custom Model ID...</option>`;
    selectEl.innerHTML = optionsHtml;

    if (currentVal && list.includes(currentVal)) {
        selectEl.value = currentVal;
    } else if (currentVal) {
        selectEl.value = "__custom__";
    } else if (list.length > 0) {
        selectEl.value = list[0];
    }

    if (datalistEl) {
        datalistEl.innerHTML = list.map(m => `<option value="${escapeHtml(m)}"></option>`).join("");
    }
}

function populateLlmControls(provider, currentModel = "", applyDefault = false) {
    const models = (modelCatalog.llm?.[provider]?.models) || [];
    const presetSelect = document.getElementById("cfgLlmPresetSelect");
    const modelInput = document.getElementById("cfgModelInput");
    const datalist = document.getElementById("cfgModelSuggestions");
    const chosen = applyDefault ? (models[0] || "") : (currentModel || models[0] || "");
    if (modelInput) modelInput.value = chosen;
    populatePresetDropdown(presetSelect, models, chosen, datalist);
}

function populateTtsControls(provider, currentModel = "", currentVoice = "", applyDefault = false) {
    const entry = modelCatalog.tts?.[provider] || { models: [], voices: [] };
    const models = entry.models || [];
    const voices = entry.voices || [];
    const presetSelect = document.getElementById("cfgTtsPresetSelect");
    const modelInput = document.getElementById("cfgTtsModelInput");
    const voiceInput = document.getElementById("cfgTtsVoiceInput");
    const voiceList = document.getElementById("cfgTtsVoiceSuggestions");

    const chosenModel = applyDefault ? (models[0] || "") : (currentModel || models[0] || "");
    if (modelInput) modelInput.value = chosenModel;
    populatePresetDropdown(presetSelect, models, chosenModel);

    if (voiceList) {
        voiceList.innerHTML = voices.map(v => `<option value="${escapeHtml(v)}"></option>`).join("");
    }
    if (voiceInput) {
        if (applyDefault) {
            voiceInput.value = voices[0] || "";
        } else if (currentVoice) {
            voiceInput.value = currentVoice;
        } else if (!voiceInput.value && voices.length > 0) {
            voiceInput.value = voices[0];
        }
    }
}

function populateSttControls(provider, currentModel = "", applyDefault = false) {
    const models = (modelCatalog.stt?.[provider]?.models) || [];
    const presetSelect = document.getElementById("cfgSttPresetSelect");
    const modelInput = document.getElementById("cfgSttModelInput");
    const chosen = applyDefault ? (models[0] || "") : (currentModel || models[0] || "");
    if (modelInput) modelInput.value = chosen;
    populatePresetDropdown(presetSelect, models, chosen);
}

async function loadConfigIntoModal() {
    pendingClearedKeys.clear();
    try {
        const res = await fetch("/api/config");
        const cfg = await res.json();
        if (cfg.catalog) {
            modelCatalog = cfg.catalog;
        }

        const cfgBotName = document.getElementById("cfgBotNameInput");
        const cfgProvider = document.getElementById("cfgProviderSelect");
        const cfgBaseUrl = document.getElementById("cfgOpenaiBaseUrl");
        const cfgTtsProvider = document.getElementById("cfgTtsProviderSelect");
        const cfgTtsBaseUrl = document.getElementById("cfgTtsBaseUrl");
        const cfgSttProvider = document.getElementById("cfgSttProviderSelect");
        const cfgSttBaseUrl = document.getElementById("cfgSttBaseUrl");
        const cfgMayaUrl = document.getElementById("cfgMayaUrl");
        const cfgMayaEngine = document.getElementById("cfgMayaEngine");

        if (cfgBotName) cfgBotName.value = cfg.bot_name || currentBotName || "Personal AI";
        const activeProv = cfg.provider || "gemini";
        if (cfgProvider) cfgProvider.value = activeProv;
        populateLlmControls(activeProv, cfg.model || "", false);
        if (cfgBaseUrl) cfgBaseUrl.value = cfg.openai_base_url || "https://api.openai.com/v1";

        const activeTtsProv = cfg.tts_model || "maya";
        if (cfgTtsProvider) cfgTtsProvider.value = activeTtsProv;
        populateTtsControls(activeTtsProv, cfg.tts_model_name || "", cfg.tts_voice || "", false);
        if (cfgTtsBaseUrl) cfgTtsBaseUrl.value = cfg.tts_base_url || "";

        const activeSttProv = cfg.stt_model || "groq";
        if (cfgSttProvider) cfgSttProvider.value = activeSttProv;
        populateSttControls(activeSttProv, cfg.stt_model_name || "", false);
        if (cfgSttBaseUrl) cfgSttBaseUrl.value = cfg.stt_base_url || "";

        if (cfgMayaUrl) cfgMayaUrl.value = cfg.maya_api_url || "";
        if (cfgMayaEngine) cfgMayaEngine.value = cfg.maya_tts_engine || "auto";

        const keys = cfg.keys || {};
        Object.keys(keys).forEach(keyName => {
            const input = document.getElementById(`key_${keyName}`);
            const badge = document.getElementById(`status_${keyName}`);
            if (input) input.value = "";
            if (badge) {
                badge.classList.remove("pending-clear");
                if (keys[keyName].configured) {
                    badge.classList.add("configured");
                    badge.innerText = `Configured (${keys[keyName].masked})`;
                } else {
                    badge.classList.remove("configured");
                    badge.innerText = "Not Set";
                }
            }
        });
    } catch (err) {
        console.error("Failed to load config:", err);
        appendLog("system", "⚠️ Failed to load configuration from server.");
    }
}

function setupConfigModal() {
    const modal = document.getElementById("configModal");
    const openBtn = document.getElementById("openConfigModalBtn");
    const closeBtn = document.getElementById("closeConfigModalBtn");
    const cancelBtn = document.getElementById("cancelConfigModalBtn");
    const form = document.getElementById("configForm");

    const cfgProvider = document.getElementById("cfgProviderSelect");
    const cfgLlmPreset = document.getElementById("cfgLlmPresetSelect");
    const cfgModel = document.getElementById("cfgModelInput");

    const cfgTtsProvider = document.getElementById("cfgTtsProviderSelect");
    const cfgTtsPreset = document.getElementById("cfgTtsPresetSelect");
    const cfgTtsModel = document.getElementById("cfgTtsModelInput");
    const cfgTtsVoice = document.getElementById("cfgTtsVoiceInput");

    const cfgSttProvider = document.getElementById("cfgSttProviderSelect");
    const cfgSttPreset = document.getElementById("cfgSttPresetSelect");
    const cfgSttModel = document.getElementById("cfgSttModelInput");

    if (!modal || !openBtn || !form) return;

    const closeModal = () => {
        modal.classList.remove("open");
        modal.setAttribute("aria-hidden", "true");
    };

    openBtn.addEventListener("click", () => {
        modal.classList.add("open");
        modal.setAttribute("aria-hidden", "false");
        loadConfigIntoModal();
    });

    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    if (cancelBtn) cancelBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
        if (e.target === modal) closeModal();
    });

    if (cfgProvider) {
        cfgProvider.addEventListener("change", () => {
            populateLlmControls(cfgProvider.value, "", true);
        });
    }
    if (cfgLlmPreset && cfgModel) {
        cfgLlmPreset.addEventListener("change", () => {
            if (cfgLlmPreset.value !== "__custom__") {
                cfgModel.value = cfgLlmPreset.value;
            } else {
                cfgModel.focus();
            }
        });
        cfgModel.addEventListener("input", () => {
            const list = (modelCatalog.llm?.[cfgProvider?.value]?.models) || [];
            cfgLlmPreset.value = list.includes(cfgModel.value.trim()) ? cfgModel.value.trim() : "__custom__";
        });
    }

    if (cfgTtsProvider) {
        cfgTtsProvider.addEventListener("change", () => {
            populateTtsControls(cfgTtsProvider.value, "", "", true);
        });
    }
    if (cfgTtsPreset && cfgTtsModel) {
        cfgTtsPreset.addEventListener("change", () => {
            if (cfgTtsPreset.value !== "__custom__") {
                cfgTtsModel.value = cfgTtsPreset.value;
            } else {
                cfgTtsModel.focus();
            }
        });
        cfgTtsModel.addEventListener("input", () => {
            const list = (modelCatalog.tts?.[cfgTtsProvider?.value]?.models) || [];
            cfgTtsPreset.value = list.includes(cfgTtsModel.value.trim()) ? cfgTtsModel.value.trim() : "__custom__";
        });
    }

    if (cfgSttProvider) {
        cfgSttProvider.addEventListener("change", () => {
            populateSttControls(cfgSttProvider.value, "", true);
        });
    }
    if (cfgSttPreset && cfgSttModel) {
        cfgSttPreset.addEventListener("change", () => {
            if (cfgSttPreset.value !== "__custom__") {
                cfgSttModel.value = cfgSttPreset.value;
            } else {
                cfgSttModel.focus();
            }
        });
        cfgSttModel.addEventListener("input", () => {
            const list = (modelCatalog.stt?.[cfgSttProvider?.value]?.models) || [];
            cfgSttPreset.value = list.includes(cfgSttModel.value.trim()) ? cfgSttModel.value.trim() : "__custom__";
        });
    }

    document.querySelectorAll(".toggle-vis-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            const target = document.getElementById(btn.dataset.target);
            if (!target) return;
            const isHidden = target.type === "password";
            target.type = isHidden ? "text" : "password";
            btn.innerText = isHidden ? "Hide" : "Show";
        });
    });

    document.querySelectorAll(".clear-key-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            const keyName = btn.dataset.key;
            const input = document.getElementById(`key_${keyName}`);
            const badge = document.getElementById(`status_${keyName}`);
            if (input) input.value = "";
            pendingClearedKeys.add(keyName);
            if (badge) {
                badge.classList.remove("configured");
                badge.classList.add("pending-clear");
                badge.innerText = "Will Clear on Save";
            }
        });
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const keyNames = [
            "GEMINI_API_KEY",
            "GROQ_API_KEY",
            "NVIDIA_API_KEY",
            "OPENAI_API_KEY",
            "ELEVENLABS_API_KEY",
            "TTS_API_KEY",
            "STT_API_KEY",
            "TAVILY_API_KEY",
            "HF_TOKEN"
        ];
        const keysPayload = {};
        keyNames.forEach(k => {
            const input = document.getElementById(`key_${k}`);
            if (input && input.value.trim()) {
                keysPayload[k] = input.value.trim();
                pendingClearedKeys.delete(k);
            }
        });

        const payload = {
            bot_name: document.getElementById("cfgBotNameInput")?.value.trim() || "Personal AI",
            provider: cfgProvider ? cfgProvider.value : "gemini",
            model_name: cfgModel ? cfgModel.value.trim() : "",
            openai_base_url: document.getElementById("cfgOpenaiBaseUrl")?.value.trim() || "https://api.openai.com/v1",
            tts_model: cfgTtsProvider ? cfgTtsProvider.value : "maya",
            tts_model_name: cfgTtsModel ? cfgTtsModel.value.trim() : "",
            tts_voice: cfgTtsVoice ? cfgTtsVoice.value.trim() : "",
            tts_base_url: document.getElementById("cfgTtsBaseUrl")?.value.trim() || "",
            stt_model: cfgSttProvider ? cfgSttProvider.value : "groq",
            stt_model_name: cfgSttModel ? cfgSttModel.value.trim() : "",
            stt_base_url: document.getElementById("cfgSttBaseUrl")?.value.trim() || "",
            maya_api_url: document.getElementById("cfgMayaUrl")?.value.trim() || "",
            maya_tts_engine: document.getElementById("cfgMayaEngine")?.value || "auto",
            keys: keysPayload,
            clear_keys: Array.from(pendingClearedKeys),
            persist_env: Boolean(document.getElementById("cfgPersistEnv")?.checked)
        };

        try {
            const res = await fetch("/api/config", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const updated = await res.json();
            applyBotName(updated.bot_name || "Personal AI");
            updateHeaderSelectionDisplay(updated);
            appendLog("system", `✅ Saved configuration: Bot=${updated.bot_name} | LLM=${updated.provider} (${updated.model}) | TTS=${updated.tts_model} (${updated.tts_model_name || 'default'}) | STT=${updated.stt_model} (${updated.stt_model_name || 'default'})`);
            closeModal();
        } catch (err) {
            console.error("Failed to save configuration:", err);
            appendLog("system", `❌ Failed to save configuration: ${err.message}`);
        }
    });
}
