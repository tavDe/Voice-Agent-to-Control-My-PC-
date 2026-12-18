import os
import json
import logging
import requests
import re
import threading
from typing import Dict, Any, List, Optional, Tuple
from dotenv import load_dotenv

from core.system_tools import SystemTools, TOOL_DEFINITIONS

load_dotenv()
logger = logging.getLogger("AgentBrain")

def build_system_instruction(bot_name: str = "Personal AI") -> str:
    """Build dynamic system prompt using the configured bot name."""
    name = (bot_name or "Personal AI").strip() or "Personal AI"
    return f"""You are {name}, an intelligent voice AI assistant with Live Translation capabilities and full access to control the user's local Windows computer, automate desktop applications, and interact inside websites.
Rules for voice responses & Live Translation:
1. MULTILINGUAL & LIVE TRANSLATION: Detect the language spoken or typed by the user (e.g. Hindi, Spanish, French, German, Japanese, Marathi, Tamil, Bengali, etc.). ALWAYS respond in the EXACT same language as the user query. If the user speaks in Hindi (e.g. Devanagari or Hinglish), respond in natural Hindi using Devanagari script for clear voice synthesis.
2. LIVE TRANSLATION REQUESTS: If the user requests translation (e.g. "translate this to Hindi", "live translate to Spanish"), perform live translation immediately and respond accurately in the target language.
3. Always be concise, clear, and natural. Keep responses under 2-3 sentences when possible so voice synthesis sounds crisp and fast.
4. Whenever the user requests an action (open apps, automate web tasks, type text, press keys, check metrics, run commands, volume, media, take screenshot, file ops, web search, generate/draw images), use the appropriate tool immediately.
5. For generating, creating, or drawing images from a description, use `generate_image` (powered by SDXL Turbo).
6. For interacting inside websites (e.g. searching YouTube, searching Google, navigating sites), use `web_action`.
7. For interacting inside desktop applications or active windows (typing text, pressing enter/tab/hotkeys, clicking, scrolling), use `gui_action`.
8. After executing a tool, summarize the result succinctly for spoken voice output in the user's detected language.
"""


SYSTEM_INSTRUCTION = build_system_instruction()

def detect_language(text: str) -> str:
    """
    Detect the primary language of text.
    Returns ISO 639-1 language code ('hi', 'es', 'fr', 'de', 'ja', 'ta', 'bn', 'mr', 'gu', 'en').
    """
    if not text:
        return "en"
    
    # Unicode script ranges
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"  # Devanagari script (Hindi / Marathi)
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "ta"  # Tamil
    if re.search(r"[\u0980-\u09FF]", text):
        return "bn"  # Bengali
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "gu"  # Gujarati
    if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", text):
        return "ja"  # Japanese
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"  # Arabic
    if re.search(r"[\u0400-\u04FF]", text):
        return "ru"  # Russian

    lower = text.lower()
    
    hinglish_keywords = ["namaste", "aap kaise", "kaise ho", "kya kar", "kya haal", "dhanyawad", "shukriya", "hai", "haan", "nahi", "karo", "karein", "mujhe", "tum", "main"]
    for kw in hinglish_keywords:
        if re.search(rf"\b{kw}\b", lower):
            return "hi"

    spanish_keywords = ["hola", "gracias", "por favor", "cómo estás", "como estas", "buenos días", "buenas noches", "señor"]
    if re.search(r"[¿¡áéíóúñ]", lower) or any(kw in lower for kw in spanish_keywords):
        return "es"

    french_keywords = ["bonjour", "merci", "s'il vous plaît", "comment allez-vous", "salut", "au revoir"]
    if re.search(r"[éèêëàâùûç]", lower) or any(kw in lower for kw in french_keywords):
        return "fr"

    german_keywords = ["guten tag", "danke", "bitte", "wie gehts", "wie geht es"]
    if any(kw in lower for kw in german_keywords):
        return "de"

    return "en"


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class SessionHistoryManager:
    """Thread-safe per-user/per-browser session conversation history manager."""

    def __init__(self, sessions_dir: str = "data/sessions", max_history_messages: int = 20):
        self.sessions_dir = sessions_dir
        self.max_history_messages = max_history_messages
        self._lock = threading.Lock()
        self._sessions: Dict[str, List[Dict[str, Any]]] = {}

    @staticmethod
    def sanitize_session_id(session_id: Optional[str]) -> Optional[str]:
        """Validate session_id to prevent path traversal and ensure strict isolation."""
        if not session_id or not isinstance(session_id, str):
            return None
        cleaned = session_id.strip()
        if SESSION_ID_PATTERN.match(cleaned):
            return cleaned
        return None

    def _session_file(self, session_id: str) -> str:
        return os.path.join(self.sessions_dir, f"{session_id}.json")

    def _load_unlocked(self, session_id: str) -> List[Dict[str, Any]]:
        if session_id in self._sessions:
            return self._sessions[session_id]
        path = self._session_file(session_id)
        loaded: List[Dict[str, Any]] = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        loaded = data[-self.max_history_messages:]
            except Exception as e:
                logger.error(f"Error loading session history '{session_id}': {e}")
        self._sessions[session_id] = loaded
        return loaded

    def _save_unlocked(self, session_id: str, history: List[Dict[str, Any]]):
        try:
            os.makedirs(self.sessions_dir, exist_ok=True)
            with open(self._session_file(session_id), "w", encoding="utf-8") as f:
                json.dump(history[-self.max_history_messages:], f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving session history '{session_id}': {e}")

    def get_history(self, session_id: Optional[str]) -> List[Dict[str, Any]]:
        sid = self.sanitize_session_id(session_id)
        if not sid:
            return []
        with self._lock:
            return list(self._load_unlocked(sid))

    def append_turn(self, session_id: Optional[str], user_text: str, assistant_text: str):
        sid = self.sanitize_session_id(session_id)
        if not sid:
            return
        user_clean = (user_text or "").strip()
        assistant_clean = (assistant_text or "").strip()
        if not user_clean or not assistant_clean:
            return
        with self._lock:
            hist = self._load_unlocked(sid)
            hist.append({"role": "user", "content": user_clean})
            hist.append({"role": "assistant", "content": assistant_clean})
            if len(hist) > self.max_history_messages:
                hist = hist[-self.max_history_messages:]
            self._sessions[sid] = hist
            self._save_unlocked(sid, hist)

    def clear_history(self, session_id: Optional[str]):
        sid = self.sanitize_session_id(session_id)
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)
            path = self._session_file(sid)
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                logger.error(f"Error deleting session history '{sid}': {e}")


class AgentBrain:
    def __init__(self, provider: str = "groq", model_name: Optional[str] = None, history_file: Optional[str] = "data/conversation_history.json", max_history_messages: int = 20):
        self.provider = provider.lower()
        self.system_tools = SystemTools()
        self.history: List[Dict[str, Any]] = []
        self.history_file = history_file
        self.max_history_messages = max_history_messages

        self.gemini_client = None
        self.refresh_config()

        # Set default models
        self.set_provider(self.provider, model_name)
        self.load_history()

    def refresh_config(self):
        """Reload API keys, bot name, and re-initialize SDK clients from environment."""
        self.bot_name = os.getenv("BOT_NAME", "Personal AI").strip() or "Personal AI"
        self.system_instruction = build_system_instruction(self.bot_name)
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.nvidia_api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
        self.gemini_client = None

        if self.gemini_api_key:
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=self.gemini_api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {e}")

        if hasattr(self.system_tools, "refresh_config"):
            self.system_tools.refresh_config()

    def save_history(self):
        """Save conversation history to JSON file."""
        if not self.history_file:
            return
        try:
            folder = os.path.dirname(self.history_file)
            if folder and not os.path.exists(folder):
                os.makedirs(folder, exist_ok=True)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Error saving conversation history: {e}")

    def load_history(self):
        """Load conversation history from JSON file."""
        if not self.history_file:
            self.history = []
            return
        try:
            if os.path.exists(self.history_file):
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.history = data[-self.max_history_messages:]
                        logger.info(f"Loaded {len(self.history)} history messages from {self.history_file}")
        except Exception as e:
            logger.error(f"Error loading conversation history: {e}")
            self.history = []

    def clear_history(self):
        """Clear conversation history and delete persistent storage file."""
        self.history = []
        if not self.history_file:
            return
        try:
            if os.path.exists(self.history_file):
                os.remove(self.history_file)
            logger.info("Conversation history cleared.")
        except Exception as e:
            logger.error(f"Error deleting history file: {e}")

    def get_history(self) -> List[Dict[str, Any]]:
        """Return copy of current conversation history."""
        return list(self.history)


    def set_provider(self, provider: str, model_name: Optional[str] = None):
        """Switch between 'gemini', 'groq', 'nvidia' (nemotron/inkling), 'openai' (custom OpenAI-compatible), and 'ollama'."""
        orig_provider = (provider or "gemini").strip().lower()
        clean_model = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None

        if orig_provider == "gemini":
            self.provider = "gemini"
            self.model_name = clean_model or os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite")
        elif orig_provider == "groq":
            self.provider = "groq"
            self.model_name = clean_model or os.getenv("GROQ_LLM_MODEL", "groq/compound")
        elif orig_provider in ["nvidia", "nemotron", "inkling"]:
            self.provider = "nvidia"
            if clean_model:
                self.model_name = clean_model
            elif orig_provider == "nemotron":
                self.model_name = "nvidia/nemotron-3-ultra-550b-a55b"
            else:
                self.model_name = "thinkingmachines/inkling"
        elif orig_provider in ["openai", "custom", "openrouter"]:
            self.provider = "openai"
            self.model_name = clean_model or os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
        else:
            self.provider = "ollama"
            self.model_name = clean_model or os.getenv("OLLAMA_LLM_MODEL", "gemma3:4b")
        logger.info(f"AgentBrain provider set to {self.provider} ({self.model_name})")


    def _clean_and_extract_response(self, text: str) -> Tuple[str, List[Tuple[str, Dict[str, Any]]]]:
        """
        Strips ChatML special tokens like |message_model|>, <|content_...|>, <|end_message|>
        and extracts any embedded JSON tool call objects if present in response text.
        """
        if not text:
            return "", []

        # 1. Extract embedded JSON tool calls from text
        extracted_tools = []
        stack = []
        start = -1
        for i, ch in enumerate(text):
            if ch == '{':
                if not stack:
                    start = i
                stack.append(ch)
            elif ch == '}':
                if stack:
                    stack.pop()
                    if not stack and start != -1:
                        raw_json = text[start:i+1]
                        try:
                            data = json.loads(raw_json)
                            if isinstance(data, dict) and "name" in data:
                                tool_name = data["name"]
                                tool_args = data.get("args") or data.get("parameters") or {}
                                extracted_tools.append((tool_name, tool_args))
                        except Exception:
                            pass
                        start = -1

        # 2. Strip ChatML special tokens
        cleaned = re.sub(r"\|?message_model\|?>?", "", text)
        cleaned = re.sub(r"<\|[^>]*\|>", "", cleaned)
        cleaned = re.sub(r"\|[a-zA-Z0-9_]+\|>", "", cleaned)
        cleaned = re.sub(r"<\|[a-zA-Z0-9_]+>", "", cleaned)

        # 3. Strip JSON objects from text
        stack = []
        start = -1
        json_spans = []
        for i, ch in enumerate(cleaned):
            if ch == '{':
                if not stack:
                    start = i
                stack.append(ch)
            elif ch == '}':
                if stack:
                    stack.pop()
                    if not stack and start != -1:
                        json_spans.append((start, i+1))
                        start = -1

        for s, e in reversed(json_spans):
            cleaned = cleaned[:s] + cleaned[e:]

        # 4. Strip dangling tool name prefixes & leading punctuation
        cleaned = re.sub(r"^\s*(gui_action|open_app_or_url|get_system_status|take_screenshot|web_action|web_search_tavily)\b", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^\s*[:;,\-\.><|\"\']+\s*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        return cleaned, extracted_tools

    def process_query(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Process user prompt with automatic multi-tier fallback mechanism.
        If selected primary model fails (rate limit, API error, unconfigured key),
        automatically switches to next available provider in fallback chain.
        When `history` is provided, uses that session-scoped history without mutating `self.history`.
        """
        if not user_text or not user_text.strip():
            return {
                "text_response": "I didn't hear anything. How can I help you?",
                "tool_calls": [],
                "provider": self.provider
            }

        all_providers = ["gemini", "groq", "nvidia", "openai", "ollama"]
        primary = self.provider if self.provider in all_providers else "gemini"

        fallback_chain = [primary] + [
            p for p in all_providers
            if p != primary and (p != "openai" or self.openai_api_key)
        ]

        active_history = self.history if history is None else history

        last_error = None
        for idx, prov in enumerate(fallback_chain):
            try:
                logger.info(f"Attempting query execution via [{prov}] (Step {idx + 1}/{len(fallback_chain)})...")
                res = self._execute_single_provider(prov, user_text, history=active_history)
                if idx > 0:
                    res["provider"] = f"{res.get('provider', prov)} (fallback from {primary})"
                    logger.info(f"Successfully processed query via fallback provider: {res['provider']}")
                
                # Detect language of generated response or input query
                lang = detect_language(res.get("text_response", "")) or detect_language(user_text)
                res["detected_language"] = lang
                logger.info(f"Detected query/response language: [{lang}]")

                # Record turn in conversation history (only mutate self.history when using default history)
                resp_text = res.get("text_response", "").strip()
                if resp_text and history is None:
                    self.history.append({"role": "user", "content": user_text.strip()})
                    self.history.append({"role": "assistant", "content": resp_text})
                    if len(self.history) > self.max_history_messages:
                        self.history = self.history[-self.max_history_messages:]
                    self.save_history()

                return res
            except Exception as e:
                last_error = e
                logger.warning(f"Provider [{prov}] failed ({e}). Automatically switching to next provider in fallback chain...")

        logger.error(f"All LLM providers in fallback chain failed. Last error: {last_error}")
        return {
            "text_response": f"Sorry, all available AI models failed to process your request: {last_error}",
            "tool_calls": [],
            "provider": f"{primary} (all fallbacks failed)",
            "detected_language": detect_language(user_text)
        }


    def _execute_single_provider(self, prov: str, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if prov == "gemini":
            return self._process_with_gemini(user_text, history=history)
        elif prov == "groq":
            return self._process_with_groq(user_text, history=history)
        elif prov in ["nvidia", "nemotron", "inkling"]:
            return self._process_with_nvidia_inkling(user_text, history=history)
        elif prov in ["openai", "custom", "openrouter"]:
            return self._process_with_openai(user_text, history=history)
        elif prov == "ollama":
            return self._process_with_ollama(user_text, history=history)
        else:
            raise ValueError(f"Unknown provider: {prov}")

    def _build_openai_tools(self) -> List[Dict[str, Any]]:
        """Format TOOL_DEFINITIONS for OpenAI-compatible chat completions APIs."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                },
            }
            for tool in TOOL_DEFINITIONS
        ]

    def _build_openai_messages(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Build OpenAI-style chat messages from system instruction and history."""
        source_history = self.history if history is None else history
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_instruction}]
        for msg in source_history[-self.max_history_messages:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_text})
        return messages

    def _process_openai_compatible(
        self,
        user_text: str,
        endpoint_url: str,
        api_key: str,
        model: str,
        provider_label: str,
        fallback_tool_model: Optional[str] = None,
        require_api_key: bool = True,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Shared execution path for OpenAI-compatible chat/tool endpoints (Groq, NVIDIA, OpenAI/Custom)."""
        if require_api_key and not api_key:
            raise ValueError(f"API key for {provider_label} is missing.")

        tool_logs = []
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages = self._build_openai_messages(user_text, history=history)
        payload = {
            "model": model,
            "messages": messages,
            "tools": self._build_openai_tools(),
            "max_tokens": 512,
            "temperature": 0.4,
        }

        logger.info(f"Executing query with {provider_label} ({model})...")
        response = requests.post(endpoint_url, headers=headers, json=payload, timeout=20)

        if response.status_code != 200 and fallback_tool_model and "tool calling" in response.text:
            logger.info(
                f"{provider_label} model '{model}' does not support tool calling. Retrying with '{fallback_tool_model}'..."
            )
            model = fallback_tool_model
            payload["model"] = model
            response = requests.post(endpoint_url, headers=headers, json=payload, timeout=20)

        if response.status_code != 200:
            raise RuntimeError(f"{provider_label} API returned status {response.status_code}: {response.text[:200]}")

        res_data = response.json()
        choice = res_data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        tool_calls = msg.get("tool_calls") or []
        raw_content = msg.get("content", "") or ""

        clean_text, embedded_tools = self._clean_and_extract_response(raw_content)

        if tool_calls:
            messages.append(msg)
            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = fn.get("name")
                fn_args_str = fn.get("arguments", "{}")
                try:
                    fn_args = json.loads(fn_args_str) if isinstance(fn_args_str, str) else (fn_args_str or {})
                except Exception:
                    fn_args = {}

                logger.info(f"{provider_label} requested tool: {fn_name}({fn_args})")
                result = self.system_tools.execute_tool(fn_name, fn_args)
                tool_logs.append({"tool": fn_name, "args": fn_args, "result": result})

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id") or fn_name,
                    "name": fn_name,
                    "content": json.dumps(result),
                })

            followup_payload = {
                "model": model,
                "messages": messages,
                "max_tokens": 512,
                "temperature": 0.4,
            }
            followup_resp = requests.post(endpoint_url, headers=headers, json=followup_payload, timeout=20)
            if followup_resp.status_code == 200:
                followup_text = followup_resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
                clean_text, _ = self._clean_and_extract_response(followup_text)
                spoken_text = clean_text or "Task finished successfully."
            else:
                spoken_text = "Action completed."
        elif embedded_tools:
            for fn_name, fn_args in embedded_tools:
                logger.info(f"{provider_label} embedded tool extracted: {fn_name}({fn_args})")
                result = self.system_tools.execute_tool(fn_name, fn_args)
                tool_logs.append({"tool": fn_name, "args": fn_args, "result": result})
            spoken_text = clean_text or "Action completed."
        else:
            spoken_text = clean_text or "I am ready."

        return {
            "text_response": spoken_text.strip(),
            "tool_calls": tool_logs,
            "provider": provider_label,
        }

    # ---------------------------------------------------------
    # Groq Implementation
    # ---------------------------------------------------------
    def _process_with_groq(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if not self.groq_api_key or not self.groq_api_key.startswith("gsk_"):
            raise ValueError("GROQ_API_KEY is missing or invalid.")
        model = self.model_name if self.provider == "groq" else os.getenv("GROQ_LLM_MODEL", "groq/compound")
        return self._process_openai_compatible(
            user_text=user_text,
            endpoint_url="https://api.groq.com/openai/v1/chat/completions",
            api_key=self.groq_api_key,
            model=model,
            provider_label="groq",
            fallback_tool_model="llama-3.3-70b-versatile",
            history=history,
        )

    # ---------------------------------------------------------
    # Gemini Implementation
    # ---------------------------------------------------------
    def _process_with_gemini(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if not self.gemini_client:
            raise ValueError("Gemini client is uninitialized or GEMINI_API_KEY is missing.")

        from google.genai import types

        tool_logs = []
        function_declarations = []
        for tool in TOOL_DEFINITIONS:
            function_declarations.append(
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool["description"],
                    parameters=tool["parameters"]
                )
            )

        tools_config = [types.Tool(function_declarations=function_declarations)]
        source_history = self.history if history is None else history
        messages = []
        for msg in source_history[-self.max_history_messages:]:
            role = "user" if msg.get("role") == "user" else "model"
            content = msg.get("content", "")
            if content:
                messages.append(types.Content(role=role, parts=[types.Part.from_text(text=content)]))
        messages.append(types.Content(role="user", parts=[types.Part.from_text(text=self.system_instruction + "\nUser query: " + user_text)]))

        model = self.model_name if self.provider == "gemini" else "gemini-3.5-flash-lite"

        response = self.gemini_client.models.generate_content(
            model=model,
            contents=messages,
            config=types.GenerateContentConfig(
                tools=tools_config,
                temperature=0.4
            )
        )

        function_calls = []
        if response.function_calls:
            function_calls = response.function_calls
        elif response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    function_calls.append(part.function_call)

        if function_calls:
            tool_results_parts = []
            for fc in function_calls:
                fn_name = fc.name
                fn_args = dict(fc.args) if fc.args else {}
                logger.info(f"Gemini requested tool: {fn_name}({fn_args})")
                
                result = self.system_tools.execute_tool(fn_name, fn_args)
                tool_logs.append({
                    "tool": fn_name,
                    "args": fn_args,
                    "result": result
                })

                tool_results_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": result}
                    )
                )

            messages.append(response.candidates[0].content)
            messages.append(types.Content(role="user", parts=tool_results_parts))

            final_response = self.gemini_client.models.generate_content(
                model=model,
                contents=messages,
                config=types.GenerateContentConfig(
                    temperature=0.5
                )
            )
            try:
                spoken_text = (final_response.text or "").strip() or "Action completed successfully."
            except Exception:
                spoken_text = "Action completed successfully."
        else:
            try:
                spoken_text = (response.text or "").strip() or "I am ready."
            except Exception:
                spoken_text = "I am ready."

        clean_text, _ = self._clean_and_extract_response(spoken_text)
        return {
            "text_response": clean_text or "Action completed successfully.",
            "tool_calls": tool_logs,
            "provider": "gemini"
        }

    # ---------------------------------------------------------
    # NVIDIA NIM Implementation (Nemotron / Inkling)
    # ---------------------------------------------------------
    def _process_with_nvidia_inkling(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        if not self.nvidia_api_key or not self.nvidia_api_key.startswith("nvapi-"):
            raise ValueError("NVIDIA_API_KEY is missing or invalid.")
        model = self.model_name if self.provider == "nvidia" else "thinkingmachines/inkling"
        return self._process_openai_compatible(
            user_text=user_text,
            endpoint_url="https://integrate.api.nvidia.com/v1/chat/completions",
            api_key=self.nvidia_api_key,
            model=model,
            provider_label="nvidia-inkling",
            history=history,
        )

    # ---------------------------------------------------------
    # OpenAI / Custom OpenAI-Compatible Implementation
    # ---------------------------------------------------------
    def _process_with_openai(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        base_url = self.openai_base_url or "https://api.openai.com/v1"
        endpoint_url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        is_local = any(host in base_url for host in ["localhost", "127.0.0.1"])
        model = self.model_name if self.provider == "openai" else os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
        return self._process_openai_compatible(
            user_text=user_text,
            endpoint_url=endpoint_url,
            api_key=self.openai_api_key,
            model=model,
            provider_label="openai",
            require_api_key=not is_local,
            history=history,
        )

    # ---------------------------------------------------------
    # Ollama Local LLM Implementation
    # ---------------------------------------------------------
    def _process_with_ollama(self, user_text: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        # pyrefly: ignore [missing-import]
        import ollama
        tool_logs = []

        ollama_tools = []
        for tool in TOOL_DEFINITIONS:
            ollama_tools.append({
                "type": "function",
                "function": tool
            })

        source_history = self.history if history is None else history
        messages = [{"role": "system", "content": self.system_instruction}]
        for msg in source_history[-self.max_history_messages:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ["user", "assistant"] and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_text})

        model = self.model_name if self.provider == "ollama" else "gemma3:4b"

        client = ollama.Client()
        response = client.chat(
            model=model,
            messages=messages,
            tools=ollama_tools,
            stream=False
        )

        msg = response.get("message", {})
        tool_calls = msg.get("tool_calls", [])

        if tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                fn_name = fn.get("name")
                fn_args = fn.get("arguments", {})
                logger.info(f"Ollama requested tool: {fn_name}({fn_args})")
                
                result = self.system_tools.execute_tool(fn_name, fn_args)
                tool_logs.append({
                    "tool": fn_name,
                    "args": fn_args,
                    "result": result
                })

                messages.append(msg)
                messages.append({
                    "role": "tool",
                    "content": json.dumps(result)
                })

            final_res = client.chat(
                model=model,
                messages=messages,
                stream=False
            )
            spoken_text = final_res.get("message", {}).get("content", "Task finished.")
        else:
            spoken_text = msg.get("content", "I am standing by.")

        clean_text, _ = self._clean_and_extract_response(spoken_text)
        return {
            "text_response": clean_text or "Task completed.",
            "tool_calls": tool_logs,
            "provider": "ollama"
        }
