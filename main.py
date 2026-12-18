import sys
import os
import argparse
import webbrowser
import uvicorn
from dotenv import load_dotenv

load_dotenv()

def run_web_mode(port: int = 8000, host: str = "127.0.0.1"):
    display_host = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print("=" * 60)
    print("      CUSTOM PERSONAL AI AGENT - WEB HUD MODE      ")
    print(f"      Launching server at: http://{display_host}:{port}   ")
    print("=" * 60)
    
    # Open browser automatically after a short delay
    webbrowser.open(f"http://{display_host}:{port}")
    
    # Run FastAPI server (binds to 127.0.0.1 by default for local security)
    uvicorn.run("server:app", host=host, port=port, reload=False)

def run_cli_mode():
    print("=" * 60)
    print("      CUSTOM PERSONAL AI AGENT - STANDALONE CLI MODE      ")
    print("=" * 60)
    
    from core.agent_brain import AgentBrain
    from core.voice_engine import VoiceEngine

    brain = AgentBrain(provider="gemini")

    def on_speech(text: str):
        print(f"\n[USER SAID]: {text}")
        print("[AI AGENT THINKING & EXECUTING TOOLS...]")
        res = brain.process_query(text)
        
        for tc in res.get("tool_calls", []):
            print(f"  ⚡ [TOOL EXECUTED]: {tc.get('tool')}({tc.get('args')})")
            print(f"     [RESULT]: {tc.get('result')}")

        spoken = res.get("text_response", "")
        print(f"[AI AGENT RESPONDS]: {spoken}\n")
        
        # Speak text
        engine.speak_text_async(spoken)

    engine = VoiceEngine(on_speech_recognized=on_speech)
    success = engine.initialize_local_audio()
    if not success:
        print("[NOTICE] RealtimeSTT/RealtimeTTS not fully available. Fallback to interactive text CLI.")
        try:
            while True:
                prompt = input("\nYour Command > ").strip()
                if prompt.lower() in ["exit", "quit"]:
                    break
                if prompt.lower() in ["/clear", "clear"]:
                    brain.clear_history()
                    print("[AI AGENT]: Conversation memory cleared.")
                    continue
                res = brain.process_query(prompt)
                for tc in res.get("tool_calls", []):
                    print(f"  ⚡ [TOOL]: {tc.get('tool')} => {tc.get('result')}")
                print(f"[AI AGENT]: {res.get('text_response')}")
        except KeyboardInterrupt:
            print("\nExiting Custom Personal AI Agent.")
    else:
        print("\nSay something into your microphone... (Press Ctrl+C to stop)")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping Custom Personal AI Agent Voice Engine...")
            engine.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Custom Personal AI Agent")
    parser.add_argument("--cli", action="store_true", help="Run in terminal CLI mode")
    parser.add_argument("--port", type=int, default=8000, help="Port for web server (default 8000)")
    parser.add_argument("--host", type=str, default=os.getenv("HOST", "127.0.0.1"), help="Host interface to bind (default 127.0.0.1)")
    
    args = parser.parse_args()
    
    if args.cli:
        run_cli_mode()
    else:
        run_web_mode(port=args.port, host=args.host)
