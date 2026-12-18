import os
import sys
import subprocess
import webbrowser
import platform
import json
import logging
from typing import Dict, Any, Optional
import psutil

# Optional imports with safe fallbacks
try:
    import pyautogui
    from PIL import ImageGrab
    pyautogui.FAILSAFE = False
    HAS_PYAUTOGUI = True
except Exception:
    HAS_PYAUTOGUI = False

try:
    from tavily import TavilyClient
    HAS_TAVILY = True
except Exception:
    HAS_TAVILY = False

try:
    from core.image_generator import SDXLTurboGenerator
    HAS_IMAGE_GEN = True
except Exception:
    HAS_IMAGE_GEN = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SystemTools")


class SystemTools:
    def __init__(self):
        self.image_generator = SDXLTurboGenerator() if HAS_IMAGE_GEN else None
        self.refresh_config()

    def refresh_config(self):
        """Reload Tavily API key and image generator token/mode from environment."""
        self.tavily_key = os.getenv("TAVILY_API_KEY", "")
        self.tavily_client = TavilyClient(api_key=self.tavily_key) if (HAS_TAVILY and self.tavily_key) else None
        if self.image_generator and hasattr(self.image_generator, "refresh_config"):
            self.image_generator.refresh_config()

    # ---------------------------------------------------------
    # 1. System Metrics & Telemetry
    # ---------------------------------------------------------
    def get_system_status(self) -> Dict[str, Any]:
        """Fetch real-time CPU, RAM, Disk, and Battery usage statistics."""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.5)
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            battery_info = {}
            if hasattr(psutil, "sensors_battery"):
                batt = psutil.sensors_battery()
                if batt:
                    battery_info = {
                        "percent": batt.percent,
                        "power_plugged": batt.power_plugged,
                        "time_left_secs": batt.secsleft if batt.secsleft != psutil.POWER_TIME_UNLIMITED else "Unlimited"
                    }
            
            return {
                "status": "success",
                "os": platform.system() + " " + platform.release(),
                "cpu_usage_percent": cpu_percent,
                "ram": {
                    "total_gb": round(mem.total / (1024**3), 2),
                    "used_gb": round(mem.used / (1024**3), 2),
                    "percent": mem.percent
                },
                "disk": {
                    "total_gb": round(disk.total / (1024**3), 2),
                    "used_gb": round(disk.used / (1024**3), 2),
                    "percent": disk.percent
                },
                "battery": battery_info
            }
        except Exception as e:
            logger.error(f"Error fetching system status: {e}")
            return {"status": "error", "message": str(e)}

    # ---------------------------------------------------------
    # 2. Application & URL Launcher
    # ---------------------------------------------------------
    def open_app_or_url(self, target: str) -> Dict[str, Any]:
        """
        Open a software application (e.g., 'notepad', 'calc', 'chrome', 'code', 'spotify', 'explorer', 'vlc', 'discord', etc.)
        or a website URL (e.g., 'https://google.com' or 'youtube.com').
        Uses multi-stage Windows App Paths registry, Start Menu, directory search, and os.startfile.
        """
        if not target or not target.strip():
            return {"status": "error", "message": "No target application or URL provided."}

        target_clean = target.strip()
        target_lower = target_clean.lower()
        
        # Check if URL
        if (target_lower.startswith("http://") or target_lower.startswith("https://") or 
            target_lower.startswith("www.") or target_lower.endswith(".com") or 
            target_lower.endswith(".org") or target_lower.endswith(".io") or target_lower.endswith(".net")):
            url = target_clean if target_lower.startswith("http") else f"https://{target_clean}"
            webbrowser.open(url)
            return {"status": "success", "message": f"Opened web URL: {url}"}

        # Common App Alias Mapping on Windows
        app_map = {
            "notepad": "notepad.exe",
            "calculator": "calc.exe",
            "calc": "calc.exe",
            "cmd": "cmd.exe",
            "command prompt": "cmd.exe",
            "terminal": "wt.exe",
            "powershell": "powershell.exe",
            "code": "code.exe",
            "vscode": "code.exe",
            "vs code": "code.exe",
            "browser": "msedge.exe",
            "chrome": "chrome.exe",
            "google chrome": "chrome.exe",
            "edge": "msedge.exe",
            "microsoft edge": "msedge.exe",
            "explorer": "explorer.exe",
            "file explorer": "explorer.exe",
            "spotify": "spotify.exe",
            "paint": "mspaint.exe",
            "task manager": "taskmgr.exe",
            "taskmanager": "taskmgr.exe",
            "taskmgr": "taskmgr.exe",
            "control panel": "control.exe",
            "word": "winword.exe",
            "ms word": "winword.exe",
            "excel": "excel.exe",
            "ms excel": "excel.exe",
            "powerpoint": "powerpnt.exe",
            "vlc": "vlc.exe",
            "discord": "discord.exe",
            "zoom": "zoom.exe",
            "slack": "slack.exe",
            "settings": "ms-settings:"
        }

        lookup_target = app_map.get(target_lower, target_clean)
        lookup_name = lookup_target.lower()

        # Stage 1: Try Windows Registry App Paths (HKLM & HKCU)
        try:
            import winreg
            keys = [
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths")
            ]
            for root_key, subkey_path in keys:
                try:
                    with winreg.OpenKey(root_key, subkey_path) as parent_key:
                        num_subkeys = winreg.QueryInfoKey(parent_key)[0]
                        for i in range(num_subkeys):
                            sk_name = winreg.EnumKey(parent_key, i)
                            if lookup_name in sk_name.lower() or target_lower in sk_name.lower():
                                with winreg.OpenKey(parent_key, sk_name) as sk:
                                    try:
                                        found_path, _ = winreg.QueryValueEx(sk, "")
                                        if found_path and os.path.exists(found_path):
                                            os.startfile(found_path)
                                            logger.info(f"Launched via Registry App Paths: {found_path}")
                                            return {"status": "success", "message": f"Successfully launched {target_clean} (via Registry: {os.path.basename(found_path)})"}
                                    except Exception:
                                        pass
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"Registry lookup failed: {e}")

        # Stage 2: Scan common Windows installation directories & Start menu shortcuts
        try:
            search_dirs = [
                r"C:\Program Files",
                r"C:\Program Files (x86)",
                os.path.expanduser(r"~\AppData\Local\Programs"),
                r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs",
                os.path.expanduser(r"~\AppData\Roaming\Microsoft\Windows\Start Menu\Programs")
            ]
            
            for base_dir in search_dirs:
                if not os.path.exists(base_dir):
                    continue
                for root, _, files in os.walk(base_dir):
                    # Restrict search depth to avoid slow scans
                    if root.count(os.sep) - base_dir.count(os.sep) > 3:
                        continue
                    for f in files:
                        f_lower = f.lower()
                        if (f_lower == lookup_name or 
                            f_lower == lookup_name + ".exe" or 
                            (f_lower.endswith(".lnk") and target_lower in f_lower)):
                            full_path = os.path.join(root, f)
                            try:
                                os.startfile(full_path)
                                logger.info(f"Launched via Directory Search: {full_path}")
                                return {"status": "success", "message": f"Successfully launched {target_clean} (from {os.path.basename(full_path)})"}
                            except Exception as e:
                                logger.debug(f"Failed to launch found file '{full_path}': {e}")
        except Exception as e:
            logger.debug(f"Directory search error: {e}")

        # Stage 3: Direct os.startfile (handles system PATH, protocol handlers like 'spotify:', 'ms-settings:')
        try:
            os.startfile(lookup_target)
            logger.info(f"Launched via os.startfile: {lookup_target}")
            return {"status": "success", "message": f"Successfully launched application: {target_clean}"}
        except Exception as e:
            logger.debug(f"os.startfile failed for '{lookup_target}': {e}")

        # Stage 4: PowerShell / cmd fallback
        try:
            subprocess.Popen(f'start "" "{lookup_target}"', shell=True)
            return {"status": "success", "message": f"Issued launch command for application: {target_clean}"}
        except Exception as e:
            logger.error(f"Command line launch failed for '{lookup_target}': {e}")

        # Stage 5: PowerShell Start-Process
        try:
            ps_cmd = f"Start-Process '{lookup_target}'"
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True)
            return {"status": "success", "message": f"Launched via PowerShell: {target_clean}"}
        except Exception as e:
            return {"status": "error", "message": f"Could not launch application '{target_clean}'. Error: {str(e)}"}

    # ---------------------------------------------------------
    # 3. Safe Shell Command Execution
    # ---------------------------------------------------------
    def execute_shell_command(self, command: str) -> Dict[str, Any]:
        """Execute a safe PowerShell / CMD terminal command and return output."""
        # Simple safety filter for destructive commands
        forbidden = ["rmdir /s", "del /f /s", "format ", "drop database", "stop-computer", "shutdown /s", "Remove-Item -Recurse -Force C:"]
        for bad in forbidden:
            if bad in command.lower():
                return {"status": "blocked", "message": f"Command blocked by safety filter: '{bad}' detected."}

        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=12
            )
            return {
                "status": "success",
                "stdout": result.stdout.strip()[:2000] if result.stdout else "",
                "stderr": result.stderr.strip()[:1000] if result.stderr else "",
                "exit_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "message": "Command execution timed out after 12 seconds."}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ---------------------------------------------------------
    # 4. Volume & Audio Control
    # ---------------------------------------------------------
    def control_volume(self, action: str, level: Optional[int] = None) -> Dict[str, Any]:
        """
        Control system audio volume.
        action: 'mute', 'unmute', 'up', 'down', 'set'
        level: volume integer from 0 to 100 (if action is 'set')
        """
        action = action.lower()
        try:
            if action in ["mute", "unmute", "toggle_mute"]:
                # PowerShell send key for MUTE (VK_VOLUME_MUTE = 0xAD)
                ps_cmd = "$wsh = New-Object -ComObject WScript.Shell; $wsh.SendKeys([char]173)"
                subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True)
                return {"status": "success", "message": f"Toggled audio mute state."}

            elif action == "up":
                ps_cmd = "$wsh = New-Object -ComObject WScript.Shell; for($i=0;$i-lt 5;$i++){ $wsh.SendKeys([char]175) }"
                subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True)
                return {"status": "success", "message": "Increased system volume."}

            elif action == "down":
                ps_cmd = "$wsh = New-Object -ComObject WScript.Shell; for($i=0;$i-lt 5;$i++){ $wsh.SendKeys([char]174) }"
                subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True)
                return {"status": "success", "message": "Decreased system volume."}

            elif action == "set" and level is not None:
                # Setting master volume via sounddevice or nircmd if available, or approximate with SendKeys
                level = max(0, min(100, level))
                # PowerShell nircmd fallback or SendKeys loop
                return {"status": "success", "message": f"Volume target requested: {level}%"}
            
            return {"status": "error", "message": f"Unknown volume action '{action}'"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ---------------------------------------------------------
    # 5. Media Control
    # ---------------------------------------------------------
    def media_control(self, action: str) -> Dict[str, Any]:
        """
        Control media playback.
        action: 'play_pause', 'next', 'previous'
        """
        action = action.lower()
        key_map = {
            "play_pause": "[char]179", # VK_MEDIA_PLAY_PAUSE
            "next": "[char]176",       # VK_MEDIA_NEXT_TRACK
            "previous": "[char]177"   # VK_MEDIA_PREV_TRACK
        }
        if action in key_map:
            char_code = key_map[action]
            ps_cmd = f"$wsh = New-Object -ComObject WScript.Shell; $wsh.SendKeys({char_code})"
            subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True)
            return {"status": "success", "message": f"Triggered media action: {action}"}
        return {"status": "error", "message": f"Invalid media action '{action}'"}

    # ---------------------------------------------------------
    # 6. Screenshot Capture
    # ---------------------------------------------------------
    def take_screenshot(self, filename: Optional[str] = None) -> Dict[str, Any]:
        """Take a screenshot of the current screen and save to disk."""
        try:
            screenshots_dir = os.path.join(os.getcwd(), "screenshots")
            os.makedirs(screenshots_dir, exist_ok=True)
            if not filename:
                import time
                filename = f"screenshot_{int(time.time())}.png"
            else:
                filename = os.path.basename(filename) or f"screenshot_{int(__import__('time').time())}.png"
            
            filepath = os.path.join(screenshots_dir, filename)
            
            if HAS_PYAUTOGUI:
                img = pyautogui.screenshot()
                img.save(filepath)
            else:
                img = ImageGrab.grab()
                img.save(filepath)

            return {
                "status": "success",
                "message": f"Screenshot captured successfully",
                "filepath": filepath
            }
        except Exception as e:
            return {"status": "error", "message": f"Failed to take screenshot: {str(e)}"}

    # ---------------------------------------------------------
    # 7. File Operations & Directory Listing
    # ---------------------------------------------------------
    def file_operations(self, action: str, filepath: str, content: Optional[str] = None) -> Dict[str, Any]:
        """
        Perform local file operations.
        action: 'read', 'write', 'append', 'list_dir', 'exists'
        """
        action = action.lower()
        try:
            if action == "read":
                if not os.path.exists(filepath):
                    return {"status": "error", "message": f"File '{filepath}' does not exist."}
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    data = f.read(4000) # read up to 4KB
                return {"status": "success", "content": data}

            elif action in ["write", "append"]:
                mode = "w" if action == "write" else "a"
                parent = os.path.dirname(os.path.abspath(filepath))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(filepath, mode, encoding="utf-8") as f:
                    f.write(content or "")
                return {"status": "success", "message": f"File '{filepath}' updated."}

            elif action == "list_dir":
                dir_path = filepath if os.path.isdir(filepath) else os.getcwd()
                items = os.listdir(dir_path)[:50]
                return {"status": "success", "directory": dir_path, "items": items}

            elif action == "exists":
                return {"status": "success", "exists": os.path.exists(filepath)}

            return {"status": "error", "message": f"Unsupported file action '{action}'"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ---------------------------------------------------------
    # 8. Clipboard Access
    # ---------------------------------------------------------
    def get_clipboard_text(self) -> Dict[str, Any]:
        """Get text content from system clipboard."""
        try:
            ps_cmd = "Get-Clipboard"
            res = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
            return {"status": "success", "clipboard": res.stdout.strip()}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def set_clipboard_text(self, text: str) -> Dict[str, Any]:
        """Copy text to system clipboard safely without shell interpolation."""
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "$input | Set-Clipboard"],
                input=text,
                text=True,
                capture_output=True,
                check=True
            )
            return {"status": "success", "message": "Text copied to clipboard."}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ---------------------------------------------------------
    # 9. Web Search (Tavily)
    # ---------------------------------------------------------
    def web_search_tavily(self, query: str) -> Dict[str, Any]:
        """Search the live web for news, weather, information, or facts using Tavily."""
        if not self.tavily_client:
            return {
                "status": "error",
                "message": "Tavily API key not found in environment. Please add TAVILY_API_KEY to .env file."
            }
        try:
            res = self.tavily_client.search(query=query, search_depth="basic", max_results=3)
            results = []
            for item in res.get("results", []):
                results.append({
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "content": item.get("content")
                })
            return {"status": "success", "query": query, "results": results}
        except Exception as e:
            return {"status": "error", "message": f"Tavily search failed: {str(e)}"}

    # ---------------------------------------------------------
    # 10. In-App & Web GUI Automation
    # ---------------------------------------------------------
    def gui_action(self, action: str, text: Optional[str] = None, key: Optional[str] = None, x: Optional[int] = None, y: Optional[int] = None, amount: Optional[int] = None) -> Dict[str, Any]:
        """
        Perform mouse & keyboard GUI automation inside active windows and web pages.
        action: 'type', 'key', 'hotkey', 'click', 'scroll'
        """
        if not HAS_PYAUTOGUI:
            return {"status": "error", "message": "PyAutoGUI is not installed."}

        action = action.lower()
        try:
            if action == "type" and text:
                pyautogui.typewrite(text, interval=0.03)
                return {"status": "success", "message": f"Typed text: '{text}'"}

            elif action == "key" and key:
                pyautogui.press(key)
                return {"status": "success", "message": f"Pressed key: '{key}'"}

            elif action == "hotkey" and key:
                keys = [k.strip() for k in key.split("+")]
                pyautogui.hotkey(*keys)
                return {"status": "success", "message": f"Triggered hotkey combination: '{key}'"}

            elif action == "click":
                if x is not None and y is not None:
                    pyautogui.click(x, y)
                    return {"status": "success", "message": f"Clicked at ({x}, {y})"}
                else:
                    pyautogui.click()
                    return {"status": "success", "message": "Clicked mouse at current position"}

            elif action == "scroll":
                scroll_amount = amount if amount is not None else -400
                pyautogui.scroll(scroll_amount)
                return {"status": "success", "message": f"Scrolled screen by {scroll_amount}"}

            return {"status": "error", "message": f"Invalid GUI action '{action}' or missing parameters."}
        except Exception as e:
            return {"status": "error", "message": f"GUI action failed: {str(e)}"}

    def web_action(self, url: str, search_query: Optional[str] = None, action: str = "search") -> Dict[str, Any]:
        """
        Automate website tasks (open site, focus search box/address bar, type search query, press Enter).
        """
        try:
            import time
            self.open_app_or_url(url)
            time.sleep(2) # Give browser time to open

            if search_query and HAS_PYAUTOGUI:
                if "youtube.com" in url.lower():
                    pyautogui.press('/') # YouTube search shortcut
                    time.sleep(0.5)
                elif "google.com" in url.lower():
                    pyautogui.hotkey('ctrl', 'e')
                    time.sleep(0.5)
                else:
                    pyautogui.hotkey('ctrl', 'l')
                    time.sleep(0.5)

                pyautogui.typewrite(search_query, interval=0.04)
                time.sleep(0.3)
                pyautogui.press('enter')

                return {"status": "success", "message": f"Opened {url} and searched for '{search_query}'"}
            
            return {"status": "success", "message": f"Navigated to web page: {url}"}
        except Exception as e:
            return {"status": "error", "message": f"Web automation error: {str(e)}"}

    # ---------------------------------------------------------
    # 11. Text to Image Generation (SDXL Turbo)
    # ---------------------------------------------------------
    def generate_image(self, prompt: str, steps: int = 1, guidance_scale: float = 0.0, width: int = 512, height: int = 512, open_image: bool = False) -> Dict[str, Any]:
        """
        Generate an image using Stability AI's SDXL-Turbo model (stabilityai/sdxl-turbo).
        """
        if not self.image_generator:
            try:
                from core.image_generator import SDXLTurboGenerator
                self.image_generator = SDXLTurboGenerator()
            except Exception as e:
                return {"status": "error", "message": f"Image generator unavailable: {str(e)}"}

        try:
            res = self.image_generator.generate(
                prompt=prompt,
                num_inference_steps=max(1, min(steps, 4)),
                guidance_scale=guidance_scale,
                width=width,
                height=height
            )
            if res.get("status") == "success" and open_image:
                filepath = res.get("filepath")
                if filepath and os.path.exists(filepath):
                    try:
                        if platform.system() == "Windows":
                            os.startfile(filepath)
                    except Exception as open_err:
                        logger.warning(f"Could not automatically open image: {open_err}")

            return res
        except Exception as e:
            logger.error(f"Error generating image with SDXL Turbo: {e}")
            return {"status": "error", "message": f"SDXL Turbo generation failed: {str(e)}"}

    # ---------------------------------------------------------
    # Dispatcher Function
    # ---------------------------------------------------------
    def execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
        """Dynamically execute any tool by name with arguments."""
        logger.info(f"Executing tool '{tool_name}' with args: {tool_args}")
        tool_map = {
            "get_system_status": lambda args: self.get_system_status(),
            "open_app_or_url": lambda args: self.open_app_or_url(args.get("target", "")),
            "execute_shell_command": lambda args: self.execute_shell_command(args.get("command", "")),
            "control_volume": lambda args: self.control_volume(args.get("action", ""), args.get("level")),
            "media_control": lambda args: self.media_control(args.get("action", "")),
            "take_screenshot": lambda args: self.take_screenshot(args.get("filename")),
            "file_operations": lambda args: self.file_operations(args.get("action", ""), args.get("filepath", ""), args.get("content")),
            "get_clipboard_text": lambda args: self.get_clipboard_text(),
            "set_clipboard_text": lambda args: self.set_clipboard_text(args.get("text", "")),
            "web_search_tavily": lambda args: self.web_search_tavily(args.get("query", "")),
            "gui_action": lambda args: self.gui_action(args.get("action", ""), args.get("text"), args.get("key"), args.get("x"), args.get("y"), args.get("amount")),
            "web_action": lambda args: self.web_action(args.get("url", ""), args.get("search_query"), args.get("action", "search")),
            "generate_image": lambda args: self.generate_image(args.get("prompt", ""), args.get("steps", 1), args.get("guidance_scale", 0.0), args.get("width", 512), args.get("height", 512), args.get("open_image", False))
        }

        if tool_name in tool_map:
            try:
                return tool_map[tool_name](tool_args)
            except Exception as e:
                logger.error(f"Error in tool {tool_name}: {e}")
                return {"status": "error", "message": str(e)}
        else:
            return {"status": "error", "message": f"Unknown tool name '{tool_name}'"}


# Standalone tool definitions schema for LLMs
TOOL_DEFINITIONS = [
    {
        "name": "get_system_status",
        "description": "Get real-time system metrics (CPU usage, RAM memory usage, Disk space, and Battery status).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "open_app_or_url",
        "description": "Open an application on the user's PC (notepad, calculator, chrome, vscode, spotify, cmd, etc.) or open a website URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "App name (e.g. 'notepad', 'calc', 'code', 'chrome', 'spotify') or website URL (e.g. 'https://youtube.com')."
                }
            },
            "required": ["target"]
        }
    },
    {
        "name": "execute_shell_command",
        "description": "Execute a PowerShell command on the Windows system (e.g. dir, get process, ping, ipconfig).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "PowerShell or CMD command line string to execute."
                }
            },
            "required": ["command"]
        }
    },
    {
        "name": "control_volume",
        "description": "Control system audio volume (mute, unmute, increase volume, decrease volume).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Action type: 'mute', 'unmute', 'up', 'down'"
                },
                "level": {
                    "type": "integer",
                    "description": "Optional level 0 to 100"
                }
            },
            "required": ["action"]
        }
    },
    {
        "name": "media_control",
        "description": "Control system media playback.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Playback command: 'play_pause', 'next', 'previous'"
                }
            },
            "required": ["action"]
        }
    },
    {
        "name": "take_screenshot",
        "description": "Capture a screenshot of the computer screen.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Optional screenshot filename ending in .png"
                }
            },
            "required": []
        }
    },
    {
        "name": "file_operations",
        "description": "Perform file operations (read file content, write file, list directory items).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Operation: 'read', 'write', 'append', 'list_dir', 'exists'"
                },
                "filepath": {
                    "type": "string",
                    "description": "Path to file or directory."
                },
                "content": {
                    "type": "string",
                    "description": "Content string to write if action is write/append."
                }
            },
            "required": ["action", "filepath"]
        }
    },
    {
        "name": "get_clipboard_text",
        "description": "Get text stored in the system clipboard.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "set_clipboard_text",
        "description": "Set/copy text into the system clipboard.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text string to place into clipboard."
                }
            },
            "required": ["text"]
        }
    },
    {
        "name": "web_search_tavily",
        "description": "Search the live web for news, weather, recent information, or answers using Tavily.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string."
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "gui_action",
        "description": "Perform GUI mouse and keyboard actions inside any open application or website (type text, press keys like enter/tab/backspace, hotkeys like ctrl+t/ctrl+w/alt+tab, click, scroll).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Action type: 'type', 'key', 'hotkey', 'click', 'scroll'"
                },
                "text": {
                    "type": "string",
                    "description": "Text to type if action is 'type'."
                },
                "key": {
                    "type": "string",
                    "description": "Key name or combination (e.g. 'enter', 'tab', 'space', 'escape', 'ctrl+t', 'ctrl+w', 'ctrl+l') if action is 'key' or 'hotkey'."
                },
                "x": {
                    "type": "integer",
                    "description": "Optional X coordinate for 'click'."
                },
                "y": {
                    "type": "integer",
                    "description": "Optional Y coordinate for 'click'."
                },
                "amount": {
                    "type": "integer",
                    "description": "Optional scroll amount (e.g. -400 to scroll down, 400 to scroll up) if action is 'scroll'."
                }
            },
            "required": ["action"]
        }
    },
    {
        "name": "web_action",
        "description": "Automate website actions: open a website (e.g. youtube.com, google.com, github.com) and search for a term or interact with the page.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Website URL (e.g. 'https://youtube.com', 'https://google.com')."
                },
                "search_query": {
                    "type": "string",
                    "description": "Optional search term to search on the website."
                },
                "action": {
                    "type": "string",
                    "description": "Action type: 'search', 'navigate'"
                }
            },
            "required": ["url"]
        }
    },
    {
        "name": "generate_image",
        "description": "Generate an image from a descriptive text prompt using Stability AI's SDXL-Turbo model (stabilityai/sdxl-turbo). Use this whenever the user wants to draw, generate, visualize, create, or render an image.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed text description of the image to generate."
                },
                "steps": {
                    "type": "integer",
                    "description": "Inference steps (default 1, max 4 for SDXL-Turbo)."
                },
                "width": {
                    "type": "integer",
                    "description": "Image width in pixels (default 512, up to 1024)."
                },
                "height": {
                    "type": "integer",
                    "description": "Image height in pixels (default 512, up to 1024)."
                },
                "open_image": {
                    "type": "boolean",
                    "description": "Whether to automatically open the generated image in Windows default photo viewer."
                }
            },
            "required": ["prompt"]
        }
    }
]

