import sys
import os

# Add root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.system_tools import SystemTools

def test_system_tools():
    tools = SystemTools()
    
    print("[TEST 1] Testing System Status...")
    status = tools.get_system_status()
    print("  Status Output:", status)
    assert status["status"] == "success"
    assert "cpu_usage_percent" in status
    assert "ram" in status

    print("\n[TEST 2] Testing Clipboard Read...")
    clip = tools.get_clipboard_text()
    print("  Clipboard Output:", clip)

    print("\n[TEST 3] Testing File Exists Check...")
    f_res = tools.file_operations("exists", "requirements.txt")
    print("  File Check Output:", f_res)
    assert f_res["exists"] is True

    print("\nAll System Tool offline tests PASSED successfully!")

if __name__ == "__main__":
    test_system_tools()
