import os
import json
# pyrefly: ignore [missing-import]
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

import server
from core.agent_brain import AgentBrain, SessionHistoryManager


@pytest.fixture
def clean_brain(tmp_path):
    hist_file = str(tmp_path / "test_history.json")
    brain = AgentBrain(provider="groq", history_file=hist_file, max_history_messages=4)
    return brain


def test_initial_empty_history(clean_brain):
    assert clean_brain.get_history() == []


def test_save_and_load_history(clean_brain):
    clean_brain.history = [
        {"role": "user", "content": "My name is Alice"},
        {"role": "assistant", "content": "Hello Alice!"}
    ]
    clean_brain.save_history()

    assert os.path.exists(clean_brain.history_file)

    # Instantiate new AgentBrain loading from same file
    new_brain = AgentBrain(provider="groq", history_file=clean_brain.history_file)
    assert len(new_brain.get_history()) == 2
    assert new_brain.get_history()[0]["content"] == "My name is Alice"
    assert new_brain.get_history()[1]["content"] == "Hello Alice!"


def test_clear_history(clean_brain):
    clean_brain.history = [{"role": "user", "content": "Hello"}]
    clean_brain.save_history()

    clean_brain.clear_history()
    assert clean_brain.get_history() == []
    assert not os.path.exists(clean_brain.history_file)


def test_sliding_window_history(clean_brain):
    # max_history_messages = 4 set in fixture
    clean_brain.history = [
        {"role": "user", "content": "msg 1"},
        {"role": "assistant", "content": "reply 1"},
        {"role": "user", "content": "msg 2"},
        {"role": "assistant", "content": "reply 2"}
    ]
    clean_brain.save_history()

    # Mock provider call
    with patch.object(clean_brain, '_execute_single_provider') as mock_exec:
        mock_exec.return_value = {"text_response": "reply 3", "tool_calls": []}
        clean_brain.process_query("msg 3")

    history = clean_brain.get_history()
    assert len(history) == 4
    # The oldest turns should be trimmed, leaving the last 4 messages (msg 2, reply 2, msg 3, reply 3)
    assert history[0]["content"] == "msg 2"
    assert history[1]["content"] == "reply 2"
    assert history[2]["content"] == "msg 3"
    assert history[3]["content"] == "reply 3"


def test_session_history_manager_isolates_users(tmp_path):
    mgr = SessionHistoryManager(sessions_dir=str(tmp_path / "sessions"), max_history_messages=4)
    mgr.append_turn("user-alpha-1111", "Hello from Alpha", "Hi Alpha!")
    mgr.append_turn("user-beta-2222", "Hello from Beta", "Hi Beta!")

    alpha_hist = mgr.get_history("user-alpha-1111")
    beta_hist = mgr.get_history("user-beta-2222")

    assert [m["content"] for m in alpha_hist] == ["Hello from Alpha", "Hi Alpha!"]
    assert [m["content"] for m in beta_hist] == ["Hello from Beta", "Hi Beta!"]
    assert mgr.get_history("user-gamma-3333") == []
    assert mgr.get_history("../traversal") == []

    mgr.clear_history("user-alpha-1111")
    assert mgr.get_history("user-alpha-1111") == []
    assert [m["content"] for m in mgr.get_history("user-beta-2222")] == ["Hello from Beta", "Hi Beta!"]


def test_server_rest_and_websocket_isolate_user_histories(tmp_path):
    orig_mgr = server.session_history
    server.session_history = SessionHistoryManager(sessions_dir=str(tmp_path / "sessions"), max_history_messages=20)
    client = TestClient(server.app)

    try:
        server.session_history.append_turn("session_user_one", "User one secret", "Reply one")
        server.session_history.append_turn("session_user_two", "User two secret", "Reply two")

        # Unauthenticated / missing session_id must return empty history
        res_anon = client.get("/api/history")
        assert res_anon.status_code == 200
        assert res_anon.json()["history"] == []

        # Each user only gets their own history
        res_one = client.get("/api/history", headers={"X-Session-Id": "session_user_one"})
        assert [m["content"] for m in res_one.json()["history"]] == ["User one secret", "Reply one"]

        res_two = client.get("/api/history", params={"session_id": "session_user_two"})
        assert [m["content"] for m in res_two.json()["history"]] == ["User two secret", "Reply two"]

        # WebSocket receives only that session's history
        with client.websocket_connect("/ws/voice?session_id=session_user_one") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "connection_established"
            assert [m["content"] for m in hello["conversation_history"]] == ["User one secret", "Reply one"]

        # Clearing user one leaves user two intact
        client.post("/api/history/clear", headers={"X-Session-Id": "session_user_one"})
        assert client.get("/api/history", headers={"X-Session-Id": "session_user_one"}).json()["history"] == []
        assert [m["content"] for m in client.get("/api/history", headers={"X-Session-Id": "session_user_two"}).json()["history"]] == ["User two secret", "Reply two"]
    finally:
        server.session_history = orig_mgr
