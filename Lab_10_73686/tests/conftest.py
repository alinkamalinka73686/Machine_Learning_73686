import pytest


@pytest.fixture(autouse=True)
def request_log(tmp_path, monkeypatch):
    """Send request/alert logs of every test to a temporary folder, not to the repository."""
    path = tmp_path / "requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(path))
    monkeypatch.setenv("ALERT_LOG_PATH", str(tmp_path / "alerts.jsonl"))
    return path
