import json
import signal
from unittest.mock import Mock

import pytest

from conftest import READ, SHELL, api_client, assistant, payload
from progllm_sim.cli import shutdown_signals
from progllm_sim.config import Config
from progllm_sim.smart import shell_command


def test_shutdown_uses_portable_handlers_and_restores_them():
    loop, stop = Mock(), Mock()
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with shutdown_signals(loop, stop):
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        loop.call_soon_threadsafe.assert_called_once_with(stop)
        loop.add_signal_handler.assert_not_called()
        if hasattr(signal, "SIGBREAK"):
            signal.getsignal(signal.SIGBREAK)(signal.SIGBREAK, None)
    assert {sig: signal.getsignal(sig) for sig in original} == original


@pytest.mark.parametrize(
    "text,path",
    [
        (r"read C:\repo\README.md", r"C:\repo\README.md"),
        (r'read "C:\my repo\README.md"', r"C:\my repo\README.md"),
        (r'read "\\server\share\README.md"', r"\\server\share\README.md"),
    ],
)
async def test_windows_paths_are_preserved(make_runtime, text, path):
    runtime = make_runtime()
    async with api_client(runtime) as client:
        message = assistant(await client.post("/v1/chat/completions", json=payload(text, [READ])))
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"file_path": path}


async def test_powershell_exploration_calls(make_runtime):
    runtime = make_runtime({"tool_shell": "powershell"})
    request = payload("briefly explore this project", [SHELL])
    async with api_client(runtime) as client:
        first = assistant(await client.post("/v1/chat/completions", json=request))
        assert (
            json.loads(first["tool_calls"][0]["function"]["arguments"])["cmd"]
            == "Get-ChildItem -Force -LiteralPath '.'"
        )
        request["messages"].extend(
            [
                first,
                {
                    "role": "tool",
                    "tool_call_id": first["tool_calls"][0]["id"],
                    "content": "README.md",
                },
            ]
        )
        second = assistant(await client.post("/v1/chat/completions", json=request))
        assert (
            json.loads(second["tool_calls"][0]["function"]["arguments"])["cmd"]
            == "Get-Content -Raw -LiteralPath 'README.md'"
        )


def test_powershell_quotes_literal_arguments():
    assert (
        shell_command("list", {"path": "C:\\O'Brien;$(danger)"}, "powershell")
        == "Get-ChildItem -Force -LiteralPath 'C:\\O''Brien;$(danger)'"
    )
    assert (
        shell_command("search", {"path": ".", "pattern": "it's $HOME"}, "powershell")
        == "Get-ChildItem -Recurse -File -LiteralPath '.' | Select-String -SimpleMatch -Pattern 'it''s $HOME'"
    )
    assert Config.load("examples/windows.toml").tool_shell == "powershell"
    with pytest.raises(ValueError, match="tool_shell"):
        Config.from_dict({"tool_shell": "unknown"})
