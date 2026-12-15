import io
import json

import cmd2
import pytest

from progllm_sim.control import command_parsers, parse_line
from progllm_sim.repl import ControlRepl, run_repl


class RecordingClient:
    def __init__(self):
        self.lines = []

    def execute(self, line):
        self.lines.append(line)
        return {"command": line, "literal": "[red]世界[/red]"}


def application(script=""):
    client, stdout, stderr = RecordingClient(), io.StringIO(), io.StringIO()
    app = ControlRepl(client, stdin=io.StringIO(script), stdout=stdout, stderr=stderr)
    return app, client, stdout, stderr


def documents(text):
    result = []
    decoder = json.JSONDecoder()
    while text.strip():
        value, offset = decoder.raw_decode(text.lstrip())
        result.append(value)
        text = text.lstrip()[offset:]
    return result


@pytest.mark.smoke
def test_cmd2_script_history_and_literal_json_output():
    app, client, stdout, stderr = application("stats\nhelp requests\nhistory\nquit\nstats\n")
    assert isinstance(app, cmd2.Cmd)
    assert app.cmdloop() == 0
    assert client.lines == ["stats"]
    result = documents(stdout.getvalue())
    assert result[0]["literal"] == "[red]世界[/red]"
    assert "--limit" in result[1]["help"]
    assert result[2] == [{"id": 1, "command": "stats"}]
    assert stderr.getvalue() == ""
    assert app.persistent_history_file == ""


@pytest.mark.parametrize(
    "line",
    [
        'override next \'{"content":"literal ; # > | $(touch nope) [red]text[/red]"}\'',
        '"stats"',
        "requests --limit 2 --session 'a b'",
        'inject next \'{"status":503,"message":"first\\nsecond"}\'',
    ],
)
def test_cmd2_preserves_original_control_line_and_quoting(line):
    app, client, stdout, stderr = application()
    assert app.onecmd_plus_hooks(line) is False
    assert client.lines == [line]
    assert documents(stdout.getvalue())[0]["command"] == line
    assert parse_line(client.lines[0]) == parse_line(line)
    assert stderr.getvalue() == ""


@pytest.mark.parametrize(
    "line",
    [
        "Pause",
        "please pause",
        "requests --lim 2",
        "step -1",
        "quit extra",
        "exit extra",
        "help missing",
        "history -r 1",
        "history -o file.txt",
        "alias create s stats",
        "macro create m stats",
        "shell touch file.txt",
        "py print(1)",
        "run_script file.txt",
        "set debug true",
        "!touch file.txt",
        "@file.txt",
        "stats > file.txt",
        "stats | shell",
        "stats; pause",
        "stats # comment",
        "override next 'unclosed",
    ],
)
def test_cmd2_rejects_invalid_commands_before_control_http(line, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app, client, stdout, stderr = application()
    assert app.onecmd_plus_hooks(line) is False
    assert client.lines == []
    assert "error:" in stderr.getvalue()
    assert stdout.getvalue() == ""
    assert not (tmp_path / "file.txt").exists()


def test_cmd2_completion_uses_only_local_metadata():
    app, client, _, stderr = application()
    commands = app.complete("st", "st", 0, 2)
    assert {item.text for item in commands.items} == {"stats", "step"}
    flags = app.complete("--l", "requests --l", 9, 12)
    assert [item.text for item in flags.items] == ["--limit"]
    assert client.lines == [] and stderr.getvalue() == ""
    visible = set(app.get_visible_commands())
    assert visible == set(command_parsers()) | {"history", "quit", "exit"}
    assert not visible & {"shell", "py", "alias", "macro", "run_script", "set"}


def test_cmd2_aliases_cannot_change_control_dispatch():
    app, client, _, stderr = application()
    app.aliases["stats"] = "pause"
    app.aliases["bad"] = "stats"
    app.onecmd_plus_hooks("stats")
    app.onecmd_plus_hooks("bad")
    assert client.lines == ["stats"]
    assert "error:" in stderr.getvalue()


def test_cmd2_history_clear_is_local():
    app, client, stdout, stderr = application()
    app.onecmd_plus_hooks("stats")
    app.main_session.history.store_string("typed stats")
    app.onecmd_plus_hooks("history --clear")
    app.onecmd_plus_hooks("history")
    assert len(app.history) == 0
    assert app.main_session.history.get_strings() == []
    assert client.lines == ["stats"]
    assert documents(stdout.getvalue())[-2:] == [{"cleared": True}, []]
    assert stderr.getvalue() == ""


@pytest.mark.parametrize("script", ["", "stats\n", "exit\nstats\n"])
def test_cmd2_eof_and_exit_stop_without_extra_output(script):
    app, client, stdout, stderr = application(script)
    assert app.cmdloop() == 0
    assert client.lines == (["stats"] if script == "stats\n" else [])
    assert bool(stdout.getvalue()) == (script == "stats\n")
    assert stderr.getvalue() == ""


def test_single_command_mode_still_returns_json_and_error_code(capsys):
    client = RecordingClient()
    assert run_repl(client, "stats") == 0
    assert json.loads(capsys.readouterr().out)["command"] == "stats"

    class RejectedClient:
        def execute(self, line):
            raise ValueError("rejected")

    assert run_repl(RejectedClient(), "stats") == 2
    assert "error: rejected" in capsys.readouterr().err
