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


def application(script="", *, json_output=True):
    client, stdout, stderr = RecordingClient(), io.StringIO(), io.StringIO()
    app = ControlRepl(
        client, stdin=io.StringIO(script), stdout=stdout, stderr=stderr, json_output=json_output
    )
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
    assert run_repl(client, "stats", json_output=True) == 0
    assert json.loads(capsys.readouterr().out)["command"] == "stats"

    class RejectedClient:
        def execute(self, line):
            raise ValueError("rejected")

    assert run_repl(RejectedClient(), "stats") == 2
    assert "error: rejected" in capsys.readouterr().err


@pytest.mark.smoke
def test_human_help_is_local_grouped_and_has_examples():
    app, client, stdout, stderr = application("help\nhelp override\nquit\n", json_output=False)
    assert app.cmdloop() == 0
    text = stdout.getvalue()
    assert "Inspect interactions\n" in text
    assert "Control processing\n" in text
    assert "usage: override target value" in text
    assert "TARGET: next | request:ID | session:ID" in text
    assert "Example:\n  override next" in text
    assert "\\n" not in text
    assert not text.startswith("{")
    assert client.lines == [] and stderr.getvalue() == ""


def test_default_output_renders_tables_details_and_literal_bodies():
    from progllm_sim.repl_display import format_output

    rows = [
        {"id": 1, "session": "世界", "status": 200},
        {"id": 2, "session": "test", "status": 503},
    ]
    text = format_output(rows)
    assert "ID  SESSION  STATUS\n" in text
    assert "世界" in text and "503" in text
    body = "[red]世界[/red]\n" + "x" * 200 + '\n{"message": "original JSON"}'
    text = format_output({"response_body": body, "decision": {"confidence": 0.75}, "waiting": []})
    assert "response body:\n  [red]世界[/red]\n  " + "x" * 200 in text
    assert '  {"message": "original JSON"}' in text
    assert "decision:\n  confidence: 0.75" in text
    assert "waiting:\n  (none)" in text
    assert "\\n" not in text


def test_human_terminal_controls_are_escaped_and_json_remains_exact():
    from progllm_sim.repl_display import format_output

    data = {"body": "\x1b[2Jraw\rtext\x00", "paused": True, "missing": None}
    text = format_output(data)
    assert "body: \\x1b[2Jraw\\x0dtext\\x00" in text
    assert "paused: yes" in text
    assert "\x1b" not in text
    assert json.loads(format_output(data, json_output=True)) == data


def test_human_history_and_single_command_help(capsys):
    app, client, stdout, stderr = application(
        "stats\nhistory\nhistory --clear\nhistory\nquit\n", json_output=False
    )
    app.cmdloop()
    text = stdout.getvalue()
    assert "command: stats" in text and "[red]世界[/red]" in text
    assert "ID  COMMAND" in text and "cleared: yes" in text and "(none)" in text
    assert client.lines == ["stats"] and stderr.getvalue() == ""
    assert run_repl(client, "help requests") == 0
    assert "usage: requests" in capsys.readouterr().out
    assert client.lines == ["stats"]
