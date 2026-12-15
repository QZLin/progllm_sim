"""Separate developer REPL, communicating exclusively over control HTTP."""

from __future__ import annotations

import json
import shlex
import sys
from typing import TextIO
import urllib.error
import urllib.request

import cmd2

from .control import HELP, CommandParser, command_parsers, parse_line


class ControlClient:
    def __init__(self, url: str = "http://127.0.0.1:9902", token: str | None = None):
        self.url = url.rstrip("/") + "/commands"
        self.token = token

    def execute(self, line: str) -> object:
        arguments = parse_line(line)
        headers = {"content-type": "application/json"}
        if self.token:
            headers["authorization"] = "Bearer " + self.token
        request = urllib.request.Request(
            self.url, json.dumps({"arguments": arguments}).encode(), headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=65) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                result = json.load(exc)
            except (ValueError, UnicodeDecodeError):
                raise ValueError(f"Control HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ValueError(f"Control connection failed: {exc}") from exc
        if not result.get("ok"):
            raise ValueError(result.get("error", "Control command rejected"))
        return result["result"]


class ControlRepl(cmd2.Cmd):
    """cmd2 frontend with strict control parsing and process-local command history."""

    local_commands = {"help", "history", "quit", "exit", "_eof"}

    def __init__(
        self,
        client: ControlClient,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ):
        self.client = client
        self.control_parsers = command_parsers()
        self.error_stream = stderr if stderr is not None else sys.stderr
        super().__init__(
            stdin=stdin,
            stdout=stdout,
            allow_cli_args=False,
            allow_clipboard=False,
            allow_redirection=False,
            auto_load_commands=False,
            auto_suggest=False,
            suggest_similar_command=False,
            include_py=False,
            include_ipy=False,
            shortcuts={},
            terminators=[],
        )
        # Register cmd2 first, then remove its shell, alias, macro, editor, and scripts.
        # CLI/startup scripts are disabled, so none can execute during initialization.
        for name in dir(cmd2.Cmd):
            if name.startswith("do_") and name[3:] not in self.local_commands:
                setattr(self, name, None)
        self.prompt = "sim-control> "
        self.intro = (
            "progllm-sim control REPL (cmd2). Type help for explicit commands; quit to exit."
            if self.stdin.isatty()
            else ""
        )
        self.exclude_from_history.extend(["help", "quit", "exit"])

    def _parse(self, line: str) -> list[str]:
        tokens = shlex.split(line)
        if not tokens:
            return tokens
        name = tokens[0]
        if name not in self.local_commands:
            return parse_line(line)
        parser = CommandParser(prog=name, add_help=False)
        if name == "help":
            parser.add_argument(
                "command",
                nargs="?",
                choices=sorted((set(self.control_parsers) | self.local_commands) - {"_eof"}),
            )
        elif name == "history":
            parser.add_argument("--clear", action="store_true")
        parser.parse_args(tokens[1:])
        return tokens

    def _error(self, exc: ValueError) -> None:
        self.last_result = False
        self.error_stream.write(f"error: {exc}\n")
        self.error_stream.flush()

    def _output(self, result: object) -> None:
        self.last_result = result
        # Plain JSON: no Rich markup interpretation or terminal-width wrapping.
        self.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        self.stdout.flush()

    def onecmd_plus_hooks(
        self,
        line: str,
        *,
        add_to_history: bool = True,
        raise_keyboard_interrupt: bool = False,
        py_bridge_call: bool = False,
    ) -> bool:
        if not line.strip():
            return False
        try:
            self._parse(line)
        except ValueError as exc:
            self._error(exc)
            return False
        return super().onecmd_plus_hooks(
            line,
            add_to_history=add_to_history,
            raise_keyboard_interrupt=raise_keyboard_interrupt,
            py_bridge_call=py_bridge_call,
        )

    def _input_line_to_statement(self, line: str) -> cmd2.Statement:
        # Adapt the canonical parser to cmd2 without alias, comment, or redirect expansion.
        tokens = self._parse(line)
        return cmd2.Statement(shlex.join(tokens[1:]), raw=line, command=tokens[0])

    def _execute_control(self, statement: cmd2.Statement) -> None:
        try:
            self._output(self.client.execute(statement.raw))
        except ValueError as exc:
            self._error(exc)

    def do_help(self, statement: cmd2.Statement) -> None:
        tokens = self._parse(statement.raw)
        if len(tokens) == 1:
            self._output(
                {
                    "help": HELP
                    + "REPL-only: help [COMMAND], history [--clear]. Tab completes command names and flags; arrows navigate history.\n"
                }
            )
        else:
            name = tokens[1]
            text = (
                self.control_parsers[name].format_help()
                if name in self.control_parsers
                else "history [--clear]"
                if name == "history"
                else "help [COMMAND]"
                if name == "help"
                else name
            )
            self._output({"help": text})

    def do_history(self, statement: cmd2.Statement) -> None:
        if "--clear" in self._parse(statement.raw)[1:]:
            self.history.clear()
            self.main_session.history.clear()
            self._output({"cleared": True})
        else:
            self._output(
                [{"id": index, "command": item.raw} for index, item in enumerate(self.history, 1)]
            )

    def do_quit(self, statement: cmd2.Statement) -> bool:
        return True

    do_exit = do_quit
    do__eof = do_quit

    def _complete_control(self, text: str, line: str, begidx: int, endidx: int):
        name = line.lstrip().split()[0]
        return self.basic_complete(
            text, line, begidx, endidx, self.control_parsers[name]._option_string_actions
        )

    def complete_help(self, text: str, line: str, begidx: int, endidx: int):
        return self.basic_complete(
            text,
            line,
            begidx,
            endidx,
            sorted((set(self.control_parsers) | self.local_commands) - {"_eof"}),
        )

    def complete_history(self, text: str, line: str, begidx: int, endidx: int):
        return self.basic_complete(text, line, begidx, endidx, ["--clear"])


def _control_command(name: str):
    def execute(self: ControlRepl, statement: cmd2.Statement) -> None:
        self._execute_control(statement)

    execute.__name__ = f"do_{name}"
    execute.__doc__ = f"Run the validated {name} control command."
    return execute


for _name in command_parsers():
    if _name not in ControlRepl.local_commands:
        setattr(ControlRepl, f"do_{_name}", _control_command(_name))
        setattr(ControlRepl, f"complete_{_name}", ControlRepl._complete_control)


def run_repl(client: ControlClient, command: str | None = None) -> int:
    if command is not None:
        try:
            print(json.dumps(client.execute(command), ensure_ascii=False, indent=2))
            return 0
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    return ControlRepl(client).cmdloop()
