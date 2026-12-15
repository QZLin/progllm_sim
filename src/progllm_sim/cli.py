"""uv-friendly CLI, dual-port serving, validation, and independent REPL."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path

import uvicorn

from .api import create_api, create_control
from .config import Config
from .journal import Journal
from .repl import ControlClient, run_repl
from .runtime import Runtime


class ManagedServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        # One signal handler owns both listeners.
        yield


@contextlib.contextmanager
def shutdown_signals(loop, stop):
    """Use Python handlers: Windows event loops do not support add_signal_handler."""
    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):
        signals.append(signal.SIGBREAK)
    previous = {}

    def handle_signal(signum, frame):
        loop.call_soon_threadsafe(stop)

    try:
        for sig in signals:
            previous[sig] = signal.signal(sig, handle_signal)
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


async def serve(runtime: Runtime, args: argparse.Namespace) -> None:
    servers = [
        ManagedServer(
            uvicorn.Config(
                create_api(runtime),
                host=args.host,
                port=args.port,
                log_level=args.log_level,
                access_log=False,
            )
        )
    ]
    if not args.no_control:
        token = os.environ.get(args.control_token_env)
        servers.append(
            ManagedServer(
                uvicorn.Config(
                    create_control(runtime, token),
                    host=args.control_host,
                    port=args.control_port,
                    log_level=args.log_level,
                    access_log=False,
                )
            )
        )
    loop = asyncio.get_running_loop()

    def stop():
        for server in servers:
            server.should_exit = True

    with shutdown_signals(loop, stop):
        tasks = [asyncio.create_task(server.serve()) for server in servers]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            stop()
            # Paused API requests should not prevent clean server shutdown.
            async with runtime.control.condition:
                runtime.control.paused = False
                runtime.control.condition.notify_all()
            await asyncio.gather(*tasks)
        finally:
            stop()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Programmable LLM simulator (no tool execution)")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("serve", help="Serve the LLM API and separate control interface")
    p.add_argument("--config", type=Path, help="TOML (preferred), JSON or YAML config")
    p.add_argument("--db", default="simulator.sqlite3")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9901)
    p.add_argument("--control-host", default="127.0.0.1")
    p.add_argument("--control-port", type=int, default=9902)
    p.add_argument("--control-token-env", default="PROGLLM_CONTROL_TOKEN")
    p.add_argument("--no-control", action="store_true")
    p.add_argument("--log-level", choices=["error", "warning", "info", "debug"], default="info")
    p = subs.add_parser("repl", help="Connect a separate deterministic developer REPL")
    p.add_argument("--url", default="http://127.0.0.1:9902")
    p.add_argument("--token-env", default="PROGLLM_CONTROL_TOKEN")
    p.add_argument("--command", dest="repl_command", help="Run one REPL command and exit")
    p.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print JSON instead of human-readable output",
    )
    p = subs.add_parser("validate", help="Validate configuration and load all fixtures")
    p.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    if args.command == "repl":
        return run_repl(
            ControlClient(args.url, os.environ.get(args.token_env)),
            args.repl_command,
            json_output=args.json_output,
        )
    try:
        config = Config.load(args.config)
        if args.command == "validate":
            print(
                json.dumps(
                    {
                        "valid": True,
                        "mode": config.mode,
                        "rules": len(config.rules),
                        "sequences": len(config.sequences),
                    }
                )
            )
            return 0
        if not 1 <= args.port <= 65535 or not 1 <= args.control_port <= 65535:
            raise ValueError("Ports must be 1..65535")
        if (
            not args.no_control
            and args.host == args.control_host
            and args.port == args.control_port
        ):
            raise ValueError("API and control must use independent ports")
        journal = Journal(args.db)
        try:
            asyncio.run(serve(Runtime(config, journal), args))
        finally:
            journal.close()
        return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
