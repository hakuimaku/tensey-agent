import argparse
import os
import signal
import subprocess
import sys
from importlib.metadata import version

from .config import load_config
from .inference import ask
from .runtime import COMMANDS, manage


def _cancel(signum, frame):
    raise KeyboardInterrupt


def _ask(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGTERM, _cancel)
    signal.signal(signal.SIGHUP, _cancel)
    prompt = sys.stdin.buffer.read().decode() if args.stdin else args.prompt

    def emit(raw: bytes, content: str) -> None:
        data = raw + b"\n" if args.jsonl else content.encode()
        # A blocked pipe must not leave buffered data to flush after cancellation.
        while data:
            data = data[os.write(sys.stdout.fileno(), data) :]

    ask(prompt, emit)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tensey-agent", description="Manage and query one local llama-server."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('tensey-agent')}"
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate the effective configuration",
    )
    commands = parser.add_subparsers(dest="command")
    for name in COMMANDS:
        commands.add_parser(name)
    query = commands.add_parser("ask", help="stream a response to one prompt")
    source = query.add_mutually_exclusive_group(required=True)
    source.add_argument("prompt", nargs="?")
    source.add_argument(
        "--stdin", action="store_true", help="read a UTF-8 prompt from stdin"
    )
    query.add_argument(
        "--jsonl",
        action="store_true",
        help="write each backend JSON chunk on its own line",
    )
    args = parser.parse_args()
    if args.check_config and args.command:
        parser.error("--check-config cannot be combined with a command")
    try:
        if args.command == "ask":
            _ask(args)
        elif args.command:
            print(manage(args.command))
        elif args.check_config:
            load_config()
            print("Configuration is valid.")
        else:
            parser.print_help()
    except KeyboardInterrupt:
        parser.exit(130, "Cancelled\n")
    except BrokenPipeError:
        parser.exit(141)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        if args.check_config:
            parser.error(str(error))
        parser.exit(1, f"{parser.prog}: {error}\n")
