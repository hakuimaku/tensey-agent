import argparse
import os
import signal
import sqlite3
import subprocess
import sys
from importlib.metadata import version

from . import storage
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

    ask(prompt, emit, conversation_id=args.conversation)


def _identifier(text: str) -> int:
    value = int(text)
    if not 0 < value < 2**63:
        raise argparse.ArgumentTypeError("Expected a positive SQLite ID")
    return value


def _records(args: argparse.Namespace) -> None:
    if args.action == "list":
        rows = (
            storage.conversations()
            if args.command == "conversation"
            else storage.memories()
        )
        for key, value in rows:
            print(f"{key}\t{value}")
    elif args.command == "conversation":
        if args.action == "create":
            print(storage.create_conversation())
        elif args.action == "show":
            with storage.conversation(args.id) as (name, turns):
                print(f"{args.id}\t{name}")
                for prompt, answer in turns:
                    print(f"user\t{prompt}\nassistant\t{answer}")
        elif args.action == "rename":
            storage.rename_conversation(args.id, args.name)
        elif args.action == "delete":
            storage.delete_conversation(args.id)
    elif args.action == "add":
        print(storage.add_memory(args.content))
    elif args.action == "edit":
        storage.edit_memory(args.id, args.content)
    elif args.action == "delete":
        storage.delete_memory(args.id)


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
    query.add_argument(
        "--conversation",
        type=_identifier,
        metavar="ID",
        help="continue a saved conversation",
    )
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
    conversations = commands.add_parser(
        "conversation", help="manage saved conversations"
    ).add_subparsers(dest="action", required=True)
    conversations.add_parser("create")
    conversations.add_parser("show").add_argument("id", type=_identifier)
    rename = conversations.add_parser("rename")
    rename.add_argument("id", type=_identifier)
    rename.add_argument("name")
    memories = commands.add_parser(
        "memory", help="manage notes shared across conversations"
    ).add_subparsers(dest="action", required=True)
    memories.add_parser("add").add_argument("content")
    edit = memories.add_parser("edit")
    edit.add_argument("id", type=_identifier)
    edit.add_argument("content")
    for group in (conversations, memories):
        group.add_parser("list")
        group.add_parser("delete").add_argument("id", type=_identifier)
    args = parser.parse_args()
    if args.check_config and args.command:
        parser.error("--check-config cannot be combined with a command")
    try:
        if args.command == "ask":
            _ask(args)
        elif args.command in ("conversation", "memory"):
            _records(args)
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
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        subprocess.TimeoutExpired,
    ) as error:
        if args.check_config:
            parser.error(str(error))
        parser.exit(1, f"{parser.prog}: {error}\n")
