import argparse
import json
import signal
import sqlite3
import subprocess
import sys

from . import __version__, config, protocol, storage
from .inference import ask, memory_status
from .runtime import COMMANDS, manage


class Parser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        super().__init__(allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(message)


def _cancel(signum, frame):
    raise KeyboardInterrupt


def _ask(args: argparse.Namespace) -> None:
    signal.signal(signal.SIGTERM, _cancel)
    signal.signal(signal.SIGHUP, _cancel)
    if args.jsonl:
        protocol.send(event="start", conversation_id=args.conversation)
    prompt = sys.stdin.buffer.read().decode() if args.stdin else args.prompt

    def emit(channel: str, text: str) -> None:
        if args.jsonl:
            protocol.send(event="delta", channel=channel, text=text)
        elif channel == "content":
            protocol.write(text.encode())

    result = ask(prompt, emit, conversation_id=args.conversation)
    if args.jsonl:
        protocol.send(event="done", **result)
    elif result["memory"]["status"] in (
        "over_budget",
        "insufficient_context",
        "unavailable",
    ):
        reason = result["memory"]["status"].replace("_", " ")
        print(f"Shared memory skipped ({reason}).", file=sys.stderr)


def _identifier(text: str) -> int:
    value = int(text)
    if not 0 < value < 2**63:
        raise argparse.ArgumentTypeError("Expected a positive SQLite ID")
    return value


def _records(args: argparse.Namespace) -> dict:
    if args.command == "conversation":
        if args.action == "list":
            return {
                "conversations": [
                    {"id": key, "name": name} for key, name in storage.conversations()
                ]
            }
        if args.action == "create":
            return {"id": storage.create_conversation()}
        if args.action == "show":
            with storage.conversation(args.id) as (name, turns):
                return {
                    "id": args.id,
                    "name": name,
                    "turns": [
                        {"user": prompt, "assistant": answer}
                        for prompt, answer in turns
                    ],
                }
        if args.action == "rename":
            storage.rename_conversation(args.id, args.name)
            return {"id": args.id, "name": args.name}
        if args.action != "delete":
            raise ValueError("Unknown conversation action")
        storage.delete_conversation(args.id)
    else:
        if args.action == "status":
            return memory_status()
        if args.action == "list":
            return {
                "memories": [
                    {"id": key, "content": note} for key, note in storage.memories()
                ]
            }
        if args.action == "add":
            return {"id": storage.add_memory(args.content)}
        if args.action == "edit":
            storage.edit_memory(args.id, args.content)
            return {"id": args.id, "content": args.content}
        if args.action != "delete":
            raise ValueError("Unknown memory action")
        storage.delete_memory(args.id)
    return {"id": args.id, "deleted": True}


def _print_result(args: argparse.Namespace, data: dict) -> None:
    if args.command in COMMANDS:
        state = data["state"]
        if state == "ready":
            state = f"ready: {data['model_path']} (PID {data['pid']}, {data['host']}:{data['port']})"
        if args.command == "doctor":
            temperature = data["cpu_temperature_c"]
            thermal = f"{temperature:.1f} °C" if temperature is not None else "unknown"
            print(
                f"OK: {data['server_bin']}, {data['model_path']}, {data['available_ram_mb']} MiB available, "
                f"CPU {thermal}, {state}"
            )
        else:
            print(state)
    elif args.check_config:
        print("Configuration is valid.")
    elif args.action == "status":
        enabled = "on" if data["enabled"] else "off"
        print(f"Shared memory {enabled} · {data['entries']} entries")
        used = data["used_tokens"]
        budget = data["budget_tokens"]
        if used is None:
            reason = data["reason"].replace("_", " ")
            print(f"Token count unavailable ({reason}) · budget {budget}")
        elif data["over_budget_tokens"]:
            print(f"{used}/{budget} tokens · {data['over_budget_tokens']} over budget")
        else:
            print(f"{used}/{budget} tokens · {data['remaining_tokens']} remaining")
    elif args.action in ("create", "add"):
        print(data["id"])
    elif args.action == "list":
        for row in data.get("conversations", data.get("memories", [])):
            print(f"{row['id']}\t{row.get('name', row.get('content'))}")
    elif args.action == "show":
        print(f"{data['id']}\t{data['name']}")
        for turn in data["turns"]:
            print(f"user\t{turn['user']}\nassistant\t{turn['assistant']}")


def _unique(pairs: list) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            raise config.ConfigError(f"Duplicate JSON key: {key}")
        data[key] = value
    return data


def _config(action: str) -> dict:
    if action == "schema":
        return {"fields": config.SCHEMA}
    if action == "get":
        return config.get_config()
    try:
        request = json.loads(
            sys.stdin.buffer.read().decode(), object_pairs_hook=_unique
        )
    except (ValueError, RecursionError) as error:
        raise config.ConfigError(f"Invalid JSON: {error}") from error
    return config.update_config(request, write=action == "set")


def _parser() -> argparse.ArgumentParser:
    parser = Parser(
        prog="tensey-agent", description="Manage and query one local llama-server."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate the effective configuration",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write a v1 JSON result for a management command",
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
        help="stream versioned integration events",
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
    memories.add_parser("status", help="show the shared profile's token capacity")
    memories.add_parser("add").add_argument("content")
    edit = memories.add_parser("edit")
    edit.add_argument("id", type=_identifier)
    edit.add_argument("content")
    for group in (conversations, memories):
        group.add_parser("list")
        group.add_parser("delete").add_argument("id", type=_identifier)
    settings = commands.add_parser(
        "config", help="read or update settings as JSON"
    ).add_subparsers(dest="action", required=True)
    settings.add_parser("get")
    settings.add_parser("schema")
    for action in ("validate", "set"):
        settings.add_parser(action).add_argument(
            "--stdin", required=True, action="store_true"
        )
    return parser


def _code(error: Exception) -> str:
    if isinstance(error, protocol.AgentError):
        return error.code
    for kind, code in (
        (config.RevisionConflict, "revision_conflict"),
        (config.ConfigError, "invalid_config"),
        (protocol.NotFound, "not_found"),
        (protocol.RuntimeSetupError, "runtime_error"),
        (protocol.ContextOverflow, "context_overflow"),
        (ValueError, "invalid_request"),
        ((TimeoutError, subprocess.TimeoutExpired), "timeout"),
        (sqlite3.Error, "storage_error"),
        (OSError, "io_error"),
        (RuntimeError, "runtime_error"),
    ):
        if isinstance(error, kind):
            return code
    return "internal_error"


def _main() -> int:
    argv = sys.argv[1:]
    options = argv[: argv.index("--")] if "--" in argv else argv
    stream = "--jsonl" in options and options[:1] == ["ask"]
    machine = "--json" in options or options[:1] == ["config"]
    if "--json" in options:
        argv.remove("--json")
        argv.insert(0, "--json")
    try:
        parser = _parser()
        args = parser.parse_args(argv)
        machine = args.json or args.command == "config"
        stream = args.command == "ask" and args.jsonl
        if args.check_config and args.command:
            parser.error("--check-config cannot be combined with a command")
        if args.command == "ask":
            if args.json:
                parser.error("Use ask --jsonl for streamed responses")
            _ask(args)
            return 0
        if args.command == "config":
            result = _config(args.action)
        elif args.command in ("conversation", "memory"):
            result = _records(args)
        elif args.command:
            result = manage(args.command)
        elif args.check_config:
            config.load_config()
            result = {"valid": True}
        elif args.json:
            parser.error("A command is required")
        else:
            parser.print_help()
            return 0
        if machine:
            protocol.send(ok=True, data=result)
        else:
            _print_result(args, result)
        return 0
    except KeyboardInterrupt:
        return protocol.failure(
            "cancelled", "Cancelled", stream=stream, machine=machine
        )
    except (
        ValueError,
        RuntimeError,
        OSError,
        subprocess.TimeoutExpired,
        sqlite3.Error,
        ArithmeticError,
        LookupError,
        TypeError,
    ) as error:
        return protocol.failure(
            _code(error), str(error), stream=stream, machine=machine
        )


def main() -> None:
    try:
        raise SystemExit(_main())
    except protocol.OutputClosed:
        raise SystemExit(141) from None
