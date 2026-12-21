import argparse
import subprocess
from importlib.metadata import version

from .config import load_config
from .runtime import COMMANDS, manage


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tensey-agent", description="Manage one local llama-server."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('tensey-agent')}"
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--check-config",
        action="store_true",
        help="validate the effective configuration",
    )
    options.add_argument("command", nargs="?", choices=COMMANDS)
    args = parser.parse_args()
    try:
        if args.command:
            print(manage(args.command))
        elif args.check_config:
            load_config()
            print("Configuration is valid.")
        else:
            parser.print_help()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        if args.check_config:
            parser.error(str(error))
        parser.exit(1, f"{parser.prog}: {error}\n")
