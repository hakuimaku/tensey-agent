import argparse
from importlib.metadata import version

from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="tensey-agent", description="Check local model configuration."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('tensey-agent')}"
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate the effective configuration",
    )
    args = parser.parse_args()
    if not args.check_config:
        parser.print_help()
        return

    try:
        load_config()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Configuration is valid.")
