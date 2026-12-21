import math
import os
import tomllib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    config_file: Path
    data_dir: Path
    state_dir: Path
    runtime_dir: Path | None


def xdg_paths() -> Paths:
    home = Path.home()

    def directory(variable: str, fallback: str) -> Path:
        base = Path(os.environ.get(variable, ""))
        return (base if base.is_absolute() else home / fallback) / "tensey-agent"

    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", ""))
    return Paths(
        config_file=directory("XDG_CONFIG_HOME", ".config") / "config.toml",
        data_dir=directory("XDG_DATA_HOME", ".local/share"),
        state_dir=directory("XDG_STATE_HOME", ".local/state"),
        runtime_dir=runtime / "tensey-agent" if runtime.is_absolute() else None,
    )


def _validate(name: str, value: object, default: object) -> None:
    # tomllib can decode integers beyond TOML's signed 64-bit range.
    if type(value) is int and not -(2**63) <= value < 2**63:
        raise ValueError(f"{name} is out of range")
    if isinstance(default, float):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name in ("inference.top_p", "inference.min_p") and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
        if value < 0 or (name == "inference.repeat_penalty" and value == 0):
            raise ValueError(f"Invalid value for {name}")
    elif type(value) is not type(default):
        # TOML booleans must never pass as integer settings.
        raise ValueError(f"{name} must be of type {type(default).__name__}")
    elif isinstance(value, str) and name.startswith("runtime."):
        choices = {
            "runtime.reasoning": ("auto", "on", "off"),
            "runtime.reasoning_format": ("auto", "none", "deepseek", "deepseek-legacy"),
            "runtime.reasoning_effort": (
                "default",
                "minimal",
                "low",
                "medium",
                "high",
                "xhigh",
                "max",
            ),
        }
        if "\0" in value or (name in choices and value not in choices[name]):
            raise ValueError(f"Invalid value for {name}")
    elif type(value) is int:
        minimum = {
            "runtime.gpu_layers": 0,
            "runtime.reasoning_budget": -1,
            "inference.top_k": 0,
            "inference.seed": -1,
        }.get(name, 1)
        if value < minimum or (name == "runtime.port" and value > 65535):
            raise ValueError(f"{name} is out of range")


def _data_path(name: str, value: str, data_dir: Path) -> str:
    if not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a non-empty file path")
    try:
        return str(data_dir / Path(value).expanduser())
    except RuntimeError as error:
        raise ValueError(f"Cannot expand {name}") from error


def load_config() -> dict[str, dict]:
    """Apply optional per-key overrides to the packaged TOML defaults."""
    paths = xdg_paths()
    with files("tensey_agent").joinpath("config.example.toml").open("rb") as source:
        config = tomllib.load(source)

    try:
        with paths.config_file.open("rb") as source:
            overrides = tomllib.load(source)
    except FileNotFoundError:
        if paths.config_file.is_symlink():
            raise
        overrides = {}
    except ValueError as error:
        raise ValueError(f"{paths.config_file}: {error}") from error

    for section, settings in overrides.items():
        if section not in config or not isinstance(settings, dict):
            raise ValueError(f"Expected a known configuration table: {section}")
        for key, value in settings.items():
            if key not in config[section]:
                raise ValueError(f"Unknown setting: {section}.{key}")
            _validate(f"{section}.{key}", value, config[section][key])
            config[section][key] = value

    for section, key in (("model", "path"), ("runtime", "server_bin")):
        config[section][key] = _data_path(
            f"{section}.{key}", config[section][key], paths.data_dir
        )
    if not config["model"]["path"].lower().endswith(".gguf"):
        raise ValueError("model.path must point to a .gguf file")
    return config
