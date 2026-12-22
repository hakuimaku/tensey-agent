import fcntl
import hashlib
import json
import math
import os
import tempfile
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


class ConfigError(ValueError):
    pass


class RevisionConflict(ConfigError):
    pass


_DESCRIPTIONS = {
    "model.path": "Local GGUF file. Relative paths use the application data directory.",
    "runtime.server_bin": "Native llama-server executable, relative to the data directory or absolute.",
    "runtime.port": "TCP port on 127.0.0.1.",
    "runtime.threads": "CPU threads for generation.",
    "runtime.gpu_layers": "Layers to offload to GPU. Zero selects CPU only.",
    "runtime.ctx_size": "Total context capacity in tokens for the single slot.",
    "runtime.batch_size": "Maximum logical batch size in tokens.",
    "runtime.startup_timeout": "Seconds allowed for the managed server to become ready.",
    "runtime.request_timeout": "Request deadline and server socket timeout in seconds.",
    "runtime.chat_template": "Template name or Jinja source. Empty selects the GGUF template.",
    "runtime.reasoning": "Whether the backend enables thinking.",
    "runtime.reasoning_format": "How the backend separates reasoning from answer text.",
    "runtime.reasoning_effort": "Thinking effort requested from the chat template.",
    "runtime.reasoning_budget": "Thinking token budget. -1 is uncapped within the output limit.",
    "inference.max_tokens": "Output tokens reserved before selecting context.",
    "inference.temperature": "Sampling temperature. Zero selects greedy decoding.",
    "inference.top_p": "Cumulative probability threshold for nucleus sampling.",
    "inference.top_k": "Number of top candidates. Zero disables the cutoff.",
    "inference.min_p": "Minimum probability relative to the most likely token.",
    "inference.repeat_penalty": "Repetition penalty multiplier. One is neutral.",
    "inference.seed": "Sampling seed. -1 selects a random seed.",
    "prompt.system": "System instruction for each request. Empty omits it.",
    "history.enabled": "Allow reading and saving turns with --conversation.",
    "history.max_context_tokens": "Maximum additional tokens for complete conversation turns.",
    "memory.enabled": "Include the shared profile in requests when it fits.",
    "memory.max_context_tokens": "Maximum additional tokens for the entire shared profile.",
    "safety.max_temperature": "CPU temperature warning threshold in degrees Celsius, reported by thermal status and ask.",
    "safety.temperature_warning_seconds": "Seconds at or above the threshold before warning, and below the recovery margin before clearing it.",
    "safety.min_available_ram_mb": "Available system RAM to keep in reserve, in MiB.",
}

_RULES = {
    "model.path": {"format": "gguf-path"},
    "runtime.server_bin": {"format": "executable-path"},
    "runtime.port": {"maximum": 65535},
    "runtime.gpu_layers": {"minimum": 0},
    "runtime.reasoning": {"enum": ["auto", "on", "off"]},
    "runtime.reasoning_format": {
        "enum": ["auto", "none", "deepseek", "deepseek-legacy"]
    },
    "runtime.reasoning_effort": {
        "enum": ["default", "minimal", "low", "medium", "high", "xhigh", "max"]
    },
    "runtime.reasoning_budget": {"minimum": -1},
    "inference.top_k": {"minimum": 0},
    "inference.seed": {"minimum": -1},
    "inference.temperature": {"minimum": 0},
    "inference.min_p": {"minimum": 0, "maximum": 1},
    "inference.top_p": {"minimum": 0, "maximum": 1},
    "inference.repeat_penalty": {"exclusive_minimum": 0},
}

with files("tensey_agent").joinpath("config.example.toml").open("rb") as _source:
    _DEFAULTS = tomllib.load(_source)


def _field(section: str, key: str, default: object) -> dict:
    name = f"{section}.{key}"
    kind = {str: "string", bool: "boolean", int: "integer", float: "number"}[
        type(default)
    ]
    field = {
        "type": kind,
        "default": default,
        "description": _DESCRIPTIONS[name],
        "restart_required": section in ("model", "runtime", "safety"),
    }
    if kind == "integer":
        field.update(minimum=1, maximum=2**63 - 1)
    field.update(_RULES.get(name, {}))
    return field


SCHEMA = {
    section: {key: _field(section, key, value) for key, value in settings.items()}
    for section, settings in _DEFAULTS.items()
}


def _validate(name: str, value: object, field: dict) -> None:
    kind = field["type"]
    if kind == "number":
        if (
            type(value) not in (int, float)
            or (type(value) is int and abs(value) >= 2**63)
            or not math.isfinite(value)
        ):
            raise ConfigError(f"{name} must be a finite number")
    elif type(value) is not type(field["default"]):
        raise ConfigError(f"{name} must be of type {kind}")
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ConfigError(f"Invalid Unicode in {name}") from error
        if "enum" in field and value not in field["enum"]:
            raise ConfigError(f"Invalid value for {name}")
        if "\0" in value and name != "prompt.system":
            raise ConfigError(f"NUL is not allowed in {name}")
        if "format" in field and not value.strip():
            raise ConfigError(f"{name} must be a non-empty file path")
        if field.get("format") == "gguf-path" and not value.lower().endswith(".gguf"):
            raise ConfigError("model.path must point to a .gguf file")
    if (
        ("minimum" in field and value < field["minimum"])
        or ("maximum" in field and value > field["maximum"])
        or ("exclusive_minimum" in field and value <= field["exclusive_minimum"])
    ):
        raise ConfigError(f"{name} is out of range")


def _merge(base: dict, changes: dict) -> dict:
    result = {section: values.copy() for section, values in base.items()}
    for section, settings in changes.items():
        if section not in SCHEMA or not isinstance(settings, dict):
            raise ConfigError(f"Expected a known configuration table: {section}")
        for key, value in settings.items():
            name = f"{section}.{key}"
            if key not in SCHEMA[section]:
                raise ConfigError(f"Unknown setting: {name}")
            _validate(name, value, SCHEMA[section][key])
            result.setdefault(section, {})[key] = value
    return result


def _resolve(values: dict) -> dict:
    config = {section: group.copy() for section, group in values.items()}
    data = xdg_paths().data_dir
    for section, key in (("model", "path"), ("runtime", "server_bin")):
        try:
            config[section][key] = str(data / Path(config[section][key]).expanduser())
        except RuntimeError as error:
            raise ConfigError(f"Cannot expand {section}.{key}") from error
    return config


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return None


def _revision(raw: bytes | None) -> str:
    return "missing" if raw is None else hashlib.sha256(raw).hexdigest()


def _snapshot(path: Path) -> tuple[str, dict, dict]:
    raw = _read(path)
    revision = _revision(raw)
    try:
        overrides = tomllib.loads((raw or b"").decode())
    except ValueError as error:
        raise ConfigError(f"{path}: {error}") from error
    return revision, overrides, _merge(_DEFAULTS, overrides)


def load_config() -> dict[str, dict]:
    return _resolve(_snapshot(xdg_paths().config_file)[2])


def _view(revision: str, values: dict) -> dict:
    effective = _resolve(values)
    return {
        "revision": revision,
        "values": values,
        "resolved_paths": {
            "model.path": effective["model"]["path"],
            "runtime.server_bin": effective["runtime"]["server_bin"],
        },
    }


def get_config() -> dict:
    revision, _, values = _snapshot(xdg_paths().config_file)
    return _view(revision, values)


def _serialize(overrides: dict) -> bytes:
    # Only validated scalar fields are writable. JSON strings and finite numbers
    # also work as TOML literals once the DEL control character is escaped.
    lines = []
    for section, values in overrides.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            literal = json.dumps(value, ensure_ascii=False, allow_nan=False).replace(
                "\x7f", "\\u007f"
            )
            lines.append(f"{key} = {literal}")
        lines.append("")
    text = "\n".join(lines)
    if tomllib.loads(text) != overrides:
        raise ConfigError("Cannot round-trip settings through TOML")
    return text.encode()


def _replace(path: Path, revision: str, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Lock the directory inode. Replacing the TOML file changes its inode.
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete_on_close=False
        ) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if path.is_symlink():
                raise ConfigError("Cannot replace a symlinked configuration")
            if _revision(_read(path)) != revision:
                raise RevisionConflict("Configuration changed. Read it again.")
            os.replace(stream.name, path)
    finally:
        os.close(directory)


def update_config(request: dict, *, write: bool) -> dict:
    if (
        not isinstance(request, dict)
        or set(request) != {"revision", "changes"}
        or not isinstance(request["revision"], str)
        or not isinstance(request["changes"], dict)
        or not any(request["changes"].values())
    ):
        raise ConfigError("Expected revision and non-empty changes")
    path = xdg_paths().config_file
    revision, overrides, values = _snapshot(path)
    if revision != request["revision"]:
        raise RevisionConflict("Configuration changed. Read it again.")
    updated = _merge(overrides, request["changes"])
    proposed = _merge(_DEFAULTS, updated)
    before, after = _resolve(values), _resolve(proposed)
    changed = [
        f"{s}.{k}" for s in SCHEMA for k in SCHEMA[s] if values[s][k] != proposed[s][k]
    ]
    restart = [
        f"{s}.{k}"
        for s in SCHEMA
        for k in SCHEMA[s]
        if SCHEMA[s][k]["restart_required"] and before[s][k] != after[s][k]
    ]
    if changed:
        data = _serialize(updated)
        if write:
            _replace(path, revision, data)
            revision = _revision(data)
    return {
        **_view(revision, proposed),
        "changed": changed,
        "restart_fields": restart,
        "restart_required": bool(restart),
    }
