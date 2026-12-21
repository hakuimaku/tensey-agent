# Tensey Agent

Manage one local GGUF model with llama-server on Linux. Requires Python 3.12+
with no third-party Python runtime dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
tensey-agent --help
tensey-agent --version
tensey-agent --check-config
```

## Configuration

[config.example.toml](config.example.toml) contains the packaged defaults.
Override individual settings in `$XDG_CONFIG_HOME/tensey-agent/config.toml`
(default `~/.config/tensey-agent/config.toml`). To select an existing file, use

```toml
[model]
path = "~/models/another.gguf"
```

Relative paths start at `$XDG_DATA_HOME/tensey-agent`
(default `~/.local/share/tensey-agent`). Place the native Linux executable and
its matching shared libraries in `bin/` and the GGUF file in `models/`.
The defaults are `bin/llama-server` and `models/gemma-4-E2B-it-Q4_K_M.gguf`.
Nothing is downloaded automatically. `--check-config` checks TOML syntax,
keys, types, paths and basic numeric ranges. It does not create directories,
check file availability, download models or run inference.

## Runtime

Use a running systemd user manager with cgroup v2 memory controls,
`$XDG_RUNTIME_DIR` and readable CPU hwmon sensors (coretemp, k10temp or
zenpower). Tested with llama.cpp b12005 on CPU. GPU layers require a build
with an offload device.

```sh
tensey-agent doctor
tensey-agent start
tensey-agent status
tensey-agent restart
tensey-agent stop
```

`doctor` checks the GGUF header, executable, resources and port. `start`
waits for the managed listener to return a healthy response on `/health`.
The server binds to `127.0.0.1` (port 8090 by default) with one slot and no
web UI. Local processes can access the server without an API key.

Repeated starts reuse a healthy, matching service. After changing the model,
server binary, runtime or safety settings, run `restart`. It stops the current
instance before loading the replacement. `stop` works even with invalid TOML.
Lifecycle commands share a lock in `$XDG_RUNTIME_DIR/tensey-agent/`.

Startup requires available RAM above the configured reserve plus the GGUF
size. The service caps memory at the available RAM minus the reserve and
disables swap for its cgroup. A supervisor checks available RAM and CPU
temperature throughout startup and operation. A breached threshold or
unreadable sensor stops the service. Inspect failures with
`journalctl --user -u tensey-agent.service`.

Run tests after installation with `python -m unittest discover -s tests`.

## License

[MIT](LICENSE)
