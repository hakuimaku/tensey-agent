# Tensey Agent

Standalone Linux CLI for validating local model settings. Requires Python 3.12+
and has no third-party runtime dependencies.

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
(default `~/.config/tensey-agent/config.toml`). For example, to use an existing file:

```toml
[model]
path = "~/models/gemma-4-E2B-it-Q4_K_M.gguf"
```

Relative model and server paths start at `$XDG_DATA_HOME/tensey-agent`
(default `~/.local/share/tensey-agent`). The default model is Gemma 4 E2B IT
Q4_K_M in `models/`. The server path defaults to `bin/llama-server`.
State uses `$XDG_STATE_HOME/tensey-agent` (default `~/.local/state/tensey-agent`).
The runtime path is `$XDG_RUNTIME_DIR/tensey-agent` when the base is absolute.

`--check-config` checks TOML syntax, keys, types, paths and basic numeric ranges.
It does not create directories, check file availability, download models or run inference.

Run tests after installation with `python -m unittest discover -s tests`.

## License

[MIT](LICENSE)
