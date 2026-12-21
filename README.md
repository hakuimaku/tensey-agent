# Tensey Agent

Query one local GGUF model with llama-server on Linux. Requires Python 3.12+
with no third-party Python runtime dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
tensey-agent --help
tensey-agent --version
tensey-agent --check-config
```

## Ask

```sh
tensey-agent ask "Xin chào"
tensey-agent ask "What is Linux?"
printf '%s' 'Hãy giới thiệu về Linux.' | tensey-agent ask --stdin --jsonl
```

Each invocation sends a single prompt. `ask` starts the managed server if
needed and leaves it running for the next request. Run `tensey-agent stop`
to release it. A busy slot, concurrent operation or mismatched runtime fails
immediately. Use Ctrl+C to cancel a request.

Text mode streams `delta.content` as UTF-8 without adding a newline. JSONL
mode writes one original backend JSON chunk per line, including any separate
reasoning and usage fields. SSE framing and the `[DONE]` marker are omitted.
Errors go to stderr. Check the exit code before treating partial output as
complete.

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
Nothing is downloaded automatically. `--check-config` validates TOML settings
without starting a service or checking local files.

`[prompt].system` and all `[inference]` settings apply to the next request.
The client sends the same messages and sampling options to the backend's
`/v1/chat/completions/input_tokens` and `/v1/chat/completions` endpoints.
It rejects requests when the templated input plus `max_tokens` exceeds
`runtime.ctx_size`. Context shifting is disabled.

In `[runtime]`, an empty `chat_template` uses the GGUF template. You can
supply a template name or inline Jinja. `reasoning` defaults to `"off"` and
also accepts `"on"` and `"auto"`. The server accepts `reasoning_format`,
`reasoning_effort` and `reasoning_budget` at startup. Their effect depends
on the chosen template and model. A budget of -1 leaves thinking uncapped
within the overall token limit.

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
Lifecycle commands and requests share a lock in `$XDG_RUNTIME_DIR/tensey-agent/`.

After startup, `request_timeout` sets a deadline in seconds for token counting
and streaming together. On interruption the client disconnects and waits up
to two seconds for `/slots` to report idle. If it cannot confirm release, it
stops the service only if the original managed instance still owns it.

Startup requires available RAM above the configured reserve plus the GGUF
size. The service caps memory at the available RAM minus the reserve and
disables swap for its cgroup. A supervisor checks available RAM and CPU
temperature throughout startup and operation. A breached threshold or
unreadable sensor stops the service. Inspect failures with
`journalctl --user -u tensey-agent.service`.

Run tests after installation with `python -m unittest discover -s tests`.

## License

[MIT](LICENSE)
