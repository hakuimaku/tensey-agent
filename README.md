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

To run directly from a source tree with the system interpreter, use
`python3 -I -B src/tensey_agent` in place of `tensey-agent`. For example,
`python3 -I -B src/tensey_agent config schema` works without installation.
The supervisor uses the same package location. Stop a running service
before switching package locations or updating its source.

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

Text mode writes only the answer as UTF-8 without adding a newline. Errors
go to stderr. Use `ask --jsonl` for separate content and reasoning deltas,
token counts, history status and a final `done`, `error` or `cancelled` event.
A client can display the partial text of a cancelled response in the current
view. Cancellation during the main completion leaves the history unchanged.

## Integration

Use `--json` on runtime, conversation and memory commands. Configuration
commands always return JSON. See [Integration protocol v1](PROTOCOL.md) for
the complete event, response, error and configuration contracts.

The shared memory UI guide covers capacity display, request-level status and
the confirmation flow. [Shared memory UI](PROTOCOL.md#shared-memory-ui)

```sh
tensey-agent status --json
tensey-agent conversation list --json
tensey-agent memory list --json
tensey-agent config get
tensey-agent config schema
tensey-agent config validate --stdin < changes.json
tensey-agent config set --stdin < changes.json
```

Use the revision from `config get` and a nested `changes` object in
`changes.json`. Saving a change rewrites the TOML overrides without comments
or custom formatting. The runtime stays running until explicitly restarted.

## Conversations and memory

```sh
id=$(tensey-agent conversation create)
tensey-agent conversation rename "$id" "Linux setup"
tensey-agent ask --conversation "$id" "My workstation is named Orion."
tensey-agent ask --conversation "$id" "What is my workstation called?"
tensey-agent conversation list
tensey-agent conversation show "$id"
tensey-agent conversation delete "$id"
```

Only `ask --conversation ID` saves turns. The prompt and assistant text are
stored together after the backend sends `finish_reason=stop` and `[DONE]`.
Empty, interrupted, failed or token-limited responses are excluded. Separate
reasoning fields are never saved.

For an empty conversation named `Untitled`, the model writes a short title
in the user's language before answering, in the same generation. The first
line counts toward the output budget and is separated from the answer.
If the model omits a valid title, the beginning of your prompt can appear
in the conversation list. Names are limited to 80 characters when generated
automatically. Rename an empty conversation before sending to choose your
own title. A manual rename during generation also takes precedence.

```sh
note=$(tensey-agent memory add "I use Arch Linux")
tensey-agent memory list
tensey-agent memory edit "$note" "I use Arch Linux on Orion"
tensey-agent memory status
tensey-agent ask "Which Linux distribution do I use?"
tensey-agent memory delete "$note"
```

Manually entered notes form a shared profile across conversations, including
standalone prompts. The model receives the entire profile as reference data
when it fits within `memory.max_context_tokens` (512 by default) and the
available context. If either limit is exceeded, the request proceeds without
the profile and reports the reason. Keep notes short and relevant to requests
where you want the model to use them.

`memory status` reports the profile's token capacity using a fixed reference
request and the running model's chat template. It reports an unavailable count
when the tokenizer cannot be reached. The command never starts the runtime.
Add, edit and delete work offline, including when the profile exceeds its
token budget. `ask --jsonl` reports whether the profile was included and its
actual cost on that request, which can differ from the reference count.
The shared profile includes a reference wrapper that also costs tokens.
Small budgets may leave room for only a short note. The answer can still
omit a fact or use it incorrectly after the profile is included.

To ask the model to propose a change, opt in for that turn and give a direct
request. For an update or deletion, include text that identifies the current
note. For an add or update, include the new fact verbatim.

```sh
tensey-agent ask --propose-memory "Remember this fact: I use Arch Linux."
tensey-agent memory confirm PROPOSAL_ID
```

The CLI shows the current and proposed notes and projected profile size on
stderr. Confirm the change within five minutes or dismiss it with
`tensey-agent memory reject PROPOSAL_ID`. Confirmation checks the latest
profile and budget again before saving one change. It may need the running
model's tokenizer and never starts the model. Changes to the stored profile
require a fresh proposal. In JSONL, use the structured proposal and the
confirmation result to determine what was saved.

The two SQLite files, `history.sqlite3` and `memory.sqlite3`, contain plain
text under `$XDG_STATE_HOME/tensey-agent` (default
`~/.local/state/tensey-agent`). Deleting a conversation removes its turns
and leaves notes intact. With `history.enabled = false`, `ask` rejects
`--conversation`. With `memory.enabled = false`, it omits the profile and
disables conversational proposals and confirmation. Manual memory commands
remain available.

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
It reserves `max_tokens` for output and counts the system prompt and current
user message first. If these alone exceed `runtime.ctx_size`, the request
fails without truncation. The whole profile is considered before history.
Whole turns are then added newest first up to `history.max_context_tokens`
and the remaining context. Both limits include the extra tokens measured
after template expansion. The final message order is system prompt with the
profile, history in chronological order, then the unchanged user prompt.
Context shifting is disabled.

In `[runtime]`, an empty `chat_template` uses the GGUF template. You can
supply a template name or inline Jinja. `reasoning` defaults to `"off"` and
also accepts `"on"` and `"auto"`. The server accepts `reasoning_format`,
`reasoning_effort` and `reasoning_budget` at startup. Their effect depends
on the chosen template and model. A budget of -1 leaves thinking uncapped
within the overall token limit.

## Runtime

Use a running systemd user manager with cgroup v2 memory controls,
`$XDG_RUNTIME_DIR` and readable CPU hwmon sensors (coretemp, k10temp or
zenpower). Verified Stop uses Linux process descriptors (kernel 5.3 or newer).
Tested with llama.cpp b12005 on CPU. GPU layers require a build
with an offload device.

```sh
tensey-agent doctor
tensey-agent start
tensey-agent status
tensey-agent restart
tensey-agent stop
tensey-agent thermal status --json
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
size and at least one readable CPU temperature. The service caps memory at
the available RAM minus the reserve and disables swap for its cgroup. The
supervisor stops the service if available RAM drops to the reserve.

`safety.max_temperature` is the CPU warning threshold (82 °C by default).
The supervisor samples CPU hwmon channels every 250 ms. A reading at or above
the threshold records the peak and becomes a warning after
`safety.temperature_warning_seconds` (3 seconds by default) of consecutive
high readings. The warning clears after the same time at least 2 °C below
the threshold. Missing temperature readings are reported as unknown. A driver
critical alarm is reported immediately and prompts the user to stop the model.
Thermal warnings allow the server to continue running.

Read thermal transitions and runtime failures with
`journalctl --user -u tensey-agent.service`. `thermal status --json` reports
the live runtime's verified sample, peak, warning threshold, duration and
sensor source. It works during inference and reports `unknown` when data is
stale or unavailable. Use `ask --jsonl --thermal-events` to receive thermal
transitions in a stream. The [integration protocol](PROTOCOL.md) describes
the status fields and event ordering.

Interactive `ask` prints thermal warnings on stderr. To stop during a
request, type `stop` followed by Enter on its foreground controlling
terminal, or run `tensey-agent stop` from another terminal. The latter also
works for an idle model. Stop cancels the active CLI request, waits for slot
cleanup and lifecycle lock release, then stops the same managed runtime.
If the runtime changed or shutdown cannot be confirmed, Stop reports the
failure. Unfinished turns are discarded. With piped input, the CLI reads the
prompt through EOF before accepting commands from the controlling terminal.
Without a terminal, run `tensey-agent stop` separately.

Run tests after installation with `python -m unittest discover -s tests`.

## License

[MIT](LICENSE)
