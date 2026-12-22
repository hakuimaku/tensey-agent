# Integration protocol v1

Run one `tensey-agent` process per operation. Pass arguments directly and read
UTF-8 from stdout. Use `--stdin` and close stdin after the prompt or JSON
object. Check `version` and the process exit status. Help and version flags
are for interactive use.

## Command responses

Runtime, conversation and memory commands accept `--json` before or after
the command. All `config` commands use JSON by default. Each invocation
returns one object on one line. For example, `tensey-agent status --json`
can return either of the following on separate invocations.

```json
{"version":1,"ok":true,"data":{"state":"stopped"}}
```

```json
{"version":1,"ok":false,"error":{"code":"busy","message":"Another runtime operation is in progress","exit_code":5}}
```

Use `error.code` for decisions. The message is for display and can change.

| Command with `--json` | Successful `data` |
| --- | --- |
| `status`, `start`, `restart`, `stop` | `{"state":"stopped"}` or `{"state":"ready","pid":123,"model_path":"/models/chat.gguf","host":"127.0.0.1","port":8090}` |
| `doctor` | Same state fields plus `model_path`, `server_bin`, `available_ram_mb` (MiB) and `cpu_temperature_c` (null when no valid CPU sample is available) |
| `thermal status` | Thermal snapshot for the current managed runtime |
| `--check-config` | `{"valid":true}` |
| `conversation create`, `memory add TEXT` | `{"id":1}` |
| `conversation list` | `{"conversations":[{"id":1,"name":"Untitled"}]}` |
| `conversation show ID` | `{"id":1,"name":"Untitled","turns":[{"user":"Hello","assistant":"Hi"}]}` |
| `conversation rename ID NAME` | `{"id":1,"name":"Linux"}` |
| `memory list` | `{"memories":[{"id":1,"content":"I use Linux"}]}` |
| `memory status` | `{"enabled":true,"status":"ready","entries":1,"budget_tokens":512,"used_tokens":63,"remaining_tokens":449,"over_budget_tokens":0,"reason":null}` |
| `memory edit ID TEXT` | `{"id":1,"content":"I use Linux"}` |
| `conversation delete ID`, `memory delete ID` | `{"id":1,"deleted":true}` |
| `memory confirm PROPOSAL_ID` | `{"status":"committed","proposal_id":"...","operation":"add","memory_id":1,"budget_tokens":512,"used_tokens":63}` |
| `memory reject PROPOSAL_ID` | `{"status":"rejected","proposal_id":"..."}` |

IDs are positive integers. Lists show newest records first. Turns are in
chronological order. Empty lists and conversations have empty arrays.

`memory status --json` measures the entire shared profile against the
configured budget, using the current system prompt, a fixed user prompt and
the running model's chat template. `status` is `ready`, `over_budget` or
`unavailable`. An empty profile has zero cost even when the model is stopped.
When measurement is unavailable, `used_tokens`, `remaining_tokens` and
`over_budget_tokens` are null and `reason` names the cause, for example
`runtime_stopped`, `restart_required`, `busy` or `tokenizer_unavailable`.
`enabled` controls inclusion in requests independently of capacity. The
command never starts the model. List, add, edit and delete run offline.

An empty conversation named `Untitled` is named when its first turn commits.
The same completion supplies the title and answer. A valid initial `TITLE:`
line is excluded from content deltas and the stored answer. Usage includes
the title tokens. If the header is missing or invalid, the name comes from
the prompt. Automatic names use up to 80 characters with whitespace collapsed.
Read `name` through `conversation list` or `conversation show` after
`history_saved: true`. There is no separate title event.

## Thermal status and Stop

`tensey-agent thermal status --json` reads the supervisor snapshot without
taking the lifecycle lock or starting the model. The sample must match the
current supervisor's PID and runtime token and be at most two seconds old.

`data.state` is `normal`, `pending`, `warning` or `unknown`. Temperatures
are in degrees Celsius in `temperature_c`, `peak_c` and
`warning_threshold_c`. `duration_seconds` is the observed time continuously
at or above the warning threshold. `timestamp` is Unix time in seconds.
`sensor`, `peak_sensor`, `warning_sensor` and `critical_sensor` identify the
respective channels, with fields `driver`, `device`, `input`, `label`,
`temperature_c` and `critical_alarm`. `sensors` lists all sampled channels.
The snapshot also includes `runtime_token`, `supervisor_pid` and
`sampled_at_monotonic`. The last value is monotonic time in seconds.

Unavailable measurements and sources are null. `reason` is null for usable
thermal readings or a code such as `sensor_unavailable`, `runtime_stopped`,
`runtime_unverified`, `runtime_changed`, `snapshot_unavailable`,
`snapshot_invalid` or `snapshot_stale` for an unknown state. A critical
alarm can still be reported when the channel's numeric reading is missing.

`tensey-agent stop --json` works for an idle model and for a running `ask`.
If a request is active, Stop asks that request to cancel, waits for it to
release the lifecycle lock, and verifies the original runtime again before
stopping it. A successful reply contains `{"state":"stopped"}` only after
shutdown is confirmed. A replacement runtime or an unconfirmed shutdown
produces an error. Stop never starts a model.

## Streaming

Run `tensey-agent ask --jsonl [--conversation ID]` with a prompt argument
or `--stdin`. Read complete lines as they arrive. Each line is one JSON object.

```jsonl
{"version":1,"event":"start","conversation_id":1}
{"version":1,"event":"delta","channel":"reasoning","text":"Checking the sum."}
{"version":1,"event":"delta","channel":"content","text":"4\n"}
{"version":1,"event":"done","finish_reason":"stop","usage":{"input_tokens":23,"output_tokens":8,"total_tokens":31},"history_saved":true,"memory":{"status":"empty","budget_tokens":512,"used_tokens":0}}
```

- `start` confirms argument parsing, before stdin or runtime checks.
  `conversation_id` is null for a standalone prompt. Invalid CLI arguments
  can produce a single `error` without `start`.
- Append zero or more `delta.text` values verbatim to separate `content`
  and `reasoning` buffers. Reasoning appears only when the model and
  template supply it separately.
- Add `--thermal-events` to `ask --jsonl` to receive non-terminal `thermal`
  events. Each carries a `thermal` object with the status fields above.
  Expect it for the first verified state and for transitions in state or
  critical alarm, including before the first `delta`. Keep it outside both
  text buffers. Recovery or unknown state clears an active thermal warning.
  A warning does not cancel the request.
- Exactly one terminal event completes a stream. Treat EOF without one as
  interrupted. On `done`, `stop` means normal completion and `length` means
  the output hit a limit. Usage or individual counts can be null when
  unavailable. Only `history_saved: true` confirms a committed turn.
- `done.memory.status` is `used`, `empty`, `disabled`, `over_budget`,
  `insufficient_context` or `unavailable`. `used` means the full profile was
  included in the request. `used_tokens` is its additional token cost measured
  on the final request, or zero when omitted. The count can differ from the
  reference measurement in `memory status`.
- Send SIGINT, SIGTERM or SIGHUP to the CLI to cancel. Keep reading stdout
  until exit. A `cancelled` or `error` terminal event has `history_saved: false`.
  Clients may keep partial cancelled output visible in the current view as
  incomplete. Only a successful terminal event can confirm saved history.
  To cancel and stop the model, use `tensey-agent stop --json` separately.
  If the main reply completed and only the proposal phase is interrupted,
  expect `done` with `memory_proposal.status: "cancelled"`.
- If the model stops during a request, a `backend_error` can include a
  confirmed stop reason from the supervisor's journal, such as insufficient
  RAM or llama-server exiting. Thermal warnings are logged by the supervisor.

Examples of alternative terminal events follow.

```json
{"version":1,"event":"cancelled","error":{"code":"cancelled","message":"Cancelled","exit_code":130},"history_saved":false}
```

```json
{"version":1,"event":"error","error":{"code":"invalid_request","message":"Prompt must not be empty","exit_code":2},"history_saved":false}
```

### Conversational memory proposals

Use `ask --jsonl --propose-memory` for a turn in which the user explicitly asks
to add, update or forget a memory. An eligible turn can use one additional
completion after the main reply. The terminal `done` gains a `memory_proposal`
object. `delta` and `done.usage` continue to describe the main completion.
The generated reply can claim a change before confirmation. Display the preview
independently of that reply. Only the successful
`memory confirm` result with `status: "committed"` confirms a database write.

```json
{"status":"proposed","proposal_id":"0123456789abcdef0123456789abcdef","operation":"update","memory_id":1,"before":"I use Linux.","after":"I use Fedora.","budget_tokens":512,"projected_used_tokens":63,"expires_at":1798000000}
```

`memory_proposal.status` takes these values.

| Status | Meaning |
| --- | --- |
| `proposed` | Show `before` and `after` verbatim and offer confirm or reject. `before` and `memory_id` are null for add. `after` is null for delete. `expires_at` is Unix time in seconds. |
| `none` | The model found no qualifying single change in the current turn. |
| `disabled` | Shared memory is disabled. |
| `skipped` | The primary completion was empty or hit its output limit. |
| `invalid` | The candidate failed validation. `reason` identifies the failure, such as `invalid_schema`, `invalid_source`, `unknown_id`, `ambiguous_target`, `duplicate` or `incomplete_proposal`. |
| `over_budget` | The projected profile exceeded its budget. Includes `projected_used_tokens` and `budget_tokens`. |
| `unavailable` | The extra completion or validation could not run. `reason` gives the cause. |
| `cancelled` | The main reply finished and the proposal phase was cancelled. `done.history_saved` retains the actual history result. |

Submit `memory confirm PROPOSAL_ID --json` only after the user approves the
preview. Confirm remeasures the projected profile under current settings and
applies the reviewed single change in a SQLite transaction. Pass the same XDG
runtime and state directories for all operations. Pending proposals are private
runtime files with a five-minute lifetime. Expired files are pruned on the next
proposal or when addressed by ID. Rejecting a proposal discards it
without opening the model. A committed or rejected ID cannot be reused.
An expired or consumed ID returns `not_found`. A changed profile returns
`revision_conflict` and requires a new proposal. Confirmation may return
`context_overflow` for a budget overrun or `backend_error` when it cannot reach
the tokenizer. The client can retry a temporary preflight failure until expiry.
SIGINT, SIGTERM and SIGHUP cancel confirmation until the commit boundary. If
commit wins, the result reports `committed`.

### Shared memory UI

Load notes with `memory list --json` and capacity with `memory status --json`.
Use `budget_tokens` as the capacity limit. When token counts are available,
show `used_tokens` against that limit, label any `over_budget_tokens`, and
show `remaining_tokens` where the user can add or edit a note. When `status`
is `unavailable`, keep the entry count and the limit visible and show the
reason in place of a numeric reading. A stopped model leaves manual memory
management available. Opening the memory screen requires no model start.

Use `enabled` to show whether chat can include the profile. Manual edits can
leave the profile over budget. In that state, let the user review their notes
and explain that the full profile can be skipped in chat. Refresh the notes
and reference capacity after a successful mutation. Refresh capacity after
changes to memory settings or the system prompt, and when the runtime starts,
stops, or is restarted with a different model or template. If a capacity
refresh returns `busy`, retry after the active request ends.

For the current reply, show `done.memory.status` and its `used_tokens` as
request metadata. `used` confirms what was sent to the model. The model's
answer determines whether it used a fact correctly. The reference capacity
shown in Settings comes from `memory status` even when the latest reply
reports a different token count or `insufficient_context`.

Offer `--propose-memory` on turns where the user requests a memory change.
Show the `before` and `after` fields as plain text with the operation and
projected token count. Send confirm or reject only in response to a user
choice. Refresh on `committed`, and dismiss the preview on `rejected` or
`not_found`. On `revision_conflict`, reload the profile. A changed profile
requires a new proposal. If confirmation ends before its JSON result is
received, treat the outcome as unknown and refresh the stored notes and
capacity before offering another action.

## Configuration

Use `tensey-agent config schema` to enumerate `data.fields[section][key]`.
Each field provides `type` (string, boolean, integer or number), `default`,
`description` and `restart_required`. Apply `enum`, inclusive `minimum` and
`maximum`, and strict `exclusive_minimum` when present. Numbers must be
finite. Integer literals must fit signed 64 bits. The formats `gguf-path`
and `executable-path` require nonblank paths. The former requires a
case-insensitive `.gguf` suffix. Only `prompt.system` allows NUL.

Read `tensey-agent config get` before editing. Its `data` contains an opaque
string `revision`, all current `values` grouped by section and
`resolved_paths` keyed by `model.path` and `runtime.server_bin`. Edit the
original paths in `values` to preserve relative paths. The revision tracks
the exact bytes of the user TOML file, including comments.

Send the same JSON object to `config validate --stdin` for a preview and
`config set --stdin` to save. Copy the revision exactly from `get`. For
example, when the file is absent, the revision is `"missing"`.

```json
{"revision":"missing","changes":{"runtime":{"threads":4},"inference":{"temperature":0.3},"prompt":{"system":"Reply briefly."}}}
```

Provide at least one setting. Omitted fields retain their values. Duplicate
keys, unknown fields, nulls and invalid values fail the entire request.
Validation checks configuration rules. Run `doctor --json` to check files
and available resources.

Both commands return the `get` fields with the proposed values and three
additional fields. `validate` keeps the original revision and writes nothing.
Use the returned `set` revision for subsequent edits.

| Field | Meaning |
| --- | --- |
| `changed` | Array of dotted keys whose values changed |
| `restart_fields` | Array of changed startup settings after path expansion |
| `restart_required` | True if this update changes any startup setting |

Model, runtime and safety settings apply at startup. Inference, prompt,
history and memory settings apply to the next request. Saving never starts
or restarts a service. Use `status --json` to check the actual running
instance. A settings mismatch returns `restart_required`. Explicitly run
`restart --json` to apply startup changes to a running instance.

A no-op leaves the file untouched. Saving changes rewrites only explicit
overrides as normalized TOML, dropping comments and formatting. Writers
lock the configuration directory, recheck the revision and atomically
replace the file with mode 0600. Symlink replacement is refused. On
`revision_conflict`, read again and reconcile edits before retrying. Use
this API for all concurrent writers. An editor ignoring the lock can still
race the final replacement.

## Exit status

| Exit | Code | Meaning |
| --- | --- | --- |
| 0 | Success | Command succeeded or stream ended with `done` |
| 1 | `internal_error` | Internal processing failure |
| 2 | `invalid_request`, `invalid_config` | Invalid arguments, prompt, settings or config payload |
| 3 | `not_found` | Unknown conversation or memory ID |
| 4 | `revision_conflict` | Stale configuration revision |
| 5 | `busy` | Runtime operation or slot already in use |
| 6 | `restart_required` | Running instance differs from requested settings or artifacts |
| 7 | `runtime_error` | Runtime setup, resource, ownership or health failure |
| 8 | `backend_error` | Backend connection or response failure |
| 9 | `timeout` | Request deadline or operation timeout |
| 10 | `context_overflow` | Required input and output budget exceed context |
| 11 | `storage_error` | SQLite failure |
| 12 | `io_error` | Local I/O failure |
| 130 | `cancelled` | Interrupted request |
| 141 | Closed pipe | Reader closed stdout, so no terminal event can be delivered |
