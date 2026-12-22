"""One request at a time, from prompt validation through slot release."""

import signal
import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress

from . import memory_updates, runtime, storage
from .client import BackendError, Client
from .config import load_config
from .context import build_proposal_request, build_request, profile_tokens
from .protocol import AgentError, ContextOverflow, RuntimeSetupError


@contextmanager
def _deadline(seconds: float):
    # A socket timeout alone resets on each chunk, so it cannot bound a stream.
    def expired(signum, frame):
        raise AgentError("timeout", "Inference deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _release(client: Client, service: runtime.Service) -> None:
    # A disconnect can precede actual slot release by several decode steps.
    try:
        with _deadline(2):
            while client.slot()[0]:
                time.sleep(0.05)
    except (OSError, RuntimeError, ValueError):
        runtime.stop_if_current(service)


def memory_status() -> dict:
    config = load_config()
    memory = config["memory"]
    notes = [note for _, note in storage.memories()]
    budget = memory["max_context_tokens"]
    used = 0 if not notes else None
    reason = None
    if notes:
        settings = config["runtime"]
        timeout = min(settings["request_timeout"], 3)
        try:
            with _deadline(timeout), runtime.tokenizer_session(config) as pid:
                if pid is None:
                    reason = "runtime_stopped"
                else:
                    client = Client(pid, settings["port"], timeout)
                    used = profile_tokens(config, notes, client.input_tokens)
        except AgentError as error:
            reason = error.code
        except (OSError, RuntimeError, RuntimeSetupError):
            reason = "tokenizer_unavailable"
        if reason is not None:
            used = None

    status = (
        "unavailable" if used is None else "over_budget" if used > budget else "ready"
    )
    return {
        "enabled": memory["enabled"],
        "status": status,
        "entries": len(notes),
        "budget_tokens": budget,
        "used_tokens": used,
        "remaining_tokens": None if used is None else max(0, budget - used),
        "over_budget_tokens": None if used is None else max(0, used - budget),
        "reason": reason,
    }


def _memory_proposal(config, service, client, prompt, control) -> dict:
    submitted = False
    reply = []

    def collect(channel: str, text: str) -> None:
        if channel == "content":
            reply.append(text)

    try:
        with _deadline(config["runtime"]["request_timeout"]):
            profile = storage.memories()
            body = build_proposal_request(config, prompt, profile, client.input_tokens)
            while client.slot()[0]:
                time.sleep(0.05)
            runtime.verify_target(service, client.pid)
            submitted = True
            reason, _ = client.stream(body, collect)
            submitted = False
            if reason != "stop":
                return {"status": "invalid", "reason": "incomplete_proposal"}
            change = memory_updates.decode("".join(reply), prompt, profile)
            if change is None:
                return {"status": "none"}
            budget = config["memory"]["max_context_tokens"]
            notes = memory_updates.projected_notes(profile, change)
            used = profile_tokens(config, notes, client.input_tokens)
        if control is not None:
            control.finish(check_cancelled=True)
        if used > budget:
            return {
                "status": "over_budget",
                "budget_tokens": budget,
                "projected_used_tokens": used,
            }
        return memory_updates.publish(change, profile, budget, used)
    except KeyboardInterrupt:
        return {"status": "cancelled"}
    except memory_updates.InvalidProposal as error:
        return {"status": "invalid", "reason": str(error)}
    except ContextOverflow:
        return {"status": "unavailable", "reason": "context_overflow"}
    except AgentError as error:
        return {"status": "unavailable", "reason": error.code}
    except (OSError, RuntimeError, RuntimeSetupError, sqlite3.Error):
        return {"status": "unavailable", "reason": "proposal_unavailable"}
    finally:
        if control is not None:
            control.finish()
        if submitted:
            with suppress(Exception):
                _release(client, service)


def confirm_memory(proposal_id: str, check_cancelled: Callable[[], None]) -> dict:
    entry = memory_updates.pending(proposal_id)
    change = entry["proposal"]
    config = load_config()
    if not config["memory"]["enabled"]:
        raise ValueError("Shared memory is disabled")
    profile = storage.memories()
    if memory_updates.profile_revision(profile) != entry["profile_revision"]:
        raise AgentError("revision_conflict", "Shared memory changed; request a new proposal")
    timeout = min(config["runtime"]["request_timeout"], 3)
    notes = memory_updates.projected_notes(profile, change)
    budget = config["memory"]["max_context_tokens"]

    def authorize() -> None:
        if load_config() != config:
            raise AgentError("revision_conflict", "Configuration changed; retry confirmation")
        check_cancelled()
        memory_updates.consume(proposal_id, change["expires_at"])
        check_cancelled()

    with runtime.tokenizer_session(config) as pid:
        if pid is None and notes:
            raise BackendError("The model must be running to verify the memory budget")
        check_cancelled()
        used = 0
        if notes:
            with _deadline(timeout):
                client = Client(pid, config["runtime"]["port"], timeout)
                used = profile_tokens(config, notes, client.input_tokens)
        if used > budget:
            raise ContextOverflow(
                f"Projected shared memory exceeds the budget ({used}/{budget} tokens)"
            )
        check_cancelled()
        memory_id = storage.commit_memory_change(profile, change, authorize)
    return {
        "status": "committed",
        "proposal_id": proposal_id,
        "operation": change["operation"],
        "memory_id": memory_id,
        "budget_tokens": budget,
        "used_tokens": used,
    }


def ask(
    prompt: str,
    emit: Callable[[str, str], None],
    *,
    conversation_id: int | None = None,
    control=None,
    propose_memory: bool = False,
) -> dict:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty")
    with runtime.inference_session(control) as (config, service, pid):
        settings = config["runtime"]
        timeout = settings["request_timeout"]
        client = Client(pid, settings["port"], timeout)
        if conversation_id is not None and not config["history"]["enabled"]:
            raise ValueError(
                "History is disabled. Omit --conversation or enable history."
            )
        response = []
        title = None
        header = None

        def collect(channel: str, text: str) -> None:
            nonlocal header, title
            if channel != "content":
                emit(channel, text)
                return
            if header is not None:
                # Buffer only a potential first-line title, never the rest of the stream.
                text = header + text
                line, newline, rest = text.partition("\n")
                prefix = "TITLE:"
                if (
                    not newline
                    and len(line) <= 256
                    and (prefix.startswith(line) or line.startswith(prefix))
                ):
                    header = text
                    return
                header = None
                if newline and line.startswith(prefix) and len(line) <= 256:
                    candidate = line.removeprefix(prefix).strip()
                    if candidate and candidate.isprintable():
                        title = candidate
                        text = rest
            if text:
                emit(channel, text)
                response.append(text)

        submitted = False
        try:
            with _deadline(timeout):
                busy, size = client.slot()
                if busy:
                    raise AgentError("busy", "Backend slot is busy")
                if size < settings["ctx_size"]:
                    raise RuntimeError("Backend context is smaller than configured")
                first = conversation_id is not None and storage.needs_title(
                    conversation_id
                )
                header = "" if first else None
                body, memory = build_request(
                    config,
                    prompt,
                    conversation_id,
                    client.input_tokens,
                    request_title=first,
                    propose_memory=propose_memory and config["memory"]["enabled"],
                )
                runtime.verify_target(service, pid)
                submitted = True
                reason, usage = client.stream(
                    body, collect if conversation_id is not None or propose_memory else emit
                )
            eligible = propose_memory and config["memory"]["enabled"] and reason == "stop"
            if control is not None and not eligible:
                control.finish(check_cancelled=True)
        except BaseException as error:
            if control is not None:
                control.finish()
            if submitted:
                try:
                    _release(client, service)
                except Exception as cleanup_error:
                    error.add_note(f"Inference cleanup failed: {cleanup_error}")
                if isinstance(error, BackendError):
                    cause = runtime.failure_reason(service)
                    if cause:
                        raise BackendError(cause) from error
            raise
        result = {
            "finish_reason": reason,
            "usage": usage,
            "history_saved": False,
            "memory": memory,
        }
        try:
            if header and reason == "stop":
                # Without a newline the prefix could itself be the entire answer.
                pending, header = header, None
                collect("content", pending)
            answer = "".join(response)
            if conversation_id is not None and reason == "stop":
                if title and not answer.strip():
                    raise BackendError("The model returned a title without an answer")
                if answer.strip():
                    if first:
                        source = title or prompt.replace("\x00", "")
                        title = " ".join(source.split())[:80].rstrip() or "New chat"
                    storage.save_turn(conversation_id, prompt, answer, title=title)
                    result["history_saved"] = True
            if propose_memory:
                status = "disabled" if not config["memory"]["enabled"] else "skipped"
                result["memory_proposal"] = {"status": status}
                if eligible and answer.strip():
                    result["memory_proposal"] = _memory_proposal(
                        config, service, client, prompt, control
                    )
                elif eligible and control is not None:
                    control.finish(check_cancelled=True)
        except KeyboardInterrupt:
            if not eligible or (conversation_id is not None and not result["history_saved"]):
                raise
            result["memory_proposal"] = {"status": "cancelled"}
        return result
