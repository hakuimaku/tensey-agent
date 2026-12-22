"""Validate model proposals and hold them for explicit, one-time confirmation."""

import hashlib
import json
import os
import re
import time
import unicodedata
import uuid
from contextlib import suppress
from pathlib import Path

from . import runtime
from .config import xdg_paths
from .protocol import AgentError, NotFound

_LIFETIME = 300


class InvalidProposal(ValueError):
    pass


def _unique(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InvalidProposal("invalid_schema")
    return fields


def _quote(value, prompt: str) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.strip()
        and value.isprintable()
        and value in prompt
    )


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def decode(text: str, prompt: str, profile: list[tuple[int, str]]) -> dict | None:
    try:
        fields = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as error:
        raise InvalidProposal("invalid_schema") from error
    keys = {"operation", "id", "content", "old_reference"}
    if not isinstance(fields, dict) or fields.keys() != keys:
        raise InvalidProposal("invalid_schema")
    operation = fields["operation"]
    memory_id, content, quote = fields["id"], fields["content"], fields["old_reference"]
    if operation == "none" and memory_id is None and content is None and quote is None:
        return None
    if operation not in ("add", "update", "delete"):
        raise InvalidProposal("invalid_schema")
    if operation == "add":
        if memory_id is not None or quote is not None:
            raise InvalidProposal("invalid_schema")
        before = None
    else:
        if type(memory_id) is not int or not 0 < memory_id < 2**63:
            raise InvalidProposal("invalid_schema")
        before = dict(profile).get(memory_id)
        if before is None:
            raise InvalidProposal("unknown_id")
        if not _quote(quote, prompt):
            raise InvalidProposal("invalid_source")
        reference = _normalized(quote)
        matches = [key for key, note in profile if reference in _normalized(note)]
        if matches != [memory_id]:
            raise InvalidProposal("ambiguous_target")
    if operation == "delete":
        if content is not None:
            raise InvalidProposal("invalid_schema")
    elif not _quote(content, prompt):
        raise InvalidProposal("invalid_source")
    elif any(_normalized(content) == _normalized(note) for _, note in profile):
        raise InvalidProposal("duplicate")
    return {
        "operation": operation,
        "memory_id": memory_id,
        "before": before,
        "after": content,
    }


def projected_notes(profile: list[tuple[int, str]], change: dict) -> list[str]:
    operation = change["operation"]
    memory_id, after = change["memory_id"], change["after"]
    if operation == "add":
        return [after, *(note for _, note in profile)]
    return [
        after if key == memory_id else note
        for key, note in profile
        if operation != "delete" or key != memory_id
    ]


def profile_revision(profile: list[tuple[int, str]]) -> str:
    return hashlib.sha256(json.dumps(profile).encode()).hexdigest()


def _path(proposal_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", proposal_id):
        raise ValueError("Invalid memory proposal ID")
    return runtime._runtime_directory() / f"memory-proposal-{proposal_id}.json"


def publish(change: dict, profile: list[tuple[int, str]], budget: int, used: int) -> dict:
    now = int(time.time())
    proposal_id = uuid.uuid4().hex
    path = _path(proposal_id)
    for old in path.parent.glob("memory-proposal-*.json"):
        with suppress(FileNotFoundError):
            if old.lstat().st_mtime + _LIFETIME <= now:
                old.unlink()
    proposal = {
        "status": "proposed",
        "proposal_id": proposal_id,
        **change,
        "budget_tokens": budget,
        "projected_used_tokens": used,
        "expires_at": now + _LIFETIME,
    }
    pending = {
        "proposal": proposal,
        "profile_revision": profile_revision(profile),
        "state_dir": str(xdg_paths().state_dir.resolve()),
    }
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(pending, stream, ensure_ascii=False)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return proposal


def pending(proposal_id: str) -> dict:
    try:
        fd = os.open(_path(proposal_id), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as stream:
            entry = json.load(stream)
    except FileNotFoundError as error:
        raise NotFound("Memory proposal is missing or expired") from error
    if entry["state_dir"] != str(xdg_paths().state_dir.resolve()):
        raise NotFound("Memory proposal belongs to a different state directory")
    if entry["proposal"]["expires_at"] <= time.time():
        _path(proposal_id).unlink(missing_ok=True)
        raise NotFound("Memory proposal is missing or expired")
    return entry


def consume(proposal_id: str, expires_at: int) -> None:
    try:
        _path(proposal_id).unlink()
    except FileNotFoundError as error:
        raise NotFound("Memory proposal is missing or expired") from error
    if expires_at <= time.time():
        raise NotFound("Memory proposal is missing or expired")


def reject(proposal_id: str) -> dict:
    entry = pending(proposal_id)
    consume(proposal_id, entry["proposal"]["expires_at"])
    return {"proposal_id": proposal_id, "status": "rejected"}
