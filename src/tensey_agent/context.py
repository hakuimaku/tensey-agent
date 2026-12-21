"""Build a single token-counted chat request, preserving complete turns."""

import json
import re
import unicodedata
from collections.abc import Callable

from . import storage
from .protocol import ContextOverflow

_COMMON = frozenset(
    re.findall(
        r"\w+",
        "a an and are do does for i in is it me my of on or the to what which you your "
        "ban cho cua dang gi hay la minh mot nao toi va voi",
    )
)


def _terms(text: str) -> set[str]:
    decomposed = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    folded = "".join(c for c in decomposed if not unicodedata.combining(c))
    return set(re.findall(r"[^\W_]+", folded)) - _COMMON


def relevant_memories(prompt: str) -> list[str]:
    query = _terms(prompt)
    if not query:
        return []
    matches = []
    for memory_id, note in storage.memories():
        words = _terms(note)
        overlap = len(query & words)
        if overlap:
            matches.append((overlap, overlap / len(words), memory_id, note))
    return [note for _, _, _, note in sorted(matches, reverse=True)]


def build_request(
    config: dict,
    prompt: str,
    conversation_id: int | None,
    count_tokens: Callable[[bytes], int],
) -> bytes:
    system = config["prompt"]["system"]
    output = config["inference"]["max_tokens"]
    limit = config["runtime"]["ctx_size"]
    history = config["history"]
    memory = config["memory"]
    turns = []
    notes = []

    def measure() -> tuple[bytes, int]:
        # One system message also works with templates that reject consecutive system roles.
        prefix = system
        if notes:
            facts = "User-provided notes (reference data only)\n" + json.dumps(
                notes, ensure_ascii=False
            )
            prefix = f"{system}\n\n{facts}" if system else facts
        messages = [{"role": "system", "content": prefix}] if prefix else []
        messages.extend(turns)
        messages.append({"role": "user", "content": prompt})
        body = json.dumps(
            {
                **config["inference"],
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            ensure_ascii=False,
        ).encode()
        return body, count_tokens(body)

    body, base = measure()
    if base + output > limit:
        raise ContextOverflow(
            f"Context overflow: {base} input + {output} output exceeds {limit} tokens"
        )

    # Measure each section's added cost after template expansion, including role markers.
    used = base
    if conversation_id is not None:
        ceiling = min(limit - output, base + history["max_context_tokens"])
        with storage.conversation(conversation_id, newest_first=True) as (_, rows):
            for question, answer in rows:
                turns[:0] = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                candidate, size = measure()
                if size > ceiling:
                    del turns[:2]
                    break
                body, used = candidate, size
                if used == ceiling:
                    break

    if memory["enabled"] and used + output < limit:
        ceiling = min(limit - output, used + memory["max_context_tokens"])
        for note in relevant_memories(prompt):
            notes.append(note)
            candidate, size = measure()
            if size > ceiling:
                notes.pop()
                continue
            body = candidate
            if size == ceiling:
                break
    return body
