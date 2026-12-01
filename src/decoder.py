from collections.abc import Callable
from typing import Any, Protocol

PredicateFn = Callable[[str], bool]


class LLMModel(Protocol):
    """Subset of `Small_LLM_Model`'s interface this project relies on."""

    def encode(self, text: str) -> Any: ...

    def decode(self, token_ids: list[int]) -> str: ...

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]: ...


def _is_valid_integer_part_prefix(digits: str) -> bool:
    """Could `digits` still be (the start of) a legal JSON integer part?"""
    if digits == "":
        return True
    if not digits.isdigit():
        return False
    return digits == "0" or digits[0] != "0"


def _is_valid_integer_part(digits: str) -> bool:
    """Is `digits` already a complete, legal JSON integer part?"""
    return digits != "" and digits.isdigit() and (digits == "0" or digits[0] != "0")


def is_number_prefix(text: str) -> bool:
    """Could `text` still grow into a valid JSON number by appending more characters?"""
    if text in ("", "-"):
        return True
    body = text.lstrip("-")
    if "." not in body:
        return _is_valid_integer_part_prefix(body)
    integer_part, _, frac_part = body.partition(".")
    return _is_valid_integer_part(integer_part) and (frac_part == "" or frac_part.isdigit())


def is_number_complete(text: str) -> bool:
    """Is `text` already a complete, valid JSON number on its own?"""
    if text in ("", "-"):
        return False
    body = text.lstrip("-")
    if "." not in body:
        return _is_valid_integer_part(body)
    integer_part, _, frac_part = body.partition(".")
    return _is_valid_integer_part(integer_part) and frac_part.isdigit() and frac_part != ""


def is_string_content_prefix(text: str) -> bool:
    """Could `text` still be (the inside of) a legal JSON string?"""
    return all(ch not in ('"', "\\") and ord(ch) >= 0x20 for ch in text)


def is_string_content_complete(text: str) -> bool:
    """Is `text` already a complete, legal JSON string body?"""
    return is_string_content_prefix(text)


_BOOLEAN_LITERALS = ("true", "false")


def is_boolean_prefix(text: str) -> bool:
    """Could `text` still grow into the literal `true` or `false`?"""
    return any(literal.startswith(text) for literal in _BOOLEAN_LITERALS)


def is_boolean_complete(text: str) -> bool:
    """Is `text` already exactly `true` or `false`?"""
    return text in _BOOLEAN_LITERALS


def is_name_prefix(names: list[str], text: str) -> bool:
    """Could `text` still grow into one of the known function names?"""
    return any(name.startswith(text) for name in names)


def is_name_complete(names: list[str], text: str) -> bool:
    """Is `text` already exactly one of the known function names?"""
    return text in names


def legal_token_ids(
    token_table: dict[int, str], text_so_far: str, is_prefix: PredicateFn,
) -> list[int]:
    """Which token ids could legally extend `text_so_far`, per `is_prefix`?"""
    return [
        token_id for token_id, token_str in token_table.items()
        if is_prefix(text_so_far + token_str)
    ]


def legal_boundary_token_ids(token_table: dict[int, str], upcoming_literal: str) -> list[int]:
    """Which token ids validly begin the fixed literal text that comes next?"""
    return [
        token_id for token_id, token_str in token_table.items()
        if upcoming_literal.startswith(token_str)
    ]


def mask_logits(logits: list[float], legal_ids: list[int]) -> list[float]:
    """Set every logit not in `legal_ids` to negative infinity."""
    legal_set = set(legal_ids)
    return [v if i in legal_set else float("-inf") for i, v in enumerate(logits)]


def argmax(values: list[float]) -> int:
    """Return the index of the largest value."""
    best_index, best_value = 0, values[0]
    for index, value in enumerate(values):
        if value > best_value:
            best_index, best_value = index, value
    return best_index


def build_token_table(model: LLMModel) -> dict[int, str]:
    """Build a {token_id: decoded_string} lookup table from the live model."""
    probe_ids = model.encode("a").tolist()[0]
    vocab_size = len(model.get_logits_from_input_ids(probe_ids))
    table = {}
    for token_id in range(vocab_size):
        text = model.decode([token_id])
        if text != "":
            table[token_id] = text
    return table


def generate_constrained_value(
    get_logits: Callable[[list[int]], list[float]],
    token_table: dict[int, str],
    current_ids: list[int],
    is_prefix: PredicateFn,
    is_complete: PredicateFn,
    upcoming_literal: str,
    max_tokens: int = 20,
    precomputed_continue_ids: list[int] | None = None,
) -> tuple[str, list[int]]:
    """Generate one schema-constrained value, token by token."""
    value_so_far = ""
    ids = list(current_ids)
    boundary_ids = set(legal_boundary_token_ids(token_table, upcoming_literal))
    for _ in range(max_tokens):
        logits = get_logits(ids)
        if precomputed_continue_ids is not None:
            continue_ids = set(precomputed_continue_ids)
        else:
            continue_ids = set(legal_token_ids(token_table, value_so_far, is_prefix))
        stop_ids = boundary_ids if is_complete(value_so_far) else set()
        legal_ids = continue_ids | stop_ids
        if not legal_ids:
            break
        masked = mask_logits(logits, list(legal_ids))
        chosen_id = argmax(masked)
        if chosen_id in continue_ids:
            value_so_far += token_table[chosen_id]
            ids.append(chosen_id)
        else:
            break
    return value_so_far, ids


def build_string_continue_ids(token_table: dict[int, str]) -> list[int]:
    """Token ids that are always a legal continuation of JSON string content."""
    return legal_token_ids(token_table, "", is_string_content_prefix)
