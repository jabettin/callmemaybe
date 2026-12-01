from typing import Any, cast

from src.decoder import (
    LLMModel,
    generate_constrained_value,
    is_boolean_complete,
    is_boolean_prefix,
    is_name_complete,
    is_name_prefix,
    is_number_complete,
    is_number_prefix,
    is_string_content_complete,
    is_string_content_prefix,
)
from src.schema import FunctionDefinition

GRAMMARS_BY_TYPE = {
    "number": (is_number_prefix, is_number_complete),
    "string": (is_string_content_prefix, is_string_content_complete),
    "boolean": (is_boolean_prefix, is_boolean_complete),
}


def build_initial_prompt(functions: list[FunctionDefinition], user_prompt: str) -> str:
    """Build the natural-language context the model reads before generating."""
    lines = ["Call a function for the request."]
    for fn in functions:
        params = ", ".join(f"{name}: {spec.type}" for name, spec in fn.parameters.items())
        lines.append(f"{fn.name}({params})")
    lines.append(f'Request: "{user_prompt}"')
    lines.append("Call:")
    return "\n".join(lines)


def generate_function_call(
    model: LLMModel,
    token_table: dict[int, str],
    functions: list[FunctionDefinition],
    user_prompt: str,
    string_continue_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Translate one natural language prompt into one validated function call."""
    prompt_text = build_initial_prompt(functions, user_prompt)
    current_ids: list[int] = cast(list[int], model.encode(prompt_text).tolist()[0])

    def get_logits(ids: list[int]) -> list[float]:
        return model.get_logits_from_input_ids(ids)

    def emit_literal(text: str, ids: list[int]) -> list[int]:
        encoded = cast(list[int], model.encode(text).tolist()[0])
        return ids + encoded

    names = [fn.name for fn in functions]
    current_ids = emit_literal('{"name": "', current_ids)
    name_value, current_ids = generate_constrained_value(
        get_logits,
        token_table,
        current_ids,
        is_prefix=lambda t: is_name_prefix(names, t),
        is_complete=lambda t: is_name_complete(names, t),
        upcoming_literal='"',
    )
    if not is_name_complete(names, name_value):
        raise RuntimeError(f"Model failed to produce a known function name (got {name_value!r})")

    chosen_fn = next(fn for fn in functions if fn.name == name_value)
    current_ids = emit_literal('", "parameters": {', current_ids)

    parameters: dict[str, Any] = {}
    param_items = list(chosen_fn.parameters.items())
    for index, (param_name, param_spec) in enumerate(param_items):
        if index > 0:
            current_ids = emit_literal(", ", current_ids)
        current_ids = emit_literal(f'"{param_name}": ', current_ids)

        if param_spec.type not in GRAMMARS_BY_TYPE:
            raise RuntimeError(f"Unsupported parameter type in schema: {param_spec.type!r}")
        is_prefix, is_complete = GRAMMARS_BY_TYPE[param_spec.type]
        is_last = index == len(param_items) - 1

        if param_spec.type == "string":
            current_ids = emit_literal('"', current_ids)
            value_text, current_ids = generate_constrained_value(
                get_logits, token_table, current_ids, is_prefix, is_complete, upcoming_literal='"',
                precomputed_continue_ids=string_continue_ids,
            )
            current_ids = emit_literal('"', current_ids)
            parameters[param_name] = value_text
        else:
            upcoming_literal = "}" if is_last else ","
            value_text, current_ids = generate_constrained_value(
                get_logits, token_table, current_ids, is_prefix, is_complete, upcoming_literal,
            )
            if not is_complete(value_text):
                raise RuntimeError(
                    f"Model failed to produce a valid {param_spec.type} for {param_name!r}"
                )
            if param_spec.type == "number":
                parameters[param_name] = float(value_text) if "." in value_text else int(value_text)
            else:
                parameters[param_name] = value_text == "true"

    emit_literal("}}", current_ids)
    return {"name": name_value, "parameters": parameters}
