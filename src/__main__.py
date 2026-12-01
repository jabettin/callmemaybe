import argparse
import json
import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]

from src.decoder import build_string_continue_ids, build_token_table
from src.pipeline import generate_function_call
from src.prompts import prompt_loader
from src.schema import load_function_definitions


def main() -> None:
    """Run the full pipeline: load inputs, generate calls, write output."""
    parser = argparse.ArgumentParser(description="Natural language to function call")
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calling_results.json"),
    )
    args = parser.parse_args()

    try:
        functions = load_function_definitions(args.functions_definition)
        prompts = prompt_loader(args.input)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("Loading model (this can take a while on first run)...", file=sys.stderr)
    model = Small_LLM_Model()
    token_table = build_token_table(model)
    string_continue_ids = build_string_continue_ids(token_table)

    results = []
    for prompt_spec in prompts:
        try:
            call = generate_function_call(
                model, token_table, functions, prompt_spec.prompt, string_continue_ids,
            )
            results.append({"prompt": prompt_spec.prompt, **call})
        except RuntimeError as exc:
            print(f"Warning: failed on prompt {prompt_spec.prompt!r}: {exc}", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote {len(results)} / {len(prompts)} results to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
