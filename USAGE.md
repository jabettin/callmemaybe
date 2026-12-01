# Usage guide

This is a practical, step-by-step guide for running and testing this
project — written for someone who has never touched it before, including
you on a day when you've forgotten the details, or a reviewer seeing it
for the first time.

## 1. Install

From the project root:

```bash
make install
```

This runs `uv sync`, which reads `pyproject.toml`, downloads the exact
pinned versions of every dependency (including the local `llm_sdk`
package), and creates a `.venv/` folder containing all of it. You only
need to do this once (or again if dependencies change).

## 2. Run the program

```bash
make run
```

This runs `uv run python -m src`. On the **first run only**, it will
download the `Qwen/Qwen3-0.6B` model from the Hugging Face Hub (a few
hundred MB) — this needs an internet connection and may take a minute or
two. Every run after that reuses the cached copy (stored under
`~/.cache/huggingface/hub/`) and skips the download.

By default it reads:
- `data/input/functions_definition.json` — the available functions
- `data/input/function_calling_tests.json` — the prompts to process

and writes:
- `data/output/function_calling_results.json` — the results

You'll see progress on stderr, ending with something like:

```
Loading model (this can take a while on first run)...
Wrote 11 / 11 results to data/output/function_calling_results.json
```

If a specific prompt fails (the subject allows the test data to change
during review — so a malformed or unexpected prompt could, in principle,
cause a single generation to fail), you'll see a `Warning: failed on
prompt ...` line for that one prompt, and every other prompt still gets
processed normally — one bad prompt never crashes the whole run.

### Running with different files

```bash
uv run python -m src \
  --functions_definition path/to/your_functions.json \
  --input path/to/your_prompts.json \
  --output path/to/your_output.json
```

Any or all of the three flags can be given; omitted ones fall back to the
defaults above.

## 3. Look at the output

```bash
cat data/output/function_calling_results.json
```

Each entry looks like:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2, "b": 3}
}
```

## 4. Run the automated tests

```bash
make test
```

This runs `uv run pytest -v` against `tests/test_decoder.py` — fast
(milliseconds), fully offline, no model involved. It tests the
JSON-grammar and masking logic directly, with hand-built fake data. Useful
for checking the *mechanism* after any code change, without waiting
several minutes for a real model run.

To run a single test, or a group matching a name:

```bash
uv run pytest -v -k leading_zero
```

## 5. Check code quality (lint + types)

```bash
make lint          # required flags: flake8 + mypy
make lint-strict    # optional: flake8 + mypy --strict
```

Both should report no issues.

## 6. How to actually judge whether the output is "correct"

There are three genuinely different questions, checked three different
ways — don't conflate them:

**a) Is the output always valid, well-typed JSON?**
Fully automatic, no "expected answer" needed. Open the output file and
confirm, for every entry: it parses as JSON; it has exactly the keys
`prompt`, `name`, `parameters`; `name` is one of the names listed in
`functions_definition.json`; every key in `parameters` matches that
function's declared parameters, with a value of the matching JSON type
(a number stays a number, not a numeric string, etc.).

**b) Did it pick the right function and the right argument values?**
Compare the output, by eye, against what you'd obviously expect for each
prompt. For the given 11 prompts, that's unambiguous:

| Prompt | Expected function | Expected parameters |
|---|---|---|
| "What is the sum of 2 and 3?" | `fn_add_numbers` | `a=2, b=3` |
| "What is the sum of 265 and 345?" | `fn_add_numbers` | `a=265, b=345` |
| "Greet shrek" | `fn_greet` | `name="shrek"` |
| "Greet john" | `fn_greet` | `name="john"` |
| "Reverse the string 'hello'" | `fn_reverse_string` | `s="hello"` |
| "Reverse the string 'world'" | `fn_reverse_string` | `s="world"` |
| "What is the square root of 16?" | `fn_get_square_root` | `a=16` |
| "Calculate the square root of 144" | `fn_get_square_root` | `a=144` |
| "Replace all numbers in ... with NUMBERS" | `fn_substitute_string_with_regex` | `source_string=` the quoted text, `replacement="NUMBERS"` |
| "Replace all vowels in 'Programming is fun' with asterisks" | `fn_substitute_string_with_regex` | `source_string="Programming is fun"` |
| "Substitute the word 'cat' with 'dog' in '...'" | `fn_substitute_string_with_regex` | `source_string=` the quoted sentence, `replacement="dog"` |

No stronger AI model or "LLM-as-judge" is needed or used here — these
prompts are simple enough that the correct answer is obvious to a human,
so you (or anyone reviewing this) can just read the output and compare.

**c) Is the underlying grammar/masking logic itself correct, independent
of any specific prompt?**
That's what `make test` checks — see step 4.

## 7. If you want to confirm the 5-minute performance requirement

```bash
time make run
```

On the development machine this consistently completes in roughly 215-220
seconds for the 11 provided prompts — see `README.md`'s Performance
Analysis section for how that number was reached (an earlier version took
just over 5 minutes; it was profiled and optimized, not guessed at).

## 8. Cleaning up

```bash
make clean
```

Removes `__pycache__/`, `.mypy_cache/`, and `.pytest_cache/`. Does **not**
remove `.venv/` or any downloaded model weights.
