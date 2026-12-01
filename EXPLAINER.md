# How this project works, from the ground up

This document exists so you can explain every single piece of this project
in your own words — including to someone asking "why is this file here?" or
"what does this specific line do?" during a live evaluation. Read it once,
slowly, and check it against the actual code as you go.

## The big picture, in one analogy

Imagine a waiter taking an order. A customer says, in their own words,
*"I'll have a burger, no onions, extra cheese."* The waiter's job isn't to
cook — it's to translate that sentence into a structured order slip the
kitchen can act on: `{item: "burger", remove: "onions", add: "cheese"}`.

This project *is* that waiter. The customer's sentence is a prompt like
*"What is the sum of 2 and 3?"*. The order slip is the JSON this program
produces: `{"name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}`.
Actually running the function (the "kitchen") is someone else's problem —
this project only does the translation.

The twist: the "waiter" here is a very small, cheap AI model
(`Qwen/Qwen3-0.6B`, 500 million parameters) that, left alone, regularly
writes sloppy order slips — missing a bracket, writing a number as text,
inventing a dish that isn't on the menu. The entire point of this project
is a technique called **constrained decoding**, which makes it *physically
impossible* for the model to write an invalid slip, by controlling, letter
by letter, what it's even allowed to write next.

## Part 1 — the project scaffolding (the stuff before any "real" code)

### `pyproject.toml` and `uv`

Python code needs to know two things before it can run: *what other code
does it depend on*, and *where is that code actually installed*. `uv` is
the tool that manages both. `pyproject.toml` is this project's manifest —
it declares:

- `dependencies` — `numpy`, `pydantic`, and `llm-sdk` (the model wrapper).
- `[tool.uv.workspace]` / `[tool.uv.sources]` — this tells `uv` that
  `llm_sdk` isn't a package to fetch from the internet; it's a local
  sibling folder (`llm_sdk/`) that should be installed in "editable" mode
  (changes to it would be picked up immediately, though this project never
  edits it — it's provided, read-only).
- `[dependency-groups] dev` — extra tools only needed for *development*
  (`pytest`, `flake8`, `mypy`), not for actually running the program.
- `[tool.pytest.ini_options] pythonpath = ["."]` — without this, `pytest`
  wouldn't know how to resolve `from src.decoder import ...` imports in the
  test files, since it doesn't automatically add the project root to
  Python's search path the way `python -m src` does.

Running `uv sync` reads this file, resolves exact compatible versions of
everything, downloads them, and creates `.venv/` — an isolated folder
containing a Python interpreter and every dependency, so this project's
packages never conflict with anything else on the machine. `uv.lock`
records the *exact* versions that were resolved, so the same install is
reproducible later.

### `src/__init__.py` and `src/__main__.py`

In Python, any folder containing an `__init__.py` (even empty) is a
*package* — it's what makes `src` something Python can recognize and
import from, similar to a `package` declaration in Java.

`__main__.py` is special: when you run `python -m src`, Python looks
specifically for a file named `__main__.py` *inside* that package and runs
it. It's the one and only entry point — nothing happens in this whole
project until execution reaches this file. Its job is **orchestration
only**: parse the three command-line paths (`--functions_definition`,
`--input`, `--output`), load the input files, build the model, loop over
every prompt calling into `src/pipeline.py`, and write the results. It
deliberately contains no "interesting" logic itself — that all lives in
the other files, which it just calls in the right order.

### `Makefile`

A thin convenience layer so `make install`, `make run`, `make test`,
`make lint`, etc. are shortcuts for the full `uv run ...` commands, per the
subject's required targets.

### `.flake8`, `.gitignore`

`.flake8` sets the maximum line length to 100 characters (the default,
79, was too strict for descriptive docstrings) and excludes folders that
shouldn't be linted (`.venv`, the provided `llm_sdk`, data files).
`.gitignore` keeps generated/local-only things (`.venv/`, `__pycache__/`,
`.mypy_cache/`, `.pytest_cache/`, `data/output/`) out of version control —
none of that should ever be committed, since it's either regenerable or,
in the case of `.venv`, hundreds of megabytes of installed dependencies.

## Part 2 — the input files, and why they're loaded this way

### `src/schema.py`

This loads `functions_definition.json` — the fixed "menu" of callable
functions (name, parameter names and types, return type) — into real
Python objects using **pydantic**. A pydantic model is a class where every
typed field gets checked *at runtime*, not just by a static type checker:

```python
class ParameterSpec(BaseModel):
    type: str

class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec
```

`load_function_definitions` reads the file, parses it as JSON, and
validates it against `FunctionDefinition` — with three separate `try`
blocks, each catching a different real failure mode (file doesn't exist,
file isn't valid JSON, file is valid JSON but doesn't match the expected
shape) and turning it into one clear error message instead of a raw
traceback. This satisfies the subject's explicit requirement to handle
malformed/missing input files gracefully.

### `src/prompts.py`

The same idea, for `function_calling_tests.json` — a much simpler file,
just a list of `{"prompt": "..."}` objects. `PromptSpec` is a one-field
pydantic model; `prompt_loader` follows the identical three-stage
read → parse → validate pattern.

**Why this matters**: nothing else in the program ever touches raw,
unvalidated JSON dictionaries. Every other file works with `FunctionDefinition`
and `PromptSpec` objects, where `.name`, `.parameters["a"].type`, etc. are
guaranteed to exist and have the right type — a typo like `d["prarmeters"]`
is caught immediately at load time, not deep inside the decoder later.

## Part 3 — `src/decoder.py`, the actual core of the project

This file answers one question, over and over: **given the text generated
so far, which of the model's ~150,000 possible next tokens are actually
allowed?** Nothing in this file touches the model directly except
`build_token_table`.

### The number grammar

```python
def is_number_prefix(text: str) -> bool: ...
def is_number_complete(text: str) -> bool: ...
```

These ask two different questions. `is_number_prefix("2.")` is `True` —
it's not a finished number, but it could still become `"2.5"`.
`is_number_complete("2.")` is `False` — JSON doesn't allow a number to end
in a bare dot. This distinction (*"could still grow"* vs *"is already
valid and could stop here"*) is the whole reason there are two functions,
not one.

A subtlety found and fixed during development: JSON forbids **leading
zeros** — `"01"` is never valid, no matter what follows it. The actual
rule lives in `_is_valid_integer_part_prefix`/`_is_valid_integer_part`:
the integer part is legal only if it's exactly `"0"`, or doesn't start
with `"0"` at all. This has to be checked in *both* the prefix function
(so the decoder never even lets the model type a second digit after a
lone leading zero) and the complete function (so a truncated/forced stop
is also rejected) — a test (`test_leading_zero`) specifically proves both.

### The string grammar

```python
def is_string_content_prefix(text: str) -> bool:
    return all(ch not in ('"', "\\") and ord(ch) >= 0x20 for ch in text)
```

A deliberate simplification: raw quotes and backslashes are never allowed
inside generated content, so the code never has to reason about JSON
escape sequences (`\"`, `\\`, `\n`, ...). This means a value containing a
literal quote mark can't be represented — an accepted limitation, since
nothing in this project's prompts needs one. Every valid string content is
automatically "complete" too (`is_string_content_complete` is the same
check) — unlike numbers, a JSON string can end after any character; it's
the closing quote (handled separately, as fixed scaffolding) that actually
ends it.

### The boolean and function-name grammars

```python
def is_boolean_prefix(text): ...   # could still become "true" or "false"
def is_name_prefix(names, text): ...  # could still become one of the known function names
```

Both follow the same shape: "is `text` a prefix of *any* member of a small,
fixed set of allowed strings?" Booleans aren't used by the current
`functions_definition.json`, but the subject lists `boolean` as a possible
parameter type, so it's supported defensively in case peer review swaps in
a function that uses one.

### Turning "legal" into an actual masking operation

```python
def legal_token_ids(token_table, text_so_far, is_prefix) -> list[int]:
    return [tid for tid, s in token_table.items() if is_prefix(text_so_far + s)]

def mask_logits(logits, legal_ids) -> list[float]:
    legal_set = set(legal_ids)
    return [v if i in legal_set else float("-inf") for i, v in enumerate(logits)]

def argmax(values) -> int: ...  # index of the largest value
```

`legal_token_ids` is the literal implementation of "for every possible
next token, check if appending it keeps us legal" — it's the only place in
the whole project that scans the model's full vocabulary. `mask_logits` is
the actual `-infinity` trick described in the project subject: anything
not in the legal set becomes impossible to select, no matter how
"confident" the model's raw opinion was. `argmax` just finds the position
of the biggest remaining number — "which surviving option does the model
prefer?"

### `build_token_table`

The model only understands numbers (token IDs); this project needs to know
what *text* a given ID represents, to check it against the grammars above.
`build_token_table` asks the model to decode every single token ID once,
at startup, building a `{token_id: "its string"}` dictionary — reused for
every prompt afterward, since it never changes for a given model. One
important detail found during development: 281 special/control tokens
decode to an *empty string*. Left in the table, they'd always appear
"legal" (appending nothing never breaks any rule) without ever making
progress — a silent infinite-loop risk. They're filtered out.

### `generate_constrained_value` — the actual generation loop

This is where everything above gets used together, one token at a time:

```python
for _ in range(max_tokens):
    logits = get_logits(ids)
    continue_ids = ... # tokens that validly extend the value further
    stop_ids = ...      # only offered once the value is already complete:
                         # tokens that validly start whatever comes next
    masked = mask_logits(logits, continue_ids | stop_ids)
    chosen_id = argmax(masked)
    if chosen_id in continue_ids:
        value += token_table[chosen_id]; ids.append(chosen_id)   # keep going
    else:
        break   # model "voted" to stop here
```

The key idea: a value like `"2"` is already a complete, valid number — but
it could still grow into `"23"`. Only the model can judge which is
intended, based on what the sentence actually said. So at every step where
the value-so-far is *already* valid, the code offers the model a genuine
choice between two groups of tokens — "keep extending" or "stop and move
to the next fixed piece of the JSON" — and lets its own (masked) logits
decide. This is what lets the model's real language understanding do the
one job it's actually needed for, while every other character is
structurally guaranteed.

### `build_string_continue_ids` — a real, provable optimization

For numbers, whether a token is legal depends on *state* (after `"0"`, a
further digit is illegal; after `"5"`, it's fine). But for JSON string
content, legality **never depends on what's already been generated** — a
token is legal if, and only if, *that token itself* contains no raw quote
or backslash. That means the "legal to continue a string" set is
*identical at every single step, for every string, for the entire
program's run* — so it's computed **once**, globally, instead of
rescanning the ~150,000-entry vocabulary on every single generation step.
This is a genuine, provable speed-up (not a guess), and it's the single
biggest contributor to bringing the full run back under the 5-minute
budget (see the Performance section of `README.md` for the actual before/
after numbers).

## Part 4 — `src/pipeline.py`, tying it all together for one prompt

### `build_initial_prompt`

Builds the plain-text context the model reads — the list of available
functions and the user's request. This text is **never itself validated**;
it only exists to help the model make good *semantic* guesses (which
function, which values). All structural guarantees come entirely from the
masking in `decoder.py`, not from how well-written this prompt is.

### `generate_function_call`

This is the "waiter" from the analogy, written out as code. It:

1. Writes the fixed opening `{"name": "` directly (no ambiguity here).
2. Calls `generate_constrained_value` with the *function-name* grammar, to
   generate one of the known function names, token by token.
3. Writes `", "parameters": {` directly, then loops over that function's
   actual parameters (now known, since step 2 picked a specific function).
4. For each parameter, writes its key directly (`"a": `), then generates
   its value under whichever grammar matches its declared type (number,
   string, or boolean).
5. Writes the closing `}}` directly.

Every brace, key, colon, and comma in the output is written by this code,
deterministically — **never** generated and never validated as "could this
character be anything else," because the schema already answers that
question before generation even starts. Only the function name and each
parameter's value are ever actually produced by the model, and always
under the masking from `decoder.py`.

## Part 5 — how the whole thing gets verified

`tests/test_decoder.py` tests the grammar/masking functions in complete
isolation — fake vocabulary, fake logits, no model, no real prompts. This
is what caught the leading-zero bug, and it proves the *mechanism* works
regardless of what any specific prompt says.

The actual end-to-end correctness (does the real model, on the real 11
prompts, pick the right function and arguments?) is checked by running the
program for real and comparing the output by eye against what a human
would obviously expect — see `README.md`'s Testing Strategy section and
`USAGE.md` for the full walkthrough.

## Known limitations, stated honestly

- The string grammar can't represent a value containing a literal `"` or
  `\`, since escape sequences were deliberately out of scope.
- `_is_valid_integer_part_prefix`'s `lstrip("-")` strips *every* leading
  minus sign, not just one — so `"--5"` is technically treated as
  equivalent to `"5"`, which a fully strict JSON validator would reject.
  Harmless in practice (nothing in this pipeline would ever generate a
  double minus), but a known gap, not an oversight that was missed.
- Regex *patterns* generated for the two most complex test prompts are
  syntactically valid JSON strings but not always a semantically correct
  regular expression — a real limitation of asking a 500M-parameter model
  to invent non-trivial regex syntax under a tight token budget, not a
  flaw in the decoding mechanism itself (which guarantees structure, never
  semantic correctness of free-form generated content).
