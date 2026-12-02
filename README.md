# Trip Expense Agent

Student project for **Designing LLM/VLM Agents**.

## Setup

```bash
uv sync --locked
cp .env.example .env
uv run pytest
```

Put the OpenRouter key from the instructor in `.env`. Never commit this file
or put the key in code, traces or reports.

## Project Brief

- **User:** a group of friends after a trip abroad. Everyone paid for
  something, in PLN, EUR or the local currency.
- **Typical request:** "We are back from the Prague weekend. Who owes whom and
  how much in PLN?"
- **Why an agent:** the answer needs several steps. The agent has to find the
  trip, read the expenses, get exchange rates and react to problems, for
  example a currency that NBP does not publish. What it does next depends on
  the tool results.
- **Data:**
  - `data/trips.json` - example trips with expenses (payer, amount,
    currency, date, who shares the cost).
  - Exchange rates come from the real NBP API (average rates, table A,
    `api.nbp.pl`, no key needed). NBP does not publish rates on weekends and
    holidays, so the last rate published on or before the expense date is
    used.
- **Good result:** for the Prague trip the agent says that Ania pays Kuba
  207.07 PLN and Bartek pays Kuba 157.47 PLN. For the Belgrade trip it says
  it cannot settle, because NBP table A has no RSD rate.
- **Not in scope:** real payments, bank card fees, rates other than NBP
  table A. The model never calculates money, Python does.

## How It Works

```text
goal -> model chooses a tool -> Python checks and runs it
     -> result goes back to the model -> decide again or stop
```

Read-only tools (`src/agent_project/tools.py`):

- `list_trips` - trips with ids, dates and participants.
- `get_trip` - one trip with all expenses.
- `get_exchange_rate` - NBP rate for a currency and date.
- `get_settlement` - converts every expense to PLN and computes who owes
  whom. Amounts are counted in grosze and rounded half up, so the balances
  always add up to zero.
- `final_answer` - ends the run with status `settled` or `cannot_settle`.

Tools that change something (Meeting 2):

- `add_expense` - adds a missing expense to `state/added_expenses.json`.
  Returns `not_found`, `unknown_person`, `date_outside_trip`, or
  `already_exists` if the same date, payer, amount and currency is already
  there. After writing, the trip is read again to check the expense was
  saved. You can undo it by removing the entry from the file.
- `send_settlement` - a mock, it only writes messages ("Please send X PLN to
  Y") to `state/outbox.json`. The first call only checks the trip and
  returns `confirmation_required`. Then the application asks the user in the
  terminal and only after `yes` the function runs again with
  `confirmed=True`. `confirmed` is not a tool argument, so the model cannot
  set it. Without a terminal (tests, web UI) nothing is sent. Returns
  `already_sent` for the same messages.
- `state/` is git-ignored.

```text
model: tool name + arguments
  -> Python: is the tool allowed? are the arguments valid?
  -> Python: does it need confirmation? ask the user
  -> Python: run the function, return ok or error
model: next decision based on the result
```

`mcp_server.py` is a local MCP server with `list_trips`, `get_exchange_rate`,
`get_settlement` and `add_expense`. It calls the same `execute_tool` as the
agent. `send_settlement` is not in the server because the server cannot ask
the user to confirm.

Every tool call is checked before it runs: unknown tool, invalid JSON and
wrong arguments (Pydantic, no extra fields, no type coercion) are returned
to the model as errors.

The loop in `src/agent_project/agent.py` stops when:

- `final_answer` is accepted. `settled` is accepted only if `get_settlement`
  worked for that trip in this run, `cannot_settle` only if it failed. The
  amounts in the answer are taken from `get_settlement`, not from the model;
- 3 steps in a row fail;
- the run costs USD 0.10 or more;
- the step limit is reached (default 10, maximum 12);
- the model client raises an error.

The same call is not run twice in one run (`duplicate_call`). Every run
writes a JSONL trace to `traces/` with each model decision, tool call,
result, provider, tokens, cost and latency.

## Commands

```bash
uv run pytest                 # tests, mock client and saved NBP responses
uv run ruff check .
uv run python -m agent_project.agent            # live run, spends credit
uv run python -m agent_project.agent "Settle the Belgrade trip." --max-steps 6
uv run python -m agent_project.ui               # web UI on 127.0.0.1:8000
uv run python -m agent_project.mcp_server       # local MCP server (stdio)
```

Tests never call OpenRouter or NBP. `tests/nbp_responses.json` holds real
NBP responses saved on 2026-12-02.

## Course Limits

- One model for all live work: `google/gemma-4-26b-a4b-it`.
- USD 2 per key for the whole course.
- In our code: at most 12 model steps and USD 0.10 per run.

Starter code (`llm.py`, `tracing.py`, `tests/test_setup.py`) comes from the
course template `patrykbart/llm-vlm-agents-course-template`.
