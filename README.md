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

## Questions About Paying Abroad (Meeting 3)

The agent can also answer questions like "The card terminal offered to
charge me in PLN, what must it tell me?" using real documents.

Documents in `knowledge/`, copied without changes, each with its source:

- Regulation (EU) 2021/1230 on cross-border payments, Articles 1-5.
- Your Europe: Payments, transfers and cheques in the EU, and its FAQ.
- NBP Web API user manual (excerpt).

The EU texts may be reused with the source given (CC BY 4.0 / Decision
2011/833/EU). The NBP page states no licence, so only a short excerpt is
used.

Index (`src/agent_project/rag.py`): every document is split by its `##`
sections into fragments of at most about 800 characters. Each fragment keeps
its id (for example `nbp_web_api#1`), file name, section and URL. Embeddings
are made locally with FastEmbed (`BAAI/bge-small-en-v1.5`). The model is
cached in `.cache/` (git-ignored); the index is saved in `index/` and can be
rebuilt with `uv run python -m agent_project.rag build`.

Workflow (`src/agent_project/rag_graph.py`, LangGraph):

```mermaid
graph TD;
	__start__ --> decide;
	decide -.-> search;
	decide -.-> tool;
	decide -.-> check_answer;
	decide -.-> ask_user;
	decide -.-> abstain;
	decide -.-> decide;
	decide -.-> stop;
	search -.-> decide;
	search -.-> abstain;
	search -.-> stop;
	tool -.-> decide;
	tool -.-> stop;
	check_answer -.-> __end__;
	check_answer -.-> decide;
	check_answer -.-> stop;
	ask_user --> __end__;
	abstain --> __end__;
	stop --> __end__;
```

- `decide`: the model picks one step: `search_documents`, `answer`,
  `ask_user`, `abstain`, or a read-only trip tool (`get_exchange_rate` and
  others). Python checks it first: at most 2 searches, no answer without
  evidence, tools that change data are not allowed here.
- `search`: only fragments with score 0.62 or more are kept as evidence. If
  two searches found nothing, the graph goes to `abstain` without asking the
  model.
- `check_answer`: every citation must be the id of a retrieved fragment or a
  tool result from this run, otherwise the answer goes back to `decide`.
- `ask_user`: the run stops with a question. The state is kept by the
  LangGraph checkpointer, so after the user's reply the agent continues with
  the evidence it already has.
- Limits are the same as in the main agent: 12 model steps, USD 0.10, 3
  failed steps in a row.

Retrieval and answers are tested separately: `tests/test_rag.py` uses the
real index, `tests/test_rag_graph.py` uses the mock client and fixed search
results.

### Evaluation

`eval/questions.json` has 14 questions: 8 normal ones, 1 that needs a second
search (DCC), 1 unclear one ("Is this fee allowed?"), 1 that needs a trip
tool, and 3 that the documents cannot answer (NBP table B schedule, Revolut
weekend rates, VAT refund in Serbia).

Retrieval only (`eval/retrieval_results.json`, no model, top 4):

- hit@1 0.6, hit@4 0.8, MRR 0.675 on the 10 document questions.
- All 3 unanswerable questions still get a fragment above 0.62 (0.64-0.67),
  so the score limit alone does not stop them. The model has to decide.

Answers (`eval/answer_results.json`, live, 2026-12-03, USD 0.0038 in total):

- Correct behaviour in 12 of 14 questions.
- Expected fragment cited in 7 of 8 document answers, key fact present in 4
  of 4, no answer rejected by the citation check.
- q02 needed a second search and then answered with 3 verified citations;
  q10 asked "which fee?" and answered after the clarification; q12-q14
  abstained.

Failures:

- q08 "Why does the NBP API answer with 404?" The right fragment scored
  0.616, just under 0.62. The model searched again with exactly the same
  query, got the same result, and the graph abstained. Causes: the limit is
  strict at the edge and repeating an identical query is allowed. A possible
  control is to reject a repeated query and ask for other words.
- q09 "What is DCC?" The agent found Article 4 but abstained because the
  documents never use the word "DCC". The answer was in the evidence, the
  model was too literal.
- q03 "Does my bank have to send me a message?" Retrieval missed Article 4(5),
  so the answer described the information shown before paying instead. This
  is a retrieval failure, not a generation one.

Traces: `evidence/m3-answer-with-citations.jsonl`, `m3-abstain.jsonl`,
`m3-search-again.jsonl`, `m3-ask-user.jsonl`.

## Commands

```bash
uv run pytest                 # tests, mock client and saved NBP responses
uv run ruff check .
uv run python -m agent_project.agent            # live run, spends credit
uv run python -m agent_project.agent "Settle the Belgrade trip." --max-steps 6
uv run python -m agent_project.ui               # web UI on 127.0.0.1:8000
uv run python -m agent_project.mcp_server       # local MCP server (stdio)
uv run python -m agent_project.rag build        # rebuild the index
uv run python -m agent_project.rag_graph "What must a card terminal show?"
uv run python -m agent_project.evaluate retrieval   # free, no model
uv run python -m agent_project.evaluate answers     # live, spends credit
```

Tests never call OpenRouter or NBP. `tests/nbp_responses.json` holds real
NBP responses saved on 2026-12-02.

## Course Limits

- One model for all live work: `google/gemma-4-26b-a4b-it`.
- USD 2 per key for the whole course.
- In our code: at most 12 model steps and USD 0.10 per run.

Starter code (`llm.py`, `tracing.py`, `tests/test_setup.py`) comes from the
course template `patrykbart/llm-vlm-agents-course-template`.
