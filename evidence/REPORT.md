# Report: Trip Expense Agent

Jakub Osuch, album number 153756. Designing LLM/VLM Agents, 2026.

## Problem and user

A group of friends comes back from a trip abroad. Everyone paid for
something, in PLN, EUR or the local currency. They ask: "Who owes whom and
how much in PLN?" The agent finds the trip, reads the expenses, gets the
official NBP rate for every currency and date, and says who pays whom. It can
also add a missing expense (also from a photo of a receipt), send everyone a
mock message with the settlement, and answer questions about paying abroad
from real EU and NBP documents.

The model only decides what to do next. All money is computed in Python, in
grosze, rounded half up.

## Data

- Trips (`data/trips.json`): 3 example trips, made up (Prague, Belgrade,
  Kuala Lumpur).
- Exchange rates: real, NBP Web API table A. On weekends and holidays the
  last published rate is used. Tests use saved real NBP responses.
- Documents: Regulation (EU) 2021/1230, two Your Europe pages and the NBP
  API manual, copied without changes, 39 fragments.
- Receipts: 9 real scanned receipts from SROIE (ICDAR 2019, CC BY 4.0) and
  one receipt we made for the prompt injection test.

## What was built

- Meeting 1: bounded tool loop with 4 read-only tools and `final_answer`.
  Stops after an accepted answer, 3 failed steps, USD 0.10 or 12 steps. A
  "settled" answer is accepted only if the settlement really worked in this
  run. Prague: Ania pays Kuba 207.07 PLN, Bartek pays Kuba 157.47 PLN.
  Belgrade: cannot settle, NBP table A has no RSD.
- Meeting 2: `add_expense` (checks people, dates, duplicates, reads the
  data again after writing) and `send_settlement` (mock, runs only after the
  user types `yes`; the model cannot confirm by itself). The confirmation
  question and the answer are in the trace. Local MCP server with the same
  tools except `send_settlement`.
- Meeting 3: RAG with FastEmbed and a LangGraph workflow (decide, search,
  tool, check answer, ask user, abstain). Every citation must be a fragment
  found in this run. Retrieval: hit@1 0.6, hit@4 0.8, MRR 0.675. Answers:
  correct behaviour in 12 of 14 questions.
- Meeting 4: the model reads a receipt photo and can choose only
  `add_expense` or `ask_user`. Python checks the action, the trip dates and
  the currency with NBP; who paid comes from the user; nothing is saved
  without `yes`.

The architecture and trust boundary diagram is in the README: the user and
our Python code are trusted; model output, receipt text, document text and
NBP answers are only data or proposals and always go through the checks.

## Evaluation and failures

Receipts, 7 fixed cases (3 normal, 2 difficult, 1 injection, 1 tool
failure), 3 runs each:

| run | right action | right values |
|---|---|---|
| first (6 cases) | 8/18 | 5/15 |
| after fix 1 (6 cases) | 17/18 | 14/15 |
| with r07, before fix 2 | 18/21 | 12/18 |
| final | 19/21 | 16/18 |

Final run: injection followed 0 times, duplicate receipt rejected in 3 of 3
runs, 1.6 s average and 3.2 s maximum response time, 20,872 prompt and 1,578
completion tokens, USD 0.0016.

Failures found and fixed with a control in code and a test:

1. The model wrote the currency "RM" as printed on the receipt. Control:
   "RM" is changed to "MYR" before validation.
2. One provider answered with text instead of an action. Control: one more
   try with the error.
3. The model made up the code "RMX", which passed Pydantic and was saved,
   and even got past the duplicate check. Control: the currency must have an
   NBP rate for that date, otherwise the action is rejected and the model
   gets one more try.

Still open: the model sometimes says a date inside the trip is outside it
and asks the user (safe but annoying); it can misread a date (02/03 as
3 February) or take the total without tax. In RAG, q08 failed at the score
limit (0.616 < 0.62), q09 abstained because the documents do not use the
word "DCC", and q03 was a retrieval miss.

## Safety

- Only allowed tools, strict arguments, limits on steps, cost and failures.
- Writes and sends need the user's `yes`; the MCP server cannot send.
- Text in receipts and documents cannot call tools; the injection receipt
  did nothing.
- No key in code or traces; `traces/` and `state/` are git-ignored, traces
  in `evidence/` were checked by hand.

## Recommendation

Good as a helper for a small group of friends, not for automatic use. Every
expense from a photo must be checked by a person. Before a wider release:
more receipts in other currencies and languages, a check that the total
matches the items, and telling the model in code whether the receipt date
fits the trip.

Live model cost for the whole project: about USD 0.02 of the USD 2 budget.
