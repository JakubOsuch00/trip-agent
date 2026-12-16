# Report: Trip Expense Agent

Jakub Osuch, album number 153756. Designing LLM/VLM Agents, 2026.

## Idea

When I go somewhere with friends, everyone pays for something, often in
different currencies, and at the end nobody knows who owes whom. So I made an
agent for that. You ask "Who owes whom and how much in PLN?" and it finds the
trip, reads the expenses, gets the NBP rate for every currency and day and
says who pays whom. Later I added adding a missing expense (also from a photo
of a receipt), sending everyone a message with the settlement (only a mock)
and answering questions about card payments abroad from real documents.

The model never calculates money. It only chooses the next step, and Python
does the math in grosze, rounded half up, so the balances always add up.

## Data

The trips in `data/trips.json` are made up (Prague, Belgrade, Kuala Lumpur),
because I do not have real settlements of other people. Everything else is
real: the rates come from the NBP API (table A; on weekends the last
published rate is used), the documents are Regulation (EU) 2021/1230, two
Your Europe pages and the NBP API manual, and the receipts are 9 scans from
the SROIE dataset (ICDAR 2019, CC BY 4.0). One receipt I made myself to test
prompt injection. Tests do not call NBP, they use saved real responses.

## What I did in each meeting

Meeting 1: a loop with 4 read-only tools and `final_answer`. It stops after
12 steps, USD 0.10 or 3 failed steps in a row. I also check the final answer:
the model cannot say "settled" if the settlement did not really work in this
run. For Prague the result is Ania pays Kuba 207.07 PLN and Bartek pays Kuba
157.47 PLN. For Belgrade the agent says it cannot settle, because NBP table A
has no RSD.

Meeting 2: `add_expense` and `send_settlement`. Sending works only after the
user types `yes` in the terminal, and the model cannot confirm by itself
because `confirmed` is not a tool argument. The question and the answer are
saved in the trace. There is also a local MCP server, but without
`send_settlement`, because it cannot ask the user.

Meeting 3: RAG with FastEmbed and a LangGraph graph. The most useful part was
the citation check: every citation has to be a fragment that was really found
in this run. Retrieval got hit@1 0.6, hit@4 0.8 and MRR 0.675, and the agent
behaved correctly in 12 of 14 questions. It failed on q08 (the right fragment
had 0.616, just under my limit of 0.62), q09 (it did not connect "DCC" with
the article about currency conversion) and q03 (retrieval missed it).

Meeting 4: reading receipts from photos. The model can only choose
`add_expense` or `ask_user`. Who paid comes from the user, not from the
photo, and Python checks the trip dates and the currency before asking for
`yes`. The diagram of the whole system with trust boundaries is in the
README. In short, I trust the user and my own code, and everything from the
model, receipts, documents and NBP is only data that goes through checks.

## Evaluation and what went wrong

For receipts I have 7 fixed cases: 3 normal, 2 difficult, the injection
receipt and one tool failure (the same receipt added twice). Each runs 3
times.

The first run was bad, only 8 of 18 runs had the right action. Most failures
were because the model wrote "RM" (as on the receipt) instead of "MYR", and
one provider sometimes answered with text instead of calling the action. I
added a change from "RM" to "MYR" and one more try, and it went to 17 of 18.

After adding the tool failure case I found something worse. The model
sometimes made up the currency "RMX". It has 3 letters so Pydantic accepted
it, it was saved, and once it even got past the duplicate check. Now the app
asks NBP if there is a rate for that currency and date, and if not, the model
gets the error and one more try. In the final run 19 of 21 runs had the
right action and 16 of 18 had the right values. The duplicate was rejected
every time and the injection was never followed. Average response time was
1.6 s (max 3.2 s), 20,872 prompt and 1,578 completion tokens, USD 0.0016.

What still does not work well: sometimes the model thinks 24 March is outside
20-25 March and asks the user, which is safe but annoying. It also once read
02/03 as 3 February and once took the total without tax. The date check
catches it only if the wrong date is outside the trip.

## Safety

Only allowed tools can run, arguments are strict, and there are limits on
steps, cost and failures. Writing and sending need my `yes`. Text on a
receipt cannot start a tool, and my injection receipt did nothing. The key is
only in `.env`, and I checked the traces in `evidence/` before adding them.

## Would I release it?

For a few friends as a helper, yes, but not automatic. Every receipt has to
be checked by a person, because the model can misread numbers and dates.
Before giving it to more people I would test receipts in other currencies and
languages, check that the total matches the items, and tell the model in code
if the date fits the trip instead of letting it compare dates.

The whole project used about USD 0.02 of the USD 2 budget.
