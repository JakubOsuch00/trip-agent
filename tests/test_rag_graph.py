import json

import pytest
from conftest import reply

from agent_project import MockClient, rag_graph
from agent_project.rag import INDEX_DIR
from agent_project.rag_graph import MAX_SEARCHES, RagAgent

CHUNKS = {
    c["id"]: c
    for c in json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))[
        "chunks"
    ]
}
FRAUD = "your_europe_payments#7"
DCC = "eu_regulation_2021_1230#10"


def hits(*pairs):
    return [{**CHUNKS[cid], "score": score} for cid, score in pairs]


# fixed search results, so these tests check decisions, not retrieval
RESULTS = {
    "stolen card": hits((FRAUD, 0.74), ("your_europe_payments#3", 0.66)),
    "DCC": hits(("eu_regulation_2021_1230#7", 0.59), (DCC, 0.55)),
    "conversion at the point of sale": hits((DCC, 0.74)),
    "VAT refund": hits(("your_europe_payments#13", 0.60)),
    "VAT refund Serbia shop": hits(("your_europe_payments#2", 0.58)),
}


@pytest.fixture(autouse=True)
def fixed_search(monkeypatch):
    monkeypatch.setattr(rag_graph, "search", lambda query, k: RESULTS[query])


def ask(tmp_path, responses, question="How much do I pay if my card was stolen?"):
    agent = RagAgent(MockClient(responses), trace_path=tmp_path / "t.jsonl")
    return agent, agent.ask(question)


def events(tmp_path):
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_answer_with_verified_citation(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "At most 50 EUR.", "citations": [FRAUD]})),
        ],
    )
    assert state["status"] == "answered"
    citation = state["result"]["citations"][0]
    assert citation["source"] == "your_europe_payments.md"
    assert citation["url"].startswith("https://europa.eu/")


def test_citation_that_was_not_retrieved_is_rejected(tmp_path) -> None:
    other = "eu_regulation_2021_1230#3"
    _, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "50 EUR.", "citations": [other]})),
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
        ],
    )
    assert state["status"] == "answered"
    check = [e for e in events(tmp_path) if e["event"] == "citation_check"]
    assert check[0]["payload"]["unknown"] == [other]
    assert check[1]["payload"]["unknown"] == []


def test_answer_without_evidence_is_refused(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
        ],
    )
    assert state["status"] == "answered"
    assert "no evidence" in state["notes"][0]


def test_weak_search_then_better_query(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "DCC"})),
            reply(("search_documents", {"query": "conversion at the point of sale"})),
            reply(("answer", {"text": "They must show...", "citations": [DCC]})),
        ],
        question="What is DCC and should I accept it?",
    )
    assert state["status"] == "answered"
    assert [s["kept"] for s in state["searches"]] == [[], [DCC]]


def test_no_evidence_after_two_searches_abstains_without_model(tmp_path) -> None:
    agent, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "VAT refund"})),
            reply(("search_documents", {"query": "VAT refund Serbia shop"})),
        ],
        question="How much VAT refund do I get in Serbia?",
    )
    # the application decided to abstain, the model was asked only twice
    assert state["status"] == "abstained"
    assert state["steps"] == 2
    assert len(state["searches"]) == MAX_SEARCHES


def test_model_abstains_and_names_what_is_missing(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("abstain", {"missing": "Revolut weekend exchange rates."})),
        ],
        question="What rate does Revolut use on weekends?",
    )
    assert state["status"] == "abstained"
    assert state["result"]["missing"] == "Revolut weekend exchange rates."


def test_third_search_is_blocked(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("search_documents", {"query": "stolen card"})),
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
        ],
    )
    assert "Search limit reached" in state["notes"][-1]
    assert state["status"] == "answered"


def test_ask_user_then_continue_with_memory(tmp_path) -> None:
    agent, state = ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("ask_user", {"question": "Which fee do you mean?"})),
            reply(("answer", {"text": "At most 50 EUR.", "citations": [FRAUD]})),
        ],
        question="Is this fee allowed?",
    )
    assert state["status"] == "needs_clarification"
    assert state["result"]["question"] == "Which fee do you mean?"

    state = agent.clarify("The fee after my card was stolen.")
    # evidence from the first call is still there, no new search was needed
    assert state["status"] == "answered"
    assert len(state["searches"]) == 1
    assert state["clarification"] == "The fee after my card was stolen."


def test_trip_tool_result_can_be_cited(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("get_exchange_rate", {"currency": "CZK", "date": "2026-11-08"})),
            reply(("answer", {"text": "0.1805 from 6 Nov.", "citations": ["tool#1"]})),
        ],
        question="Which CZK rate is used for Sunday 8 November 2026?",
    )
    assert state["status"] == "answered"
    assert state["result"]["citations"][0]["source"] == "get_exchange_rate"
    assert '"rate_date": "2026-11-06"' in state["evidence"]["tool#1"]["text"]


def test_write_tools_are_not_allowed(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(("send_settlement", {"trip_id": "T01"})),
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
        ],
    )
    assert "not allowed" in state["notes"][0]
    assert state["status"] == "answered"


def test_three_failures_stop_the_run(tmp_path) -> None:
    _, state = ask(
        tmp_path,
        [
            reply(text="It is 50 EUR."),
            reply(("delete_everything", {})),
            reply(("answer", {"text": "50", "citations": [FRAUD]})),
        ],
    )
    assert state["status"] == "stopped"
    assert state["result"]["reason"] == "too_many_failures"


def test_trace_has_costs_and_provider(tmp_path) -> None:
    ask(
        tmp_path,
        [
            reply(("search_documents", {"query": "stolen card"})),
            reply(("answer", {"text": "50 EUR.", "citations": [FRAUD]})),
        ],
    )
    names = [e["event"] for e in events(tmp_path)]
    assert names[0] == "run_started" and names[-1] == "run_finished"
    responses = [e for e in events(tmp_path) if e["event"] == "model_response"]
    assert all("provider" in e["payload"] for e in responses)
    assert all("cost_usd" in e["payload"] for e in responses)
    assert all("latency_ms" in e["payload"] for e in responses)


def test_graph_has_every_step() -> None:
    graph = rag_graph.build_graph(None, INDEX_DIR / "unused.jsonl")
    nodes = set(graph.get_graph().nodes)
    for name in ["decide", "search", "tool", "check_answer", "ask_user", "abstain"]:
        assert name in nodes
