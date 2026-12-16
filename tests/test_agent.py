import json

from conftest import RecordingMockClient, reply

from agent_project import MockClient
from agent_project.agent import EXAMPLE_GOAL, run_agent
from agent_project.tools import load_state

SETTLED = {
    "trip_id": "T01",
    "status": "settled",
    "summary": "Ania and Bartek pay Kuba.",
}
CANNOT = {"trip_id": "T02", "status": "cannot_settle", "summary": "No RSD rate."}


def _events(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_happy_path(tmp_path) -> None:
    client = MockClient(
        [
            reply(("list_trips", {})),
            reply(("get_trip", {"trip_id": "T01"})),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")

    assert result.stop_reason == "final_answer"
    assert result.steps == 4
    transfers = result.final_answer["settlement"]["transfers"]
    assert transfers[0] == {"from": "Ania", "to": "Kuba", "amount_pln": 207.07}

    events = _events(result.trace_path)
    assert events[0]["event"] == "run_started"
    assert events[-1]["payload"]["stop_reason"] == "final_answer"
    responses = [e for e in events if e["event"] == "model_response"]
    assert all("latency_ms" in e["payload"] for e in responses)
    assert all("cost_usd" in e["payload"] for e in responses)
    assert all("provider" in e["payload"] for e in responses)


def test_missing_rate_changes_the_answer(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("get_settlement", {"trip_id": "T02"})),
            reply(("get_exchange_rate", {"currency": "RSD", "date": "2026-11-03"})),
            reply(("final_answer", CANNOT)),
        ]
    )
    result = run_agent(
        "Settle the Belgrade trip.", client, trace_path=tmp_path / "t.jsonl"
    )

    assert json.loads(client.seen[1][-1]["content"])["error"] == "rate_not_found"
    assert result.stop_reason == "final_answer"
    assert result.final_answer["problem"]["currency"] == "RSD"


def test_settled_without_settlement_is_rejected(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("final_answer", SETTLED)),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")

    assert json.loads(client.seen[1][-1]["content"])["error"] == "final_answer_rejected"
    assert result.stop_reason == "final_answer"


def test_cannot_settle_needs_a_real_failure(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", {**CANNOT, "trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")
    assert json.loads(client.seen[2][-1]["content"])["error"] == "final_answer_rejected"


TAXI = {
    "trip_id": "T01",
    "date": "2026-11-08",
    "payer": "Bartek",
    "amount": 450.0,
    "currency": "CZK",
    "description": "Taxi",
    "split_between": ["Ania", "Bartek", "Kuba"],
}
SEND_GOAL = "Add the taxi Bartek paid and send everyone the settlement."


def test_already_exists_goes_back_to_model(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("add_expense", TAXI)),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(SEND_GOAL, client, trace_path=tmp_path / "t.jsonl")
    assert json.loads(client.seen[1][-1]["content"])["error"] == "already_exists"
    assert result.final_answer["settlement"]["total_pln"] == 1556.51


def test_settlement_is_computed_again_after_adding(tmp_path) -> None:
    tram = {**TAXI, "payer": "Ania", "amount": 90.0, "description": "Tram"}
    client = RecordingMockClient(
        [
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("add_expense", tram)),
            reply(("final_answer", SETTLED)),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(SEND_GOAL, client, trace_path=tmp_path / "t.jsonl")
    # the old settlement does not count after the data changed
    assert json.loads(client.seen[3][-1]["content"])["error"] == (
        "final_answer_rejected"
    )
    assert result.final_answer["settlement"]["total_pln"] == 1572.76


def test_send_without_confirmation_is_blocked(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("send_settlement", {"trip_id": "T01"})),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    run_agent(SEND_GOAL, client, trace_path=tmp_path / "t.jsonl")
    observation = json.loads(client.seen[1][-1]["content"])
    assert observation["error"] == "confirmation_required"
    assert load_state("outbox.json") == []


def test_send_declined_by_user(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("send_settlement", {"trip_id": "T01"})),
            reply(("send_settlement", {"trip_id": "T01"})),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(
        SEND_GOAL,
        client,
        trace_path=tmp_path / "t.jsonl",
        confirm=lambda name, check: False,
    )
    assert json.loads(client.seen[1][-1]["content"])["error"] == "user_declined"
    events = _events(result.trace_path)
    asked = [e for e in events if e["event"] == "confirmation_requested"]
    answered = [e for e in events if e["event"] == "confirmation_answered"]
    assert len(asked) == 1
    assert asked[0]["payload"]["messages"][0]["to"] == "Ania"
    assert answered[0]["payload"]["confirmed"] is False
    # asking again is blocked, the user is not asked twice
    assert json.loads(client.seen[2][-1]["content"])["error"] == "duplicate_call"
    assert load_state("outbox.json") == []


def test_send_confirmed_by_user(tmp_path) -> None:
    client = MockClient(
        [
            reply(("send_settlement", {"trip_id": "T01"})),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    result = run_agent(
        SEND_GOAL,
        client,
        trace_path=tmp_path / "t.jsonl",
        confirm=lambda name, check: True,
    )
    assert load_state("outbox.json")[0]["trip_id"] == "T01"
    names = [e["event"] for e in _events(result.trace_path)]
    # request, then the answer, then the result of the tool
    i = names.index("confirmation_requested")
    assert names[i + 1 : i + 3] == ["confirmation_answered", "tool_result"]


def test_three_failed_steps_stop_the_run(tmp_path) -> None:
    client = MockClient(
        [
            reply(("delete_trip", {})),
            reply(("get_trip", {"trip_id": "T99"})),
            reply(text="Ania owes Kuba about 200 PLN."),
            reply(("list_trips", {})),
        ]
    )
    result = run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")
    assert result.stop_reason == "too_many_failures"
    assert result.steps == 3


def test_identical_call_is_not_executed_twice(tmp_path) -> None:
    client = RecordingMockClient(
        [
            reply(("get_trip", {"trip_id": "T01"})),
            reply(("get_trip", '{"trip_id":"T01"}')),
            reply(("get_settlement", {"trip_id": "T01"})),
            reply(("final_answer", SETTLED)),
        ]
    )
    run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")
    assert json.loads(client.seen[2][-1]["content"])["error"] == "duplicate_call"


def test_step_limit(tmp_path) -> None:
    client = MockClient([reply(("get_trip", {"trip_id": f"T0{i}"})) for i in range(5)])
    result = run_agent(
        EXAMPLE_GOAL, client, max_steps=2, trace_path=tmp_path / "t.jsonl"
    )
    assert result.stop_reason == "step_limit"
    assert result.steps == 2


def test_step_limit_has_hard_cap(tmp_path) -> None:
    days = [f"2026-11-{i:02d}" for i in range(1, 21)]
    client = MockClient(
        [reply(("get_exchange_rate", {"currency": "PLN", "date": d})) for d in days]
    )
    result = run_agent(
        EXAMPLE_GOAL, client, max_steps=50, trace_path=tmp_path / "t.jsonl"
    )
    assert result.steps == 12


def test_budget_limit(tmp_path) -> None:
    client = MockClient(
        [
            reply(("list_trips", {}), cost=0.06),
            reply(("get_trip", {"trip_id": "T01"}), cost=0.06),
            reply(("get_trip", {"trip_id": "T02"}), cost=0.06),
        ]
    )
    result = run_agent(EXAMPLE_GOAL, client, trace_path=tmp_path / "t.jsonl")
    assert result.stop_reason == "budget_exceeded"
    assert result.steps == 2


def test_model_error_is_traced(tmp_path) -> None:
    result = run_agent(EXAMPLE_GOAL, MockClient([]), trace_path=tmp_path / "t.jsonl")
    assert result.stop_reason == "model_error"
    assert _events(result.trace_path)[1]["event"] == "model_error"
