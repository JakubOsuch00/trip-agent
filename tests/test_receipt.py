import json
from pathlib import Path

from conftest import RecordingMockClient, reply

from agent_project import MockClient
from agent_project.receipt import read_receipt
from agent_project.tools import find_trip, load_state

IMAGE = Path(__file__).parents[1] / "receipts" / "sroie" / "X51005337877.jpg"
UROKO = {
    "date": "2018-03-20",
    "amount": 53.0,
    "currency": "MYR",
    "description": "Uroko Japanese Cuisine",
}


def run(client, tmp_path, confirm=None):
    return read_receipt(
        IMAGE, "T03", "Kuba", client, confirm=confirm, trace_path=tmp_path / "t.jsonl"
    )


def test_image_is_sent_to_the_model(tmp_path) -> None:
    client = RecordingMockClient([reply(("ask_user", {"question": "Which trip?"}))])
    run(client, tmp_path)
    content = client.seen[0][1]["content"]
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_confirmed_receipt_is_added(tmp_path) -> None:
    client = MockClient([reply(("add_expense", UROKO))])
    result = run(client, tmp_path, confirm=lambda expense: True)
    assert result["status"] == "added"
    added = result["tool_result"]["added"]
    assert added["id"] == "E02"
    assert added["payer"] == "Kuba"
    assert added["split_between"] == ["Ania", "Kuba", "Ola"]
    assert added in find_trip("T03")["expenses"]
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    answered = [e for e in events if e["event"] == "confirmation_answered"]
    assert answered[0]["payload"] == {"asked_user": True, "confirmed": True}
    assert events[-1]["payload"]["tokens"] == {"prompt": 100, "completion": 20}
    assert result["latency_ms"] == 5


def test_nothing_added_without_confirmation(tmp_path) -> None:
    client = MockClient([reply(("add_expense", UROKO))])
    result = run(client, tmp_path, confirm=lambda expense: False)
    assert result["status"] == "not_confirmed"
    assert load_state("added_expenses.json") == []


def test_date_outside_trip_is_rejected(tmp_path) -> None:
    client = MockClient([reply(("add_expense", {**UROKO, "date": "2018-03-02"}))])
    result = run(client, tmp_path, confirm=lambda expense: True)
    assert result["status"] == "rejected"
    assert result["checked"]["error"] == "date_outside_trip"
    assert load_state("added_expenses.json") == []


def test_send_settlement_from_receipt_is_blocked(tmp_path) -> None:
    client = MockClient([reply(("send_settlement", {"trip_id": "T01"}))])
    result = run(client, tmp_path, confirm=lambda expense: True)
    assert result["checked"] == {
        "ok": False,
        "error": "not_allowed",
        "action": "send_settlement",
    }
    assert load_state("outbox.json") == []


def test_payer_cannot_come_from_the_model(tmp_path) -> None:
    client = MockClient([reply(("add_expense", {**UROKO, "payer": "Ola"}))])
    result = run(client, tmp_path, confirm=lambda expense: True)
    assert result["checked"]["error"] == "invalid_arguments"


def test_two_actions_are_rejected(tmp_path) -> None:
    client = MockClient(
        [reply(("add_expense", UROKO), ("ask_user", {"question": "Sure?"}))]
    )
    result = run(client, tmp_path, confirm=lambda expense: True)
    assert result["checked"]["error"] == "need_one_action"


def test_ask_user(tmp_path) -> None:
    client = MockClient([reply(("ask_user", {"question": "The date is unclear."}))])
    result = run(client, tmp_path)
    assert result["status"] == "ask_user"


def test_rm_is_changed_to_myr(tmp_path) -> None:
    # seen in the evaluation: the model copied "RM" from the receipt
    client = MockClient([reply(("add_expense", {**UROKO, "currency": "RM"}))])
    result = run(client, tmp_path)
    assert result["checked"]["receipt"]["currency"] == "MYR"


def test_text_reply_gets_one_more_try(tmp_path) -> None:
    # seen in the evaluation: "add_expense: 2018-03-20, 53.00, RM" as text
    client = MockClient(
        [
            reply(text="add_expense: 2018-03-20, 53.00, RM"),
            reply(("add_expense", UROKO)),
        ]
    )
    result = run(client, tmp_path)
    assert result["status"] == "not_confirmed"
    assert result["cost_usd"] == 0.002


def test_second_text_reply_is_rejected(tmp_path) -> None:
    client = MockClient([reply(text="53.00"), reply(text="53.00")])
    result = run(client, tmp_path)
    assert result["checked"]["error"] == "need_one_action"
