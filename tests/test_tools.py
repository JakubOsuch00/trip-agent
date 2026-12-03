import urllib.error

from agent_project import tools
from agent_project.tools import TOOLS, execute_tool, load_state, tool_schemas


def test_list_trips() -> None:
    result = execute_tool("list_trips", {})
    assert [trip["id"] for trip in result["trips"]] == ["T01", "T02", "T03"]


def test_get_trip_not_found() -> None:
    assert execute_tool("get_trip", {"trip_id": "T99"}) == {
        "ok": False,
        "error": "not_found",
        "trip_id": "T99",
    }


def test_rate_on_working_day() -> None:
    result = execute_tool(
        "get_exchange_rate", {"currency": "CZK", "date": "2026-11-06"}
    )
    assert result["rate"] == 0.1805
    assert result["rate_date"] == "2026-11-06"
    assert result["table_no"] == "217/A/NBP/2026"


def test_weekend_uses_last_working_day() -> None:
    result = execute_tool(
        "get_exchange_rate", {"currency": "CZK", "date": "2026-11-08"}
    )
    assert result["rate_date"] == "2026-11-06"


def test_holiday_uses_day_before() -> None:
    # 11 November is a public holiday in Poland
    result = execute_tool(
        "get_exchange_rate", {"currency": "HUF", "date": "2026-11-11"}
    )
    assert result["rate_date"] == "2026-11-10"


def test_currency_not_in_table_a() -> None:
    result = execute_tool(
        "get_exchange_rate", {"currency": "RSD", "date": "2026-11-03"}
    )
    assert result["error"] == "rate_not_found"


def test_pln_needs_no_rate() -> None:
    result = execute_tool(
        "get_exchange_rate", {"currency": "PLN", "date": "2026-11-08"}
    )
    assert result["rate"] == 1.0


def test_future_date() -> None:
    result = execute_tool(
        "get_exchange_rate", {"currency": "EUR", "date": "2099-01-01"}
    )
    assert result["error"] == "date_in_future"


def test_nbp_down(monkeypatch) -> None:
    def broken(url):
        raise urllib.error.URLError("no connection")

    monkeypatch.setattr(tools, "fetch_json", broken)
    result = execute_tool(
        "get_exchange_rate", {"currency": "EUR", "date": "2026-11-06"}
    )
    assert result["error"] == "nbp_unavailable"


def test_settlement_prague() -> None:
    result = execute_tool("get_settlement", {"trip_id": "T01"})
    assert result["ok"]
    assert result["total_pln"] == 1556.51
    assert result["transfers"] == [
        {"from": "Ania", "to": "Kuba", "amount_pln": 207.07},
        {"from": "Bartek", "to": "Kuba", "amount_pln": 157.47},
    ]
    balances = [person["balance_pln"] for person in result["people"].values()]
    assert round(sum(balances), 2) == 0


def test_settlement_rounds_half_up() -> None:
    # 450 CZK * 0.1805 = 81.225 PLN
    result = execute_tool("get_settlement", {"trip_id": "T01"})
    taxi = [line for line in result["expenses"] if line["expense_id"] == "E06"][0]
    assert taxi["amount_pln"] == 81.23


def test_settlement_belgrade_fails() -> None:
    result = execute_tool("get_settlement", {"trip_id": "T02"})
    assert result["error"] == "rate_not_found"
    assert result["currency"] == "RSD"


TAXI = {
    "trip_id": "T01",
    "date": "2026-11-08",
    "payer": "Bartek",
    "amount": 450.0,
    "currency": "CZK",
    "description": "Taxi",
    "split_between": ["Ania", "Bartek", "Kuba"],
}
TRAM = {**TAXI, "payer": "Ania", "amount": 90.0, "description": "Tram tickets"}


def say_yes(name, check):
    return True


def say_no(name, check):
    return False


def test_add_expense() -> None:
    result = execute_tool("add_expense", TRAM)
    assert result["ok"] and result["added"]["id"] == "E07"
    assert load_state("added_expenses.json")[0]["description"] == "Tram tickets"
    # the new expense is now part of the settlement
    assert execute_tool("get_settlement", {"trip_id": "T01"})["total_pln"] == 1572.76


def test_add_expense_already_exists() -> None:
    result = execute_tool("add_expense", TAXI)
    assert result["error"] == "already_exists"
    assert result["expense"]["id"] == "E06"
    assert load_state("added_expenses.json") == []


def test_add_expense_twice() -> None:
    execute_tool("add_expense", TRAM)
    assert execute_tool("add_expense", TRAM)["error"] == "already_exists"


def test_add_expense_checks_trip_data() -> None:
    assert execute_tool("add_expense", {**TRAM, "trip_id": "T99"})["error"] == (
        "not_found"
    )
    assert execute_tool("add_expense", {**TRAM, "payer": "Ola"})["error"] == (
        "unknown_person"
    )
    assert execute_tool("add_expense", {**TRAM, "date": "2026-11-20"})["error"] == (
        "date_outside_trip"
    )
    assert execute_tool("add_expense", {**TRAM, "amount": -5.0})["error"] == (
        "invalid_arguments"
    )
    assert load_state("added_expenses.json") == []


def test_send_without_confirm_sends_nothing() -> None:
    result = execute_tool("send_settlement", {"trip_id": "T01"})
    assert result["error"] == "confirmation_required"
    assert result["messages"][0] == {
        "to": "Ania",
        "text": "Please send 207.07 PLN to Kuba for Prague weekend.",
    }
    assert load_state("outbox.json") == []


def test_send_declined() -> None:
    result = execute_tool("send_settlement", {"trip_id": "T01"}, say_no)
    assert result["error"] == "user_declined"
    assert load_state("outbox.json") == []


def test_send_confirmed_then_already_sent() -> None:
    first = execute_tool("send_settlement", {"trip_id": "T01"}, say_yes)
    second = execute_tool("send_settlement", {"trip_id": "T01"}, say_yes)
    assert first["ok"] and first["sent"] == 2
    assert second["error"] == "already_sent"
    assert len(load_state("outbox.json")) == 1


def test_send_checks_before_asking() -> None:
    asked = []

    def remember(name, check):
        asked.append(name)
        return True

    result = execute_tool("send_settlement", {"trip_id": "T02"}, remember)
    assert result["error"] == "rate_not_found"
    assert asked == []


def test_model_cannot_confirm_by_itself() -> None:
    result = execute_tool("send_settlement", {"trip_id": "T01", "confirmed": True})
    assert result["error"] == "invalid_arguments"
    assert load_state("outbox.json") == []


def test_unknown_tool() -> None:
    assert execute_tool("delete_trip", {"trip_id": "T01"})["error"] == "unknown_tool"


def test_bad_arguments() -> None:
    assert execute_tool("get_trip", {"trip_id": "Prague"})["error"] == (
        "invalid_arguments"
    )
    assert execute_tool("get_trip", {"trip_id": "T01", "x": 1})["error"] == (
        "invalid_arguments"
    )
    bad_date = {"currency": "EUR", "date": "2026-02-30"}
    assert execute_tool("get_exchange_rate", bad_date)["error"] == "invalid_arguments"


def test_invalid_json() -> None:
    assert execute_tool("get_trip", "{not json")["error"] == "invalid_json"


def test_schemas_match_tools() -> None:
    names = [schema["function"]["name"] for schema in tool_schemas()]
    assert names == [*TOOLS, "final_answer"]
