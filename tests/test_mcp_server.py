import asyncio

from agent_project.mcp_server import mcp


def call(name, arguments):
    content, result = asyncio.run(mcp.call_tool(name, arguments))
    return result


def test_server_tools() -> None:
    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert names == {"list_trips", "get_exchange_rate", "get_settlement", "add_expense"}


def test_settlement_through_mcp() -> None:
    result = call("get_settlement", {"trip_id": "T01"})
    assert result["transfers"][0]["amount_pln"] == 207.07


def test_add_expense_through_mcp() -> None:
    tram = {
        "trip_id": "T01",
        "date": "2026-11-08",
        "payer": "Ania",
        "amount": 90.0,
        "currency": "CZK",
        "description": "Tram tickets",
        "split_between": ["Ania", "Kuba"],
    }
    assert call("add_expense", tram)["ok"] is True
    assert call("add_expense", tram)["error"] == "already_exists"


def test_same_validation_as_agent() -> None:
    result = call("get_settlement", {"trip_id": "Prague"})
    assert result["error"] == "invalid_arguments"
