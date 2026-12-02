from typing import Any

from mcp.server.fastmcp import FastMCP

from agent_project.tools import TOOLS, execute_tool

# send_settlement is not here, this server cannot ask the user to confirm
mcp = FastMCP("trip-expenses")


@mcp.tool(description=TOOLS["list_trips"][2])
def list_trips() -> dict[str, Any]:
    return execute_tool("list_trips", {})


@mcp.tool(description=TOOLS["get_exchange_rate"][2])
def get_exchange_rate(currency: str, date: str) -> dict[str, Any]:
    return execute_tool("get_exchange_rate", {"currency": currency, "date": date})


@mcp.tool(description=TOOLS["get_settlement"][2])
def get_settlement(trip_id: str) -> dict[str, Any]:
    return execute_tool("get_settlement", {"trip_id": trip_id})


@mcp.tool(description=TOOLS["add_expense"][2])
def add_expense(
    trip_id: str,
    date: str,
    payer: str,
    amount: float,
    currency: str,
    description: str,
    split_between: list[str],
) -> dict[str, Any]:
    args = {
        "trip_id": trip_id,
        "date": date,
        "payer": payer,
        "amount": amount,
        "currency": currency,
        "description": description,
        "split_between": split_between,
    }
    return execute_tool("add_expense", args)


if __name__ == "__main__":
    mcp.run()
