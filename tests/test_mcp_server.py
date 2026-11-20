import asyncio

from agent_project.mcp_server import mcp


def call(name, arguments):
    return asyncio.run(mcp.call_tool(name, arguments))


def test_server_lists_three_tools() -> None:
    tools = asyncio.run(mcp.list_tools())
    names = {tool.name for tool in tools}
    assert names == {"search_offers", "check_match", "save_offer"}
    assert "send_application" not in names


def test_save_offer_through_mcp() -> None:
    first = call("save_offer", {"offer_id": "J01"})
    second = call("save_offer", {"offer_id": "J01"})
    assert first[1]["ok"] is True
    assert second[1]["error"] == "already_exists"


def test_invalid_arguments_through_mcp() -> None:
    result = call("save_offer", {"offer_id": "first one"})
    assert result[1]["error"] == "invalid_arguments"
