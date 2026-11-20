from typing import Any

from mcp.server.fastmcp import FastMCP

from agent_project.tools import TOOLS, execute_tool

# send_application is not exposed: this server cannot ask the user to confirm
mcp = FastMCP("job-search")


@mcp.tool(description=TOOLS["search_offers"][2])
def search_offers(
    query: str, location: str | None = None, level: str | None = None, limit: int = 10
) -> dict[str, Any]:
    args = {"query": query, "location": location, "level": level, "limit": limit}
    return execute_tool("search_offers", args)


@mcp.tool(description=TOOLS["check_match"][2])
def check_match(offer_ids: list[str]) -> dict[str, Any]:
    return execute_tool("check_match", {"offer_ids": offer_ids})


@mcp.tool(description=TOOLS["save_offer"][2])
def save_offer(offer_id: str) -> dict[str, Any]:
    return execute_tool("save_offer", {"offer_id": offer_id})


if __name__ == "__main__":
    mcp.run()
