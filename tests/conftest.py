import copy
import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from agent_project import MockClient, tools

_ids = itertools.count(1)
NBP_RESPONSES = json.loads(
    (Path(__file__).parent / "nbp_responses.json").read_text(encoding="utf-8")
)


@pytest.fixture(autouse=True)
def saved_nbp(monkeypatch):
    # real NBP responses saved earlier, tests never call the API
    def fake_fetch(url):
        if url not in NBP_RESPONSES:
            raise AssertionError(f"no saved NBP response for {url}")
        return NBP_RESPONSES[url]

    monkeypatch.setattr(tools, "fetch_json", fake_fetch)


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    # tests never write to the real state/ folder
    monkeypatch.setattr(tools, "STATE_DIR", tmp_path / "state")


def reply(
    *calls: tuple[str, dict[str, Any] | str],
    text: str | None = None,
    cost: float = 0.001,
) -> dict[str, Any]:
    return {
        "text": text,
        "tool_calls": [
            {
                "id": f"call_{next(_ids)}",
                "name": name,
                "arguments": args if isinstance(args, str) else json.dumps(args),
            }
            for name, args in calls
        ],
        "finish_reason": "tool_calls" if calls else "stop",
        "model": "mock",
        "provider": "mock",
        "latency_ms": 5,
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost},
    }


class RecordingMockClient(MockClient):
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        super().__init__(responses)
        self.seen: list[list[dict[str, Any]]] = []

    def complete(self, messages, tools=None):
        self.seen.append(copy.deepcopy(messages))
        return super().complete(messages, tools)
