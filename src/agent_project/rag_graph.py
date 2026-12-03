import argparse
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import Field

from agent_project.llm import ModelClient, OpenRouterClient
from agent_project.rag import search
from agent_project.tools import (
    TOOLS,
    StrictArgs,
    execute_tool,
    function_schema,
    parse_arguments,
    tool_schemas,
)
from agent_project.tracing import append_trace

TRACE_DIR = Path(__file__).resolve().parents[2] / "traces"

MIN_SCORE = 0.62
TOP_K = 4
MAX_SEARCHES = 2
MAX_STEPS = 12
MAX_COST_USD = 0.10
MAX_FAILURES = 3
# this workflow only reads trip data, it never changes it
READ_TOOLS = ["list_trips", "get_trip", "get_exchange_rate", "get_settlement"]


class SearchArgs(StrictArgs):
    query: str = Field(
        min_length=3, max_length=200, description="What to look for in the documents."
    )


class AnswerArgs(StrictArgs):
    text: str = Field(
        min_length=1, max_length=2000, description="Answer based only on evidence."
    )
    citations: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Ids of the evidence used, e.g. 'nbp_web_api#1' or 'tool#1'.",
    )


class AskUserArgs(StrictArgs):
    question: str = Field(
        min_length=1, max_length=300, description="Question for the user."
    )


class AbstainArgs(StrictArgs):
    missing: str = Field(
        min_length=1,
        max_length=500,
        description="What information is missing in the documents.",
    )


ACTIONS = {
    "search_documents": (
        SearchArgs,
        "Search the documents about paying abroad (EU rules on payments and "
        "currency conversion, NBP exchange rate API). Returns fragments.",
    ),
    "answer": (
        AnswerArgs,
        "Answer the question using only the evidence, and cite the evidence ids.",
    ),
    "ask_user": (
        AskUserArgs,
        "Ask the user a question when the request is not clear.",
    ),
    "abstain": (
        AbstainArgs,
        "Say that the documents do not answer the question and name what is missing.",
    ),
}

SYSTEM_PROMPT = """You answer questions about paying abroad and about the \
user's trips. You know only what is in the evidence: document fragments and \
tool results. Do not use your own knowledge.
Each turn call exactly one tool:
- search_documents: search the documents. If the fragments are weak or do not \
answer the question, search once more with other words.
- answer: only when the evidence answers the question. Cite the ids of the \
evidence you used.
- ask_user: when the question is ambiguous, for example it does not say which \
fee, card or trip it is about.
- abstain: when the evidence does not contain the answer. Say what is missing.
- list_trips, get_trip, get_exchange_rate, get_settlement: facts about the \
user's trips and NBP rates."""


class State(TypedDict, total=False):
    question: str
    clarification: str | None
    evidence: dict[str, dict[str, Any]]
    searches: list[dict[str, Any]]
    notes: list[str]
    action: dict[str, Any] | None
    steps: int
    cost: float
    failures: int
    status: str | None
    result: dict[str, Any] | None


def action_schemas() -> list[dict[str, Any]]:
    schemas = [function_schema(name, m, d) for name, (m, d) in ACTIONS.items()]
    for schema in tool_schemas():
        if schema["function"]["name"] in READ_TOOLS:
            schemas.append(schema)
    return schemas


def build_prompt(state: State) -> str:
    lines = [f"Question: {state['question']}"]
    if state.get("clarification"):
        lines.append(f"User clarification: {state['clarification']}")
    lines += ["", "Evidence:"]
    if not state["evidence"]:
        lines.append("(none yet)")
    for item in state["evidence"].values():
        lines.append(f"[{item['id']}] {item['source']} - {item['section']}")
        lines.append(item["text"])
    lines += ["", f"Searches done: {len(state['searches'])} of {MAX_SEARCHES}"]
    for done in state["searches"]:
        lines.append(f"- '{done['query']}': best score {done['best_score']}")
    if state["notes"]:
        lines += ["", "Notes from the application:"]
        lines += [f"- {note}" for note in state["notes"]]
    lines += ["", "Choose the next step by calling one tool."]
    return "\n".join(lines)


def check_action(
    state: State, calls: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str | None]:
    if not calls:
        return None, "No tool was called. Call exactly one tool."
    name, raw = calls[0]["name"], calls[0].get("arguments")

    if name in ACTIONS:
        args, error = parse_arguments(ACTIONS[name][0], raw)
        if error:
            return None, f"{name} was rejected: {json.dumps(error)}"
        args = args.model_dump()
    elif name in READ_TOOLS:
        args = raw
    elif name in TOOLS:
        return None, f"{name} is not allowed here, this workflow does not change data."
    else:
        return None, f"Unknown tool {name}."

    if name == "search_documents" and len(state["searches"]) >= MAX_SEARCHES:
        return None, "Search limit reached. Answer, ask the user or abstain."
    if name == "answer" and not state["evidence"]:
        return None, "There is no evidence yet, so you cannot answer. Search first."
    return {"name": name, "args": args}, None


def build_graph(client: ModelClient, trace_path: Path, checkpointer=None):
    schemas = action_schemas()

    def decide(state: State) -> State:
        step = state["steps"] + 1
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(state)},
        ]
        try:
            response = client.complete(messages, schemas)
        except Exception as exc:
            append_trace(trace_path, "model_error", {"step": step, "error": repr(exc)})
            return {
                "steps": step,
                "status": "stopped",
                "result": {"reason": "model_error"},
            }

        usage = response.get("usage") or {}
        cost = state["cost"] + float(usage.get("cost") or 0.0)
        append_trace(
            trace_path,
            "model_response",
            {
                "step": step,
                "text": response.get("text"),
                "tool_calls": response.get("tool_calls"),
                "finish_reason": response.get("finish_reason"),
                "model": response.get("model"),
                "provider": response.get("provider"),
                "latency_ms": response.get("latency_ms"),
                "usage": usage,
                "cost_usd": float(usage.get("cost") or 0.0),
                "total_cost_usd": round(cost, 6),
            },
        )
        action, problem = check_action(state, response.get("tool_calls") or [])
        append_trace(
            trace_path, "action", {"step": step, "action": action, "problem": problem}
        )
        notes, failures = state["notes"], state["failures"]
        if problem:
            notes, failures = notes + [problem], failures + 1
        return {
            "steps": step,
            "cost": cost,
            "action": action,
            "notes": notes,
            "failures": failures,
        }

    def search_node(state: State) -> State:
        query = state["action"]["args"]["query"]
        hits = search(query, TOP_K)
        kept = [hit for hit in hits if hit["score"] >= MIN_SCORE]
        evidence = dict(state["evidence"])
        for hit in kept:
            evidence[hit["id"]] = hit
        best = hits[0]["score"] if hits else 0.0
        done = {"query": query, "best_score": best, "kept": [h["id"] for h in kept]}
        notes = state["notes"]
        if not kept:
            notes = notes + [
                f"Search '{query}' found nothing with score {MIN_SCORE} or more."
            ]
        append_trace(
            trace_path,
            "search",
            {
                "step": state["steps"],
                "query": query,
                "results": [{"id": h["id"], "score": h["score"]} for h in hits],
                "kept": done["kept"],
            },
        )
        return {
            "evidence": evidence,
            "searches": state["searches"] + [done],
            "notes": notes,
            "failures": 0,
        }

    def tool_node(state: State) -> State:
        name, args = state["action"]["name"], state["action"]["args"]
        result = execute_tool(name, args)
        append_trace(
            trace_path,
            "tool_result",
            {"step": state["steps"], "name": name, "arguments": args, "result": result},
        )
        if not result.get("ok"):
            note = f"{name} failed: {json.dumps(result)}"
            return {"notes": state["notes"] + [note], "failures": state["failures"] + 1}
        evidence = dict(state["evidence"])
        tool_id = f"tool#{sum(1 for k in evidence if k.startswith('tool#')) + 1}"
        evidence[tool_id] = {
            "id": tool_id,
            "source": name,
            "section": json.dumps(args) if isinstance(args, dict) else str(args),
            "text": json.dumps(result, ensure_ascii=False),
        }
        return {"evidence": evidence, "failures": 0}

    def check_answer(state: State) -> State:
        args = state["action"]["args"]
        unknown = [c for c in args["citations"] if c not in state["evidence"]]
        append_trace(
            trace_path,
            "citation_check",
            {
                "step": state["steps"],
                "citations": args["citations"],
                "unknown": unknown,
            },
        )
        if unknown:
            note = f"Answer rejected: {unknown} were not retrieved. Cite evidence ids."
            return {"notes": state["notes"] + [note], "failures": state["failures"] + 1}
        sources = []
        for cid in args["citations"]:
            item = state["evidence"][cid]
            sources.append(
                {
                    "id": cid,
                    "source": item["source"],
                    "section": item["section"],
                    "url": item.get("url", ""),
                }
            )
        return {
            "status": "answered",
            "result": {"answer": args["text"], "citations": sources},
        }

    def ask_user(state: State) -> State:
        question = state["action"]["args"]["question"]
        return {"status": "needs_clarification", "result": {"question": question}}

    def abstain(state: State) -> State:
        action = state.get("action")
        if action and action["name"] == "abstain":
            missing = action["args"]["missing"]
        else:
            # decided by the application: no search found any evidence
            missing = (
                f"No document fragment scored {MIN_SCORE} or more in "
                f"{len(state['searches'])} searches."
            )
        return {"status": "abstained", "result": {"missing": missing}}

    def stop(state: State) -> State:
        if state["failures"] >= MAX_FAILURES:
            reason = "too_many_failures"
        elif state["cost"] >= MAX_COST_USD:
            reason = "budget_exceeded"
        else:
            reason = "step_limit"
        return {"status": "stopped", "result": {"reason": reason}}

    def over_limit(state: State) -> bool:
        return (
            state["steps"] >= MAX_STEPS
            or state["cost"] >= MAX_COST_USD
            or state["failures"] >= MAX_FAILURES
        )

    def after_decide(state: State) -> str:
        if state.get("status") == "stopped":
            return END
        action = state.get("action")
        if action is None:
            return "stop" if over_limit(state) else "decide"
        routes = {
            "search_documents": "search",
            "answer": "check_answer",
            "ask_user": "ask_user",
            "abstain": "abstain",
        }
        return routes.get(action["name"], "tool")

    def after_search(state: State) -> str:
        # the next step depends on the evidence found
        if state["searches"][-1]["kept"]:
            return "decide"
        if len(state["searches"]) >= MAX_SEARCHES and not state["evidence"]:
            return "abstain"
        return "stop" if over_limit(state) else "decide"

    def after_check(state: State) -> str:
        if state.get("status") == "answered":
            return END
        return "stop" if over_limit(state) else "decide"

    def after_tool(state: State) -> str:
        return "stop" if over_limit(state) else "decide"

    graph = StateGraph(State)
    graph.add_node("decide", decide)
    graph.add_node("search", search_node)
    graph.add_node("tool", tool_node)
    graph.add_node("check_answer", check_answer)
    graph.add_node("ask_user", ask_user)
    graph.add_node("abstain", abstain)
    graph.add_node("stop", stop)
    graph.add_edge(START, "decide")
    graph.add_conditional_edges(
        "decide",
        after_decide,
        [
            "decide",
            "search",
            "tool",
            "check_answer",
            "ask_user",
            "abstain",
            "stop",
            END,
        ],
    )
    graph.add_conditional_edges("search", after_search, ["decide", "abstain", "stop"])
    graph.add_conditional_edges("tool", after_tool, ["decide", "stop"])
    graph.add_conditional_edges("check_answer", after_check, ["decide", "stop", END])
    graph.add_edge("ask_user", END)
    graph.add_edge("abstain", END)
    graph.add_edge("stop", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


class RagAgent:
    def __init__(self, client: ModelClient, trace_path: Path | None = None) -> None:
        self.trace_path = trace_path or (
            TRACE_DIR / f"rag-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        )
        self.graph = build_graph(client, self.trace_path)
        # the checkpointer keeps the state of this thread between calls
        self.config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        self.config["recursion_limit"] = 60

    def _run(self, update: dict[str, Any]) -> State:
        state = self.graph.invoke(update, self.config)
        append_trace(
            self.trace_path,
            "run_finished",
            {
                "status": state["status"],
                "steps": state["steps"],
                "total_cost_usd": round(state["cost"], 6),
                "searches": state["searches"],
                "result": state["result"],
            },
        )
        return state

    def ask(self, question: str) -> State:
        append_trace(self.trace_path, "run_started", {"question": question})
        start = {
            "question": question,
            "clarification": None,
            "evidence": {},
            "searches": [],
            "notes": [],
            "action": None,
            "steps": 0,
            "cost": 0.0,
            "failures": 0,
            "status": None,
            "result": None,
        }
        return self._run(start)

    def clarify(self, text: str) -> State:
        # same thread: evidence and searches from before are kept
        append_trace(self.trace_path, "clarification", {"text": text})
        return self._run({"clarification": text, "status": None, "action": None})


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about payments.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--mermaid", action="store_true", help="print the graph")
    cli = parser.parse_args()

    if cli.mermaid:
        graph = build_graph(None, TRACE_DIR / "unused.jsonl")
        print(graph.get_graph().draw_mermaid())
        return

    agent = RagAgent(OpenRouterClient())
    state = agent.ask(cli.question)
    while state["status"] == "needs_clarification":
        print(f"Agent asks: {state['result']['question']}")
        state = agent.clarify(input("Your answer: "))
    print(f"Status: {state['status']}")
    print(f"Steps: {state['steps']}, cost: USD {state['cost']:.6f}")
    print(f"Trace: {agent.trace_path.relative_to(TRACE_DIR.parent)}")
    print(json.dumps(state["result"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
