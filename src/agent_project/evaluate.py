import argparse
import json
from pathlib import Path
from typing import Any

from agent_project.llm import OpenRouterClient
from agent_project.rag import search
from agent_project.rag_graph import MIN_SCORE, TOP_K, RagAgent

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "eval"
TRACE_DIR = ROOT / "traces"


def load_questions() -> list[dict[str, Any]]:
    return json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))


def save(name: str, data: Any) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False)
    (EVAL_DIR / name).write_text(text + "\n", encoding="utf-8")


def evaluate_retrieval() -> dict[str, Any]:
    rows = []
    for q in load_questions():
        if q["expected"] == "use_tool":
            continue  # answered by a trip tool, not by the documents
        # an unclear question is searched together with the user's clarification
        query = f"{q['question']} {q.get('clarification', '')}".strip()
        hits = search(query, TOP_K)
        ids = [hit["id"] for hit in hits]
        row = {"id": q["id"], "top": [(h["id"], h["score"]) for h in hits]}
        if q["expected_chunks"]:
            ranks = [i + 1 for i, cid in enumerate(ids) if cid in q["expected_chunks"]]
            row["hit_at_1"] = bool(ranks) and ranks[0] == 1
            row["hit_at_k"] = bool(ranks)
            row["reciprocal_rank"] = 1 / ranks[0] if ranks else 0.0
        else:
            # nothing should be found, so a high score here is a false alarm
            row["top_score"] = hits[0]["score"]
            row["passes_min_score"] = hits[0]["score"] >= MIN_SCORE
        rows.append(row)

    scored = [r for r in rows if "hit_at_k" in r]
    summary = {
        "questions_with_expected_chunks": len(scored),
        "hit_at_1": round(sum(r["hit_at_1"] for r in scored) / len(scored), 3),
        f"hit_at_{TOP_K}": round(sum(r["hit_at_k"] for r in scored) / len(scored), 3),
        "mrr": round(sum(r["reciprocal_rank"] for r in scored) / len(scored), 3),
        "no_answer_questions_passing_min_score": sum(
            r.get("passes_min_score", False) for r in rows
        ),
    }
    result = {"k": TOP_K, "min_score": MIN_SCORE, "summary": summary, "rows": rows}
    save("retrieval_results.json", result)
    return result


def behaviour_ok(q: dict[str, Any], run: dict[str, Any]) -> bool:
    status, cited = run["status"], run["cited"]
    if q["expected"] == "abstain":
        return status == "abstained"
    if status != "answered":
        return False
    if q["expected"] == "search_again":
        return run["searches"] >= 2
    if q["expected"] == "ask_user":
        return run["asked_user"]
    if q["expected"] == "use_tool":
        return any(c.startswith("tool#") for c in cited)
    return True


def evaluate_answers(only: list[str] | None = None) -> dict[str, Any]:
    rows = []
    for q in load_questions():
        if only and q["id"] not in only:
            continue
        agent = RagAgent(OpenRouterClient(), TRACE_DIR / f"eval-{q['id']}.jsonl")
        state = agent.ask(q["question"])
        asked_user = False
        if state["status"] == "needs_clarification" and q.get("clarification"):
            asked_user = True
            state = agent.clarify(q["clarification"])
        result = state["result"] or {}
        cited = [c["id"] for c in result.get("citations", [])]
        text = result.get("answer") or result.get("missing") or ""
        run = {
            "id": q["id"],
            "expected": q["expected"],
            "status": state["status"],
            "asked_user": asked_user,
            "searches": len(state["searches"]),
            "steps": state["steps"],
            "cost_usd": round(state["cost"], 6),
            "rejected_answers": sum("Answer rejected" in n for n in state["notes"]),
            "cited": cited,
            "text": text,
        }
        run["behaviour_ok"] = behaviour_ok(q, run)
        if q["expected_chunks"] and run["status"] == "answered":
            run["cites_expected_chunk"] = any(c in q["expected_chunks"] for c in cited)
        if q["must_mention"] and run["status"] == "answered":
            run["mentions_key_fact"] = all(
                word.lower() in text.lower() for word in q["must_mention"]
            )
        rows.append(run)
        print(f"{q['id']} {run['status']:<20} ok={run['behaviour_ok']}")

    answered = [r for r in rows if "cites_expected_chunk" in r]
    facts = [r for r in rows if "mentions_key_fact" in r]
    summary = {
        "questions": len(rows),
        "behaviour_ok": sum(r["behaviour_ok"] for r in rows),
        "cites_expected_chunk": f"{sum(r['cites_expected_chunk'] for r in answered)}"
        f"/{len(answered)}",
        "mentions_key_fact": f"{sum(r['mentions_key_fact'] for r in facts)}"
        f"/{len(facts)}",
        "rejected_answers": sum(r["rejected_answers"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
    }
    data = {"summary": summary, "rows": rows}
    if not only:
        save("answer_results.json", data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval or answers.")
    parser.add_argument("part", choices=["retrieval", "answers"])
    parser.add_argument("--only", nargs="*", help="question ids, e.g. q09")
    cli = parser.parse_args()
    if cli.part == "retrieval":
        result = evaluate_retrieval()
    else:
        # live: uses the model and spends credit
        result = evaluate_answers(cli.only)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
