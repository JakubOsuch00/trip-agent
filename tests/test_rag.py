import json

import numpy as np

from agent_project.rag import INDEX_DIR, MAX_CHUNK_CHARS, make_chunks, search


def test_every_chunk_keeps_its_source() -> None:
    chunks = make_chunks()
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
    for chunk in chunks:
        assert chunk["source"].endswith(".md")
        assert chunk["url"].startswith("https://")
        assert chunk["section"] and chunk["text"]
        assert len(chunk["text"]) <= MAX_CHUNK_CHARS + 200


def test_saved_index_matches_documents() -> None:
    # if this fails, run: uv run python -m agent_project.rag build
    saved = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    assert saved["chunks"] == make_chunks()
    vectors = np.load(INDEX_DIR / "embeddings.npy")
    assert vectors.shape == (len(saved["chunks"]), 384)


def test_search_finds_the_right_document() -> None:
    atm = search("Can my bank charge more for an ATM withdrawal in euro abroad?")
    assert atm[0]["id"] == "your_europe_payments_faq#1"

    hotel = search("Can a hotel keep money blocked on my card after I paid?")
    assert "your_europe_payments#10" in [hit["id"] for hit in hotel[:3]]

    nbp = search("Which NBP table has buy and sell prices?")
    assert nbp[0]["id"] == "nbp_web_api#1"


def test_search_results_are_sorted() -> None:
    hits = search("currency conversion charges", k=5)
    scores = [hit["score"] for hit in hits]
    assert len(hits) == 5
    assert scores == sorted(scores, reverse=True)
