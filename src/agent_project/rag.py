import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = ROOT / "knowledge"
INDEX_DIR = ROOT / "index"
CACHE_DIR = ROOT / ".cache" / "fastembed"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_CHUNK_CHARS = 800

_model = None
_index = None


def read_document(path: Path) -> dict[str, Any]:
    title, url = path.stem, ""
    sections = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("Source: "):
            url = line[len("Source: ") :].split(" ")[0]
        elif line.startswith("## "):
            sections.append({"section": line[3:].strip(), "lines": []})
        elif sections and line.strip():
            sections[-1]["lines"].append(line.strip())
    return {"source": path.name, "title": title, "url": url, "sections": sections}


def make_chunks() -> list[dict[str, Any]]:
    chunks = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        doc = read_document(path)
        number = 0
        for section in doc["sections"]:
            # long sections are split at line ends, a chunk never cuts a line
            parts, current = [], ""
            for line in section["lines"]:
                if current and len(current) + len(line) > MAX_CHUNK_CHARS:
                    parts.append(current)
                    current = ""
                current = f"{current}\n{line}" if current else line
            if current:
                parts.append(current)
            for text in parts:
                number += 1
                chunks.append(
                    {
                        "id": f"{path.stem}#{number}",
                        "source": doc["source"],
                        "title": doc["title"],
                        "section": section["section"],
                        "url": doc["url"],
                        "text": text,
                    }
                )
    return chunks


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        _model = TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))
    return _model


def build_index() -> int:
    chunks = make_chunks()
    texts = [f"{c['section']}\n{c['text']}" for c in chunks]
    vectors = np.array(list(get_model().embed(texts)), dtype=np.float32)
    INDEX_DIR.mkdir(exist_ok=True)
    data = {"model": MODEL_NAME, "chunks": chunks}
    text = json.dumps(data, indent=2, ensure_ascii=False)
    (INDEX_DIR / "chunks.json").write_text(text + "\n", encoding="utf-8")
    np.save(INDEX_DIR / "embeddings.npy", vectors)
    return len(chunks)


def load_index() -> tuple[list[dict[str, Any]], np.ndarray]:
    global _index
    if _index is None:
        data = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(INDEX_DIR / "embeddings.npy")
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        _index = (data["chunks"], vectors)
    return _index


def search(query: str, k: int = 4) -> list[dict[str, Any]]:
    chunks, vectors = load_index()
    query_vector = np.array(next(get_model().query_embed([query])))
    query_vector = query_vector / np.linalg.norm(query_vector)
    scores = vectors @ query_vector
    best = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in best]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or search the index.")
    parser.add_argument("command", choices=["build", "search"])
    parser.add_argument("query", nargs="?")
    cli = parser.parse_args()
    if cli.command == "build":
        print(f"Indexed {build_index()} chunks with {MODEL_NAME}")
    else:
        for hit in search(cli.query or ""):
            print(f"{hit['score']:.3f}  {hit['id']}  {hit['section']}")


if __name__ == "__main__":
    main()
