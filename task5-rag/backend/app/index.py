"""Chunk the scraped articles, embed them and store them in ChromaDB.

    python -m app.index            # incremental (upsert; safe to re-run)
    python -m app.index --reset    # rebuild the collection from scratch
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, get_settings
from .embeddings import build_embeddings

log = logging.getLogger("indexer")


def open_store(s: Settings, embeddings: Embeddings) -> Chroma:
    s.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=s.collection_name,
        embedding_function=embeddings,
        persist_directory=str(s.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},  # similarity = 1 - distance
    )


def load_articles(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m app.scrape` first.")
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _epoch(iso: str | None) -> int:
    if not iso:
        return 0
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp())


def build_chunks(articles: list[dict], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    for a in articles:
        for i, body in enumerate(splitter.split_text(a["text"])):
            chunk_id = f"{a['id']}:{i}"
            docs.append(
                Document(
                    id=chunk_id,
                    # The title is part of the embedded text: it carries the company / event name
                    # that body chunks often leave out ("the company said ...").
                    page_content=f"{a['title']}\n\n{body}",
                    metadata={
                        "chunk_id": chunk_id,
                        "article_id": a["id"],
                        "chunk_index": i,
                        "title": a["title"],
                        "url": a["url"],
                        "source": a.get("source") or "",
                        "published": a.get("published") or "",
                        "published_ts": _epoch(a.get("published")),
                        "author": a.get("author") or "",
                    },
                )
            )
    return docs


def run_index(s: Settings, reset: bool = False, embeddings: Embeddings | None = None, batch: int = 128) -> dict:
    articles = load_articles(s.articles_path)
    embeddings = embeddings or build_embeddings(s.embedding_model)
    store = open_store(s, embeddings)
    if reset:
        store.delete_collection()
        store = open_store(s, embeddings)

    docs = build_chunks(articles, s.chunk_size, s.chunk_overlap)
    log.info("%d articles -> %d chunks", len(articles), len(docs))
    for start in range(0, len(docs), batch):
        part = docs[start : start + batch]
        store.add_documents(part, ids=[d.id for d in part])  # same id = overwrite, so re-runs never duplicate
        log.info("embedded %d / %d chunks", min(start + batch, len(docs)), len(docs))
    return {"articles": len(articles), "chunks": len(docs), "collection_size": store._collection.count()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop the collection first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run_index(get_settings(), reset=args.reset), indent=2))


if __name__ == "__main__":
    main()
