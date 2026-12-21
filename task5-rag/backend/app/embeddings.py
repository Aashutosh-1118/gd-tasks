"""Local sentence-transformer embeddings (no API key, runs on CPU)."""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

# BGE models retrieve noticeably better when queries (not documents) carry this prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class QueryPrefixedEmbeddings(HuggingFaceEmbeddings):
    query_prefix: str = ""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(self.query_prefix + text)


def build_embeddings(model_name: str) -> QueryPrefixedEmbeddings:
    return QueryPrefixedEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        query_prefix=BGE_QUERY_PREFIX if "bge" in model_name.lower() else "",
    )
