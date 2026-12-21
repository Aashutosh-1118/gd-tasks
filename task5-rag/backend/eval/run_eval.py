"""Score the chatbot on eval/eval_set.json.

    python -m eval.run_eval

Metrics
  retrieval_hit@k   the expected article is among the retrieved chunks (retrieval quality)
  citation_correct  the expected article is among the answer's cited sources (citation quality)
  fact_present      the key fact appears in the answer text (answer accuracy, string match)
  idk_correct       out-of-scope questions are refused (hallucination control)
  false_refusal     answerable questions the bot refused anyway
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.models import Filters
from app.rag import RagEngine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=Path("eval/eval_set.json"))
    args = ap.parse_args()

    items = json.loads(args.file.read_text(encoding="utf-8"))
    engine = RagEngine(get_settings())
    rows = []
    for it in items:
        q = it["question"]
        hits, best = engine.retrieve(q, Filters())
        resp = engine.chat(q)
        row = {"question": q, "answerable": it["answerable"], "grounded": resp.grounded, "best_sim": round(best, 3)}
        if it["answerable"]:
            urls_retrieved = {h.chunk.meta["url"] for h in hits}
            urls_cited = {s.url for s in resp.sources}
            row |= {
                "retrieval_hit": it["expected_url"] in urls_retrieved,
                "citation_correct": it["expected_url"] in urls_cited,
                "fact_present": it["key_fact"].lower() in resp.answer.lower(),
            }
        rows.append(row)
        print(("OK  " if row.get("fact_present", not row["grounded"]) else "MISS"), q[:90], f"(sim {row['best_sim']})")

    pos = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]

    def pct(xs: list[bool]) -> str:
        return f"{100 * sum(xs) / len(xs):.0f}%" if xs else "n/a"

    print("\n--- results ---")
    print("retrieval_hit@k  :", pct([r["retrieval_hit"] for r in pos]))
    print("citation_correct :", pct([r["citation_correct"] for r in pos]))
    print("fact_present     :", pct([r["fact_present"] for r in pos]))
    print("false_refusal    :", pct([not r["grounded"] for r in pos]))
    print("idk_correct      :", pct([not r["grounded"] for r in neg]))
    if neg:
        print("best_sim on out-of-scope (use to tune MIN_SIMILARITY):", sorted(r["best_sim"] for r in neg))
    Path("eval/last_run.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
