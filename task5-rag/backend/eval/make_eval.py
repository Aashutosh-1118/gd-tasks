"""Auto-generate a small evaluation set from the scraped archive.

    python -m eval.make_eval --n 20

For N random articles the LLM writes one question that only that article answers, plus the key
fact the answer must contain. A fixed list of out-of-scope questions is added so we can also
measure how often the bot correctly says "I don't know".
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.config import get_settings
from app.index import load_articles
from app.llm import build_llm

OUT_OF_SCOPE = [
    "Who won the 2022 FIFA World Cup?",
    "What is a good recipe for butter chicken?",
    "How do I train a neural network in PyTorch?",
    "What was the weather in London yesterday?",
    "Who is the current president of Brazil?",
    "What did the Federal Reserve of Mars announce this week?",
]


class QA(BaseModel):
    question: str = Field(description="A self-contained question that this article answers and few other articles would.")
    key_fact: str = Field(description="A short exact phrase or number (1-6 words) that a correct answer must contain.")


PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You write evaluation questions for a news chatbot. Never mention 'the article' in the question."),
        ("human", "Title: {title}\n\n{text}\n\nWrite one specific factual question and its key fact."),
    ]
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("eval/eval_set.json"))
    args = ap.parse_args()

    s = get_settings()
    articles = load_articles(s.articles_path)
    random.Random(args.seed).shuffle(articles)
    chain = PROMPT | build_llm(s).with_structured_output(QA)

    items = []
    for a in articles[: args.n]:
        try:
            qa = chain.invoke({"title": a["title"], "text": a["text"][:3500]})
        except Exception as exc:
            print("skip:", a["url"], exc)
            continue
        items.append({"question": qa.question, "key_fact": qa.key_fact, "expected_url": a["url"], "answerable": True})
    items += [{"question": q, "answerable": False} for q in OUT_OF_SCOPE]

    args.out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(items)} items to {args.out}. Skim it and fix any bad questions.")


if __name__ == "__main__":
    main()
