import json
import re
from datetime import date

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.config import Settings
from app.index import run_index
from app.main import create_app
from app.models import ChatTurn, Filters
from app.rag import GroundedAnswer, RagEngine

ARTICLES = [
    ("rbi", "RBI keeps repo rate unchanged at 5.5 percent in December policy", "2026-12-05T05:00:00Z",
     "The Reserve Bank of India monetary policy committee kept the repo rate unchanged at 5.5 percent. Governor said inflation "
     "is expected to stay low and the central bank maintained a neutral stance. Banks and borrowers see no change in loan EMIs."),
    ("adani1", "Adani Enterprises plans new airport investment", "2026-11-20T05:00:00Z",
     "Adani Enterprises announced a large investment in airports and said the Adani Group will raise funds through bonds. "
     "The Adani Group chairman said construction would begin next year across several cities."),
    ("adani2", "Adani Ports reports record cargo volumes", "2026-12-15T05:00:00Z",
     "Adani Ports handled record cargo volumes in November, the Adani Group company said. Container traffic rose sharply "
     "compared with the same month last year according to the exchange filing."),
    ("tcs", "TCS wins large cloud deal from European retailer", "2026-12-10T05:00:00Z",
     "Tata Consultancy Services won a multi year cloud transformation contract worth hundreds of millions of dollars. "
     "TCS shares gained on the Bombay Stock Exchange after the announcement."),
    ("gold", "Gold prices climb as dollar weakens", "2026-12-12T05:00:00Z",
     "Gold prices rose in Indian commodity markets as the dollar weakened and investors looked for safe havens. "
     "Silver also gained while crude oil traded flat."),
]


@pytest.fixture
def settings(tmp_path):
    arts = []
    for aid, title, pub, text in ARTICLES:
        arts.append({"id": aid, "title": title, "url": f"https://news.test/{aid}", "source": "livemint",
                     "published": pub, "author": "Staff", "text": text, "content_hash": aid})
    (tmp_path).mkdir(exist_ok=True)
    (tmp_path / "articles.jsonl").write_text("\n".join(json.dumps(a) for a in arts), encoding="utf-8")
    return Settings(data_dir=tmp_path, min_similarity=0.2, top_k=4, candidate_k=10, chunk_size=400, chunk_overlap=50,
                    _env_file=None)


class StubLLM(RunnableLambda):
    """Behaves like a chat model: condense step returns text, structured step cites the best-matching block."""

    def __init__(self):
        super().__init__(lambda pv: AIMessage(content="What is the latest on Adani Group?"))
        self.answer_calls = 0
        self.mode = "cite"

    def with_structured_output(self, schema, **kw):
        def fn(pv):
            self.answer_calls += 1
            text = pv.to_string()
            q = text.split("Question:")[-1].lower()
            blocks = re.findall(r"^\[(\d+)\] (.+?) \|", text, re.M)
            if self.mode == "refuse":
                return GroundedAnswer(answerable=False, answer="")
            if self.mode == "uncited":
                return GroundedAnswer(answerable=True, answer="Something plausible.", cited_sources=[])
            pick = next((n for n, title in blocks if any(w in title.lower() for w in re.findall(r"[a-z]+", q) if len(w) > 2 and w not in {"what", "did", "its", "the"})), blocks[0][0])
            return GroundedAnswer(answerable=True, answer=f"Grounded fact [{pick}] and a bogus cite [9].", cited_sources=[int(pick)])
        return RunnableLambda(fn)


@pytest.fixture
def engine(settings, embeddings):
    run_index(settings, reset=True, embeddings=embeddings)
    return RagEngine(settings, embeddings=embeddings, llm=StubLLM())


def test_index_is_idempotent(settings, embeddings):
    a = run_index(settings, reset=True, embeddings=embeddings)
    b = run_index(settings, reset=False, embeddings=embeddings)  # re-run must not duplicate
    assert a["collection_size"] == b["collection_size"] == a["chunks"]


def test_hybrid_retrieval_finds_the_right_article(engine):
    hits, best = engine.retrieve("What did RBI announce in its policy on the repo rate?")
    assert hits[0].chunk.meta["article_id"] == "rbi" and best > 0.2


def test_company_and_date_filters(engine):
    hits, _ = engine.retrieve("latest news", Filters(company="adani"))
    assert hits and {h.chunk.meta["article_id"] for h in hits} <= {"adani1", "adani2"}
    hits, _ = engine.retrieve("Adani", Filters(company="adani", date_from=date(2026, 12, 1)))
    assert {h.chunk.meta["article_id"] for h in hits} == {"adani2"}
    hits, _ = engine.retrieve("Adani", Filters(company="adani", date_to=date(2026, 11, 30)))
    assert {h.chunk.meta["article_id"] for h in hits} == {"adani1"}


def test_recency_intent_orders_newest_first(engine):
    hits, _ = engine.retrieve("latest on Adani Group", Filters())
    stamps = [h.chunk.meta["published_ts"] for h in hits]
    assert stamps == sorted(stamps, reverse=True)
    assert hits[0].chunk.meta["article_id"] == "adani2"


def test_grounded_answer_has_clean_renumbered_citations(engine):
    r = engine.chat("What did RBI announce in its last policy?")
    assert r.grounded
    assert r.answer == "Grounded fact [1] and a bogus cite ."  # bogus [9] stripped
    assert [s.url for s in r.sources] == ["https://news.test/rbi"] and r.sources[0].id == 1


def test_off_topic_question_says_idk_without_calling_llm(engine):
    r = engine.chat("Give me a recipe for butter chicken with naan")
    assert not r.grounded and r.sources == [] and r.answer.startswith("I don't know")
    assert engine.llm.answer_calls == 0  # gated before generation


def test_model_refusal_and_uncited_answers_become_idk(engine):
    engine.llm.mode = "refuse"
    assert not engine.chat("What did RBI announce?").grounded
    engine.llm.mode = "uncited"
    assert not engine.chat("What did RBI announce?").grounded


def test_filters_that_match_nothing_explain_themselves(engine):
    r = engine.chat("RBI repo rate", filters=Filters(company="Infosys"))
    assert not r.grounded and "filters" in r.answer


def test_follow_up_is_rewritten_with_history(engine):
    history = [ChatTurn(role="user", content="Tell me about Adani Ports"), ChatTurn(role="assistant", content="Record cargo [1].")]
    r = engine.chat("and what about its group?", history)
    assert r.standalone_question == "What is the latest on Adani Group?"


def test_api_contract(engine):
    app = create_app()
    app.state.engine = engine
    with TestClient(app) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "ok" and h["articles"] == 5
        ok = c.post("/api/chat", json={"message": "What did RBI announce in its policy?"})
        assert ok.status_code == 200 and ok.json()["sources"][0]["url"] == "https://news.test/rbi"
        assert c.post("/api/chat", json={"message": ""}).status_code == 422
        bad = c.post("/api/chat", json={"message": "x", "filters": {"date_from": "not-a-date"}})
        assert bad.status_code == 422
