# Task 5: Grounded chatbot on Indian financial news

Scraper (Livemint) -> ChromaDB index -> hybrid retrieval -> grounded LLM answer with citations -> React chat UI.

## Run it (about 15 minutes, most of it the scrape)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # set GROQ_API_KEY (or switch LLM_PROVIDER) and SCRAPER_CONTACT

python -m app.scrape --target 500                      # ~5-8 min, resumable, writes data/articles.jsonl
python -m app.index                                    # ~1-2 min on CPU, writes data/chroma
uvicorn app.main:app --port 8000                       # API

cd ../frontend && npm install && npm run dev           # UI on http://localhost:5173
```

Single-process deploy: `npm run build` in `frontend/`, and the FastAPI app serves `frontend/dist` itself.

Tests: `cd backend && pytest -q`. Eval: `python -m eval.make_eval --n 20` then `python -m eval.run_eval`.

## How each requirement is met

| Requirement | Where |
|---|---|
| 500 articles with title, URL, date, author, text | `app/scrape.py` -> `data/articles.jsonl` |
| Polite scraping | robots.txt fetched first and enforced (also `Crawl-delay`); global rate limit; identifying User-Agent with contact; 429/5xx backoff and `Retry-After`; URLs come from sitemaps and RSS, not blind crawling |
| Dedup, ads, boilerplate | trafilatura strips page chrome; line filter removes "Also read", app promos, disclaimers; dedup by URL, normalised title, full-text hash and opening-text hash; sponsored/video/live-blog URLs excluded; articles under 120 words dropped |
| Chunk, embed, store | `app/index.py`: 1000 char chunks, 150 overlap, `BAAI/bge-small-en-v1.5` (local), ChromaDB cosine. Idempotent upserts |
| Grounded answers | `app/rag.py`: only retrieved excerpts go to the model; prompt forbids outside knowledge; structured output `{answerable, answer, cited_sources}` |
| Citations | Excerpts are grouped per article and numbered. Citations the model invents are stripped, the rest renumbered 1..k. Each maps to title, URL, date, snippet. **An answer with no valid citation is converted to "I don't know"** |
| "I don't know" | Two gates: (1) best semantic similarity below `MIN_SIMILARITY` means the LLM is never called; (2) the model can set `answerable=false` |
| Chat UI | `frontend/`: suggestions, clickable citation chips, source cards, filters, error and empty states |
| Bonus: filters | Company (substring match) and date range, applied in both retrievers |
| Bonus: hybrid search | Chroma semantic + BM25, merged with reciprocal rank fusion |
| Bonus: memory | Client sends the last turns; a rewrite step turns follow-ups ("and last quarter?") into standalone queries |
| Bonus: eval | `eval/make_eval.py` writes questions from random articles plus out-of-scope ones; `eval/run_eval.py` reports retrieval hit, citation correctness, key-fact presence, correct refusals, false refusals |

## Tuning notes

* `MIN_SIMILARITY` (default 0.45) is the knob between hallucination and false refusals. After `run_eval`, it prints the best similarity of every out-of-scope question. Set the threshold just above the highest of those.
* "latest / last / recent" questions keep relevance-based selection, then show excerpts newest first with dates.
* If `app.scrape` finds fewer than 500 URLs, re-run later (new stories appear) or pass `--any-section`.
  `python -m app.scrape --site economictimes` exists as a template but is untested; ET blocks bots more aggressively.

## Known limits

* Company filter is a text match, not entity resolution ("Tata" also matches unrelated Tata companies).
* The scraper's Livemint feed and sitemap URLs could not be tested live where this was built (network blocked). Logic is tested against a mocked site; watch the first minute of `python -m app.scrape -v`.
