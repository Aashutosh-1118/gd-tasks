# GD Tasks

Submission for three of the five task briefs: **Tasks 1, 2 and 5**.

| Task | Project | Folder |
|---|---|---|
| 1 | Customer support agent with ticketing | [`support-agent`](support-agent) |
| 2 | Stock news lookup | [`stock-news- task2`](stock-news-%20task2) |
| 5 | Grounded chatbot on Indian financial news | [`task5-rag`](task5-rag) |

## Requirements

- Python 3
- A [Groq API key](https://console.groq.com/keys)

Set the key in each new PowerShell window:

```powershell
$env:GROQ_API_KEY="your-key"
```

Run each block below from the repository root.

---

## Task 1: Customer support agent

A chat agent for a sample online store, ShopKart, that creates and maintains tickets and hands over to a human.

**Features**
- Asks follow-up questions, then opens a ticket with title, description, category, priority and status
- Looks up and updates a returning customer's tickets
- Escalates angry customers or requests for a person, with a 3-bullet summary
- Tool schemas defined with Pydantic
- Streamed replies, browser voice input and a ticket dashboard

**Stack:** FastAPI, LangChain Groq (`openai/gpt-oss-20b`), Pydantic, VADER

```powershell
cd support-agent
pip install -r requirements.txt
uvicorn server:app --port 8001
```

Open http://localhost:8001. The sample order is `A100` for `demo@example.com`.

**Limitations:** local demo only, the customer email is not verified, order data is a sample, and self-improvement is not implemented.

---

## Task 2: Stock news lookup

Enter a company name or NSE/BSE ticker (`TCS`, `Tata Consultancy`, `TCS.NS`) and get recent news.

**Features**
- Ticker resolution through Yahoo Finance search
- Up to 5 stories from the last 7 days, via Google News
- Near-duplicate headlines removed, newest first
- Headline, source, publish time, link and a one-line summary
- Clear messages for unknown tickers or no news
- 5-minute cache

**Stack:** FastAPI, httpx, LangChain Groq

```powershell
cd "stock-news- task2"
pip install -r requirements.txt
uvicorn main:app --port 8002
```

Open http://localhost:8002, or call `GET /stock-news?ticker=TCS`.

**Limitations:** Google News is the only news feed (it carries several publishers), summaries are written from headlines only, and sentiment tags and scheduled digests are not implemented.

---

## Task 5: Financial news chatbot (RAG)

Answers questions from a scraped archive of Indian financial news, with links to the source articles.

**How it works**
1. `app.scrape` collects articles from RSS feeds, sitemaps and section pages, following `robots.txt` with a delay between requests
2. `app.index` splits them into chunks and embeds them with `BAAI/bge-small-en-v1.5`
3. `app.main` retrieves relevant chunks and answers with a Groq model

**Run**

```powershell
cd task5-rag/backend
pip install -r requirements.txt
python -m app.scrape
python -m app.index
uvicorn app.main:app --port 8000
```

Open http://localhost:8000.

**Current status:** the last scrape collected 236 articles (1,347 chunks), short of the 500 target. Re-running the scraper later can pick up newer stories.