"""Stock news lookup. Run: uvicorn main:app --port 8002"""
import os, re, time
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()
http = httpx.Client(timeout=8, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
CACHE: dict[str, tuple[float, dict]] = {}  # symbol -> (time, response)

def fetch(url: str, params: dict) -> httpx.Response:
    try:
        r = http.get(url, params=params)
        r.raise_for_status()
        return r
    except httpx.HTTPError as e:
        raise HTTPException(502, f"News or ticker service unavailable: {type(e).__name__}")

def resolve(query: str) -> tuple[str, str]:
    """'TCS', 'TCS.NS' or 'Tata Consultancy' -> ('TCS.NS', company name)."""
    q = re.sub(r"\.(NS|BO)$", "", query.strip(), flags=re.I)
    data = fetch("https://query1.finance.yahoo.com/v1/finance/search",
                 {"q": q, "quotesCount": 20, "newsCount": 0}).json()
    found = [x for x in data.get("quotes", [])
             if x.get("symbol", "").endswith((".NS", ".BO")) and x.get("quoteType") == "EQUITY"]
    if not found:
        raise HTTPException(404, f"Ticker not found on NSE/BSE: '{query}'")
    # exact symbol first, then NSE before BSE, else Yahoo's ranking
    best = min(found, key=lambda x: (x["symbol"].split(".")[0] != q.upper(),
                                     not x["symbol"].endswith(".NS")))
    return best["symbol"], best.get("longname") or best.get("shortname") or q

def google_news(company: str) -> list[dict]:
    name = re.sub(r"\s+(limited|ltd\.?)$", "", company, flags=re.I)
    xml = fetch("https://news.google.com/rss/search",
                {"q": f'"{name}" when:7d', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}).content
    items = []
    for i in ET.fromstring(xml).iter("item"):
        source = i.findtext("source", "Unknown")
        items.append({
            "headline": i.findtext("title", "").removesuffix(f" - {source}"),
            "source": source,
            "link": i.findtext("link", ""),
            "published": parsedate_to_datetime(i.findtext("pubDate")),
        })
    items.sort(key=lambda a: a["published"], reverse=True)

    unique, seen = [], []
    for a in items:
        key = re.sub(r"[^a-z0-9 ]", "", a["headline"].lower())
        if all(SequenceMatcher(None, key, s).ratio() < 0.65 for s in seen):
            seen.append(key)
            unique.append(a)
        if len(unique) == 5:
            break
    return unique

class Summaries(BaseModel):
    lines: list[str]

def add_summaries(articles: list[dict]):
    """One batched LLM call. Without a key or on failure, the headline is used."""
    for a in articles:
        a["summary"] = a["headline"]
    if not os.getenv("GROQ_API_KEY"):
        return
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                       temperature=0, timeout=10, max_retries=1)
        prompt = ("Explain each headline in one plain sentence, in order. "
                  "Use only what the headline says; add no facts.\n"
                  + "\n".join(f"{n}. {a['headline']}" for n, a in enumerate(articles, 1)))
        lines = llm.with_structured_output(Summaries).invoke(prompt).lines
        if len(lines) == len(articles):
            for a, line in zip(articles, lines):
                a["summary"] = line
    except Exception as e:
        print("summary failed:", e)

@app.get("/stock-news")
def stock_news(ticker: str = Query(min_length=1, max_length=60)):
    symbol, company = resolve(ticker)
    hit = CACHE.get(symbol)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    articles = google_news(company)
    if articles:
        add_summaries(articles)
    result = {"symbol": symbol, "company": company, "articles": articles,
              "message": None if articles else "No news in the last 7 days."}
    CACHE[symbol] = (time.time(), result)
    return result

@app.get("/", response_class=HTMLResponse)
def home():
    return """<!doctype html><meta charset="utf-8"><title>Stock news</title>
<body style="font:15px system-ui;max-width:700px;margin:auto;padding:16px">
<form id="f"><input id="q" placeholder="TCS" required> <button>Get news</button></form>
<div id="out"></div>
<script>
const out=document.getElementById('out');
function add(tag,text){const e=document.createElement(tag);e.textContent=text;out.append(e);return e}
document.getElementById('f').onsubmit=async ev=>{
  ev.preventDefault(); out.textContent='Loading...';
  try{
    const r=await fetch('/stock-news?ticker='+encodeURIComponent(document.getElementById('q').value));
    const d=await r.json(); out.textContent='';
    if(!r.ok)return add('p',typeof d.detail==='string'?d.detail:'Invalid input');
    add('h3',d.company+' ('+d.symbol+')'); if(d.message)add('p',d.message);
    for(const a of d.articles){
      const l=add('a',a.headline); l.href=a.link; l.target='_blank';
      add('p',a.source+' | '+new Date(a.published).toLocaleString()+' | '+a.summary);
    }
  }catch(e){out.textContent='Could not load news.'}
};
</script>"""
