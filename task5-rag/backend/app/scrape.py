"""Polite news scraper for Indian financial news sites.

    python -m app.scrape --site livemint --target 500

Politeness:
  * identifies itself with a descriptive User-Agent plus a contact address
  * reads robots.txt first; never fetches a disallowed URL; honours Crawl-delay
  * global rate limit (default ~1 request / 0.6 s) shared by all workers
  * retries with backoff on 429/5xx and honours Retry-After
  * discovers URLs from sitemaps / RSS feeds (what sites publish for crawlers)
    rather than brute-force crawling

Quality:
  * trafilatura strips navigation, ads and comments; JSON-LD gives exact
    publish time and author
  * extra boilerplate-line filter, minimum length, dedup by URL, title,
    full-text hash and opening-text hash
  * output is append-only JSONL, so an interrupted run resumes where it stopped
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

import httpx
import trafilatura
from dateutil import parser as dateparser
from lxml import etree
from lxml import html as lxml_html

from .config import get_settings

log = logging.getLogger("scraper")
IST = ZoneInfo("Asia/Kolkata")


# --------------------------------------------------------------------------- sites


@dataclass(frozen=True)
class SiteConfig:
    name: str
    host: str
    robots_url: str
    article_re: re.Pattern  # canonical URL must match
    include_re: re.Pattern | None = None  # keep only finance-relevant sections
    exclude_re: re.Pattern = re.compile(
        r"/(videos?|photos?|web-stories|podcast|brand-post|partner-content|elections?/live|live-blog|astrology|horoscope)/",
        re.I,
    )
    feeds: tuple[str, ...] = ()
    sitemaps: tuple[str, ...] = ()
    section_pages: tuple[str, ...] = ()


SITES: dict[str, SiteConfig] = {
    "livemint": SiteConfig(
        name="livemint",
        host="www.livemint.com",
        robots_url="https://www.livemint.com/robots.txt",
        article_re=re.compile(r"^https://www\.livemint\.com/(?:[a-z0-9-]+/)+[a-z0-9-]+-\d{10,}\.html$"),
        include_re=re.compile(r"^https://www\.livemint\.com/(market|companies|economy|industry|money|banking)/"),
        feeds=tuple(
            f"https://www.livemint.com/rss/{s}"
            for s in ("markets", "companies", "economy", "industry", "money", "news")
        ),
        section_pages=(
            "https://www.livemint.com/market/stock-market-news",
            "https://www.livemint.com/companies",
            "https://www.livemint.com/economy",
        ),
    ),
    # Untested template: ET is stricter with bots, so expect more 403s. Livemint is the default.
    "economictimes": SiteConfig(
        name="economictimes",
        host="economictimes.indiatimes.com",
        robots_url="https://economictimes.indiatimes.com/robots.txt",
        article_re=re.compile(r"^https://economictimes\.indiatimes\.com/.+/articleshow/\d+\.cms$"),
        include_re=re.compile(r"^https://economictimes\.indiatimes\.com/(markets|news/economy|news/company|industry|wealth)/"),
        feeds=(
            "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
            "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms",
            "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms",
            "https://economictimes.indiatimes.com/rssfeedstopstories.cms",
        ),
    ),
}


# --------------------------------------------------------------------------- helpers


def canonicalize(url: str) -> str:
    p = urlsplit(url.strip())
    path = re.sub(r"/+$", "", p.path) or "/"
    return urlunsplit(("https", p.netloc.lower(), path, "", ""))


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def to_utc_iso(value: str | None) -> str | None:
    """Parse almost any date string. Naive timestamps are assumed to be IST."""
    if not value:
        return None
    try:
        dt = dateparser.parse(value.strip())
    except (ValueError, OverflowError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- extraction

BOILERPLATE_LINE = re.compile(
    "|".join(
        [
            r"^(also read|read more|read also|related|catch all the|download the mint|download mint)\b",
            r"^(subscribe|sign up|sign in|log in|follow us|follow (mint|livemint)|join (our|us)|get (all|the latest)|stay updated)\b",
            r"^(advertisement|sponsored|promoted|disclaimer|topics?|tags?|share|comments?)\b",
            r"^(first|last)? ?(published|updated):?\s",
            r"^(click here|view full|for more)\b",
            r"\b(download|get) the (mint|livemint|economic times) (news )?app\b",
            r"this story has been published from a wire agency feed",
            r"^(copyright|©|all rights reserved)",
            r"^(\w+ )?(newsletter|whatsapp channel|telegram channel)\b",
            r"^(unlock|get) (exclusive|premium)\b",
        ]
    ),
    re.I,
)


def clean_text(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line.split()) < 3:  # "Advertisement", bylines, stray buttons
            continue
        if BOILERPLATE_LINE.search(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def _iter_jsonld(html: str):
    pattern = r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>'
    for m in re.finditer(pattern, html, re.S | re.I):
        try:
            data = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            continue
        stack = [data]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, dict):
                yield node
                if "@graph" in node:
                    stack.append(node["@graph"])


def _jsonld_article(html: str) -> dict:
    for node in _iter_jsonld(html):
        types = node.get("@type")
        types = [types] if isinstance(types, str) else (types or [])
        if any(t.endswith("Article") for t in types):
            authors = node.get("author") or []
            authors = [authors] if isinstance(authors, (dict, str)) else authors
            names = [a.get("name") if isinstance(a, dict) else str(a) for a in authors]
            names = [n.strip() for n in names if n and n.strip()]
            return {
                "headline": node.get("headline"),
                "published": node.get("datePublished"),
                "author": ", ".join(dict.fromkeys(names)) or None,
            }
    return {}


def _meta_content(html: str, prop: str) -> str | None:
    m = re.search(
        rf'<meta[^>]+(?:property|name)=["\']{re.escape(prop)}["\'][^>]+content=["\']([^"\']*)["\']', html, re.I
    )
    return m.group(1).strip() if m else None


TITLE_SUFFIX = re.compile(r"\s*[|\-–—]\s*(Mint|Livemint|Live Mint|The Economic Times|Economic Times|ET Markets).*$", re.I)


@dataclass
class Article:
    id: str
    title: str
    url: str
    source: str
    published: str | None
    author: str | None
    text: str
    word_count: int
    scraped_at: str
    content_hash: str = field(default="")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def extract_article(html: str, url: str, source: str, min_words: int = 120) -> Article | None:
    """Turn raw HTML into a clean Article, or None if it is not a usable news story."""
    raw = trafilatura.extract(
        html,
        url=url,
        output_format="json",
        with_metadata=True,
        include_comments=False,
        include_tables=False,
        include_images=False,
        favor_precision=True,
        deduplicate=True,
    )
    if not raw:
        return None
    data = json.loads(raw)
    ld = _jsonld_article(html)

    text = clean_text(data.get("text") or data.get("raw_text") or "")
    words = len(text.split())
    if words < min_words:
        return None

    title = (data.get("title") or ld.get("headline") or _meta_content(html, "og:title") or "").strip()
    title = TITLE_SUFFIX.sub("", title).strip()
    if not title:
        return None

    published = (
        to_utc_iso(ld.get("published"))
        or to_utc_iso(_meta_content(html, "article:published_time"))
        or to_utc_iso(data.get("date"))
    )
    author = ld.get("author") or (data.get("author") or "").strip() or None
    canon = canonicalize(url)
    return Article(
        id=_sha(canon)[:16],
        title=title,
        url=canon,
        source=source,
        published=published,
        author=author,
        text=text,
        word_count=words,
        scraped_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        content_hash=_sha(_norm(text)),
    )


# --------------------------------------------------------------------------- HTTP layer


class Robots:
    def __init__(self, parser: RobotFileParser, ua: str):
        self._rp, self._ua = parser, ua

    @classmethod
    async def load(cls, client: httpx.AsyncClient, url: str, ua: str) -> "Robots":
        rp = RobotFileParser()
        resp = await client.get(url)  # network errors propagate: do not crawl blind
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
        elif resp.status_code in (401, 403):
            rp.disallow_all = True
        elif 400 <= resp.status_code < 500:
            rp.allow_all = True
        else:
            raise RuntimeError(f"robots.txt returned {resp.status_code}; refusing to crawl")
        return cls(rp, ua)

    def allowed(self, url: str) -> bool:
        return self._rp.can_fetch(self._ua, url)

    @property
    def crawl_delay(self) -> float | None:
        d = self._rp.crawl_delay(self._ua)
        return float(d) if d else None

    @property
    def sitemaps(self) -> list[str]:
        return list(self._rp.site_maps() or [])


class RateLimiter:
    """Global limiter: at most one request start every `interval` seconds, across all workers."""

    def __init__(self, interval: float):
        self.interval = interval
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval * random.uniform(1.0, 1.25)
        if delay:
            await asyncio.sleep(delay)


class Fetcher:
    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, client: httpx.AsyncClient, robots: Robots, limiter: RateLimiter, retries: int = 3):
        self.client, self.robots, self.limiter, self.retries = client, robots, limiter, retries
        self.stats = {"requests": 0, "blocked_by_robots": 0, "failed": 0}

    async def get(self, url: str) -> httpx.Response | None:
        if not self.robots.allowed(url):
            self.stats["blocked_by_robots"] += 1
            log.debug("robots.txt disallows %s", url)
            return None
        for attempt in range(self.retries + 1):
            await self.limiter.wait()
            self.stats["requests"] += 1
            try:
                resp = await self.client.get(url)
            except httpx.HTTPError as exc:
                log.debug("network error on %s: %s", url, exc)
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code == 200:
                return resp
            if resp.status_code in self.RETRY_STATUS and attempt < self.retries:
                retry_after = resp.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                await asyncio.sleep(min(wait, 60))
                continue
            break
        self.stats["failed"] += 1
        return None


# --------------------------------------------------------------------------- discovery


def _local(el) -> str:
    return etree.QName(el).localname


def _xml_root(content: bytes):
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=False)
    return etree.fromstring(content, parser=parser)


def parse_sitemap(content: bytes) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Returns (child_sitemaps, page_urls) as lists of (url, lastmod-or-empty)."""
    root = _xml_root(content)
    children, pages = [], []
    if root is None:
        return children, pages
    for el in root:
        if not isinstance(el.tag, str):
            continue
        loc = (el.xpath("string(*[local-name()='loc'])") or "").strip()
        mod = (
            el.xpath("string(*[local-name()='lastmod'])")
            or el.xpath("string(.//*[local-name()='publication_date'])")
            or ""
        ).strip()
        if not loc:
            continue
        (children if _local(el) == "sitemap" else pages).append((loc, mod))
    return children, pages


def parse_feed(content: bytes) -> list[tuple[str, str]]:
    root = _xml_root(content)
    if root is None:
        return []
    out = []
    for item in root.xpath("//*[local-name()='item' or local-name()='entry']"):
        link = item.xpath("string(*[local-name()='link']/@href)") or item.xpath("string(*[local-name()='link'])")
        date = item.xpath("string(*[local-name()='pubDate' or local-name()='published' or local-name()='updated'])")
        if link.strip():
            out.append((link.strip(), date.strip()))
    return out


def parse_links(html: str, base: str) -> list[str]:
    try:
        tree = lxml_html.fromstring(html)
    except (etree.ParserError, ValueError):
        return []
    return [urljoin(base, href) for href in tree.xpath("//a/@href")]


class Discovery:
    def __init__(self, fetcher: Fetcher, site: SiteConfig, restrict_sections: bool = True):
        self.f, self.site, self.restrict = fetcher, site, restrict_sections
        self.found: dict[str, float] = {}  # canonical url -> sort key (epoch, 0 if unknown)

    def _accept(self, url: str, stamp: str = "") -> None:
        url = canonicalize(urljoin(f"https://{self.site.host}", url))
        s = self.site
        if urlsplit(url).netloc != s.host or not s.article_re.match(url) or s.exclude_re.search(url):
            return
        if self.restrict and s.include_re and not s.include_re.match(url):
            return
        iso = to_utc_iso(stamp)
        key = datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() if iso else 0.0
        self.found[url] = max(key, self.found.get(url, 0.0))

    async def run(self, want: int, max_sitemaps: int = 12) -> list[str]:
        await self._feeds()
        if len(self.found) < want:
            await self._sitemaps(want, max_sitemaps)
        if len(self.found) < want:
            await self._section_pages()
        urls = sorted(self.found, key=lambda u: self.found[u], reverse=True)  # newest first
        log.info("discovered %d candidate article URLs", len(urls))
        return urls

    async def _feeds(self) -> None:
        for feed in self.site.feeds:
            resp = await self.f.get(feed)
            if resp:
                for url, date in parse_feed(resp.content):
                    self._accept(url, date)
        log.info("after RSS feeds: %d URLs", len(self.found))

    async def _sitemaps(self, want: int, max_sitemaps: int) -> None:
        queue = list(dict.fromkeys([*self.f.robots.sitemaps, *self.site.sitemaps]))
        fetched = 0
        while queue and fetched < max_sitemaps and len(self.found) < want * 2:
            url = queue.pop(0)
            resp = await self.f.get(url)
            fetched += 1
            if not resp:
                continue
            children, pages = parse_sitemap(resp.content)
            for loc, mod in pages:
                self._accept(loc, mod)
            # newest child sitemaps first; unknown order falls back to reversed (archives list oldest first)
            children.sort(key=lambda c: c[1], reverse=True)
            if not any(m for _, m in children):
                children.reverse()
            queue = [c for c, _ in children] + queue
        log.info("after sitemaps (%d fetched): %d URLs", fetched, len(self.found))

    async def _section_pages(self) -> None:
        for page in self.site.section_pages:
            resp = await self.f.get(page)
            if resp:
                for link in parse_links(resp.text, page):
                    self._accept(link)
        log.info("after section pages: %d URLs", len(self.found))


# --------------------------------------------------------------------------- storage + dedup


class ArticleStore:
    """Append-only JSONL with four dedup layers. Safe to resume."""

    def __init__(self, path: Path, target: int):
        self.path, self.target = path, target
        self.urls: set[str] = set()
        self.titles: set[str] = set()
        self.hashes: set[str] = set()
        self.heads: set[str] = set()
        self.count = 0
        self._lock = asyncio.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        self._remember(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def _remember(self, a: dict) -> None:
        self.urls.add(a["url"])
        self.titles.add(_norm(a["title"]))
        self.hashes.add(a.get("content_hash") or _sha(_norm(a["text"])))
        self.heads.add(_sha(_norm(a["text"])[:400]))
        self.count += 1

    def seen_url(self, url: str) -> bool:
        return url in self.urls

    async def add(self, art: Article) -> str:
        """Returns 'added' or the reason it was rejected."""
        head = _sha(_norm(art.text)[:400])
        async with self._lock:
            if self.count >= self.target:
                return "target-reached"
            if art.url in self.urls:
                return "duplicate-url"
            if _norm(art.title) in self.titles:
                return "duplicate-title"
            if art.content_hash in self.hashes or head in self.heads:
                return "duplicate-content"
            self._remember(asdict(art))
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(art.to_json() + "\n")
            return "added"


# --------------------------------------------------------------------------- orchestration


async def scrape(
    site: SiteConfig,
    target: int,
    out: Path,
    contact: str,
    concurrency: int = 4,
    delay: float = 0.6,
    restrict_sections: bool = True,
    min_words: int = 120,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    ua = f"FinNewsRAGBot/1.0 (research prototype; contact: {contact})"
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.5",
        "Accept-Language": "en-IN,en;q=0.9",
    }
    store = ArticleStore(out, target)
    if store.count >= target:
        log.info("already have %d articles, nothing to do", store.count)
        return {"added": 0, "total": store.count}

    async with httpx.AsyncClient(headers=headers, timeout=20.0, follow_redirects=True, transport=transport) as client:
        robots = await Robots.load(client, site.robots_url, ua)
        interval = max(delay, robots.crawl_delay or 0.0)
        fetcher = Fetcher(client, robots, RateLimiter(interval))
        log.info("robots.txt loaded; request interval %.2fs; %d sitemaps declared", interval, len(robots.sitemaps))

        need = target - store.count
        candidates = await Discovery(fetcher, site, restrict_sections).run(want=need * 2)
        queue: asyncio.Queue[str] = asyncio.Queue()
        for url in candidates:
            if not store.seen_url(url) and robots.allowed(url):  # never even queue a disallowed URL
                queue.put_nowait(url)
        if queue.empty():
            raise RuntimeError("No article URLs discovered. Check network access / site config.")

        reasons: dict[str, int] = {}

        def tally(reason: str) -> None:
            reasons[reason] = reasons.get(reason, 0) + 1

        async def worker() -> None:
            while store.count < target:
                try:
                    url = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                resp = await fetcher.get(url)
                if resp is None:
                    tally("fetch-failed")
                    continue
                try:
                    art = await asyncio.to_thread(extract_article, resp.text, url, site.name, min_words)
                except Exception:  # one bad page must never kill the run
                    log.exception("extract failed for %s", url)
                    tally("extract-error")
                    continue
                if art is None:
                    tally("not-an-article-or-too-short")
                    continue
                result = await store.add(art)
                tally(result)
                if result == "added" and store.count % 25 == 0:
                    log.info("progress: %d / %d articles", store.count, target)

        await asyncio.gather(*(worker() for _ in range(concurrency)))

    summary = {"total": store.count, "target": target, "outcomes": reasons, "http": fetcher.stats}
    log.info("done: %s", json.dumps(summary))
    if store.count < target:
        log.warning("only %d/%d articles. Re-run later (new stories appear) or try --any-section.", store.count, target)
    return summary


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description="Polite financial news scraper")
    ap.add_argument("--site", choices=sorted(SITES), default="livemint")
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--out", type=Path, default=s.articles_path)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--delay", type=float, default=0.6, help="min seconds between requests (global)")
    ap.add_argument("--min-words", type=int, default=120)
    ap.add_argument("--any-section", action="store_true", help="do not restrict to finance sections")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    asyncio.run(
        scrape(
            SITES[args.site],
            args.target,
            args.out,
            s.scraper_contact,
            args.concurrency,
            args.delay,
            restrict_sections=not args.any_section,
            min_words=args.min_words,
        )
    )


if __name__ == "__main__":
    main()
