import asyncio
import json
import re

import httpx

from app.scrape import (
    Article,
    ArticleStore,
    SiteConfig,
    canonicalize,
    clean_text,
    extract_article,
    parse_feed,
    parse_sitemap,
    scrape,
    to_utc_iso,
)

BODY = " ".join(
    f"Sentence {i} explains how the Reserve Bank of India kept the repo rate unchanged at 5.5 percent "
    f"while analysts expected inflation near {i % 5 + 2} percent in the coming quarter."
    for i in range(1, 9)
)


def make_html(title="RBI keeps repo rate unchanged", body=BODY, published="2026-12-05T10:30:00+05:30", author="Asha Rao"):
    return f"""<!doctype html><html><head><title>{title} | Mint</title>
    <script type="application/ld+json">{json.dumps({
        "@context": "https://schema.org", "@type": "NewsArticle", "headline": title,
        "datePublished": published, "author": [{"@type": "Person", "name": author}]})}</script>
    </head><body>
    <nav><a href="/">Home</a><a href="/market">Market</a></nav>
    <article><h1>{title}</h1>
      <p>{body[: len(body) // 2]}</p>
      <p>Also read: Five stocks to watch this week</p>
      <p>{body[len(body) // 2 :]}</p>
      <p>Download the Mint app and read premium stories</p>
      <p>Catch all the Business News, Market News, Breaking News Events and Latest News Updates on Live Mint.</p>
    </article>
    <footer>Copyright 2026 Mint. All rights reserved.</footer></body></html>"""


def test_extract_article_fields_and_boilerplate():
    art = extract_article(make_html(), "https://www.livemint.com/market/rbi-keeps-repo-11765000000001.html?utm=x", "livemint")
    assert art is not None
    assert art.title == "RBI keeps repo rate unchanged"  # site suffix removed
    assert art.author == "Asha Rao"
    assert art.published == "2026-12-05T05:00:00Z"  # 10:30 IST -> UTC
    assert art.url == "https://www.livemint.com/market/rbi-keeps-repo-11765000000001.html"  # query stripped
    low = art.text.lower()
    for junk in ("download the mint app", "catch all the", "also read", "copyright"):
        assert junk not in low
    assert "repo rate" in low and art.word_count > 120


def test_short_page_is_rejected():
    assert extract_article(make_html(body="Too short to be a story."), "https://x.test/a-1234567890.html", "x") is None


def test_clean_text_and_dates_and_canonical():
    assert clean_text("Advertisement\nSubscribe to Mint now for more\nReal sentence with enough words here.") == (
        "Real sentence with enough words here."
    )
    assert to_utc_iso("2026-12-05 08:00:00") == "2026-12-05T02:30:00Z"  # naive means IST
    assert to_utc_iso("garbage") is None
    assert canonicalize("http://WWW.Mint.com/a/b/?q=1#x") == "https://www.mint.com/a/b"


def test_parse_sitemap_index_urlset_and_feed():
    index = b"""<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://s.test/s1.xml</loc><lastmod>2026-12-01</lastmod></sitemap></sitemapindex>"""
    children, pages = parse_sitemap(index)
    assert children == [("https://s.test/s1.xml", "2026-12-01")] and pages == []

    urlset = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:news="http://www.google.com/schemas/sitemap-news/0.9">
      <url><loc>https://s.test/a</loc><news:news><news:publication_date>2026-12-02T09:00:00+05:30</news:publication_date></news:news></url>
      <url><loc>https://s.test/b</loc><lastmod>2026-12-03</lastmod></url></urlset>"""
    children, pages = parse_sitemap(urlset)
    assert [p[0] for p in pages] == ["https://s.test/a", "https://s.test/b"]
    assert pages[0][1].startswith("2026-12-02")

    rss = b"""<rss><channel><item><link>https://s.test/x</link><pubDate>Mon, 21 Dec 2026 10:00:00 +0530</pubDate></item></channel></rss>"""
    assert parse_feed(rss) == [("https://s.test/x", "Mon, 21 Dec 2026 10:00:00 +0530")]


def _article(url, title, text):
    from app.scrape import _norm, _sha

    return Article(id=_sha(url)[:8], title=title, url=url, source="t", published=None, author=None,
                   text=text, word_count=len(text.split()), scraped_at="x", content_hash=_sha(_norm(text)))


def test_store_dedup_and_resume(tmp_path):
    path = tmp_path / "a.jsonl"
    text = "alpha beta gamma delta " * 40

    async def go():
        st = ArticleStore(path, target=10)
        assert await st.add(_article("https://x/1", "Title One", text)) == "added"
        assert await st.add(_article("https://x/1", "Other", text + "z")) == "duplicate-url"
        assert await st.add(_article("https://x/2", "Title  One!", "different " * 90)) == "duplicate-title"
        assert await st.add(_article("https://x/3", "Syndicated copy", text)) == "duplicate-content"
        assert await st.add(_article("https://x/4", "Fresh", "unique words here " * 50)) == "added"

    asyncio.run(go())
    resumed = ArticleStore(path, target=2)
    assert resumed.count == 2 and resumed.seen_url("https://x/4")
    assert asyncio.run(resumed.add(_article("https://x/5", "More", "yet another " * 60))) == "target-reached"


def test_end_to_end_scrape_respects_robots_and_dedups(tmp_path):
    host = "news.test"
    pages = {
        f"/markets/story-{i}-{1000000000 + i}.html": make_html(
            title=f"Story number {i} about company {i}",
            body=BODY.replace("Sentence", f"Unique{i} Sentence"),
        )
        for i in range(1, 5)
    }
    pages["/markets/story-5-1000000005.html"] = pages["/markets/story-1-1000000001.html"]  # syndicated duplicate
    private = "/markets/secret-1000000099.html"
    pages[private] = make_html(title="Secret", body=BODY.replace("Sentence", "Hidden"))
    urlset = "".join(f"<url><loc>https://{host}{p}</loc><lastmod>2026-12-0{i % 9 + 1}</lastmod></url>" for i, p in enumerate(pages))
    hits: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hits.append(req.url.path)
        assert "contact:" in req.headers["user-agent"]
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text=f"User-agent: *\nDisallow: /markets/secret\nSitemap: https://{host}/sitemap.xml\n")
        if req.url.path == "/sitemap.xml":
            return httpx.Response(200, content=f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urlset}</urlset>'.encode())
        if req.url.path in pages:
            return httpx.Response(200, text=pages[req.url.path])
        return httpx.Response(404)

    site = SiteConfig(
        name="test", host=host, robots_url=f"https://{host}/robots.txt",
        article_re=re.compile(rf"^https://{re.escape(host)}/markets/[a-z0-9-]+-\d{{10}}\.html$"),
    )
    out = tmp_path / "out.jsonl"
    summary = asyncio.run(scrape(site, target=10, out=out, contact="me@x.com", concurrency=2, delay=0.0,
                                 transport=httpx.MockTransport(handler)))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4  # 5 candidates after robots filter minus 1 syndicated duplicate
    assert private not in hits  # robots.txt respected: never even requested
    assert all(r["author"] == "Asha Rao" and r["published"] for r in rows)
    assert sum(v for k, v in summary["outcomes"].items() if k.startswith("duplicate")) == 1
