import { useEffect, useRef, useState } from "react";
import { getHealth, sendChat } from "./api.js";

const SUGGESTIONS = [
  "What did RBI announce in its last policy?",
  "What's the latest on Adani Group?",
  "Which stocks were in the news for earnings this week?",
  "What is happening with crude oil prices?",
];

const fmtDate = (iso) =>
  iso ? new Date(iso).toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" }) : "";

/** Turn "text [1][2]" into text plus clickable citation chips; "- item" lines become a list. */
function AnswerText({ text, msgId }) {
  const inline = (line, key) =>
    line.split(/(\[\d+\])/g).map((part, i) => {
      const m = part.match(/^\[(\d+)\]$/);
      if (!m) return part;
      return (
        <a key={`${key}-${i}`} className="cite" href={`#src-${msgId}-${m[1]}`} title={`Source ${m[1]}`}>
          {m[1]}
        </a>
      );
    });

  const blocks = [];
  let list = [];
  const flush = () => {
    if (list.length) blocks.push(<ul key={`ul-${blocks.length}`}>{list}</ul>);
    list = [];
  };
  text.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return flush();
    const item = line.match(/^[-*•]\s+(.*)/);
    if (item) list.push(<li key={i}>{inline(item[1], i)}</li>);
    else {
      flush();
      blocks.push(<p key={i}>{inline(line, i)}</p>);
    }
  });
  flush();
  return <>{blocks}</>;
}

function Sources({ sources, msgId }) {
  if (!sources?.length) return null;
  return (
    <div className="sources">
      <div className="sources-title">Sources</div>
      {sources.map((s) => (
        <a key={s.id} id={`src-${msgId}-${s.id}`} className="source" href={s.url} target="_blank" rel="noopener noreferrer">
          <span className="source-num">{s.id}</span>
          <span className="source-body">
            <span className="source-title">{s.title}</span>
            <span className="source-meta">
              {[s.source, fmtDate(s.published), s.author].filter(Boolean).join(" · ")}
            </span>
            <span className="source-snippet">{s.snippet}…</span>
          </span>
        </a>
      ))}
    </div>
  );
}

function Message({ m }) {
  if (m.role === "user") return <div className="msg user">{m.content}</div>;
  return (
    <div className={`msg bot ${m.error ? "error" : ""} ${m.grounded === false ? "idk" : ""}`}>
      {m.error ? <p>{m.content}</p> : <AnswerText text={m.content} msgId={m.id} />}
      {m.grounded === false && !m.error && <span className="badge">Not in the archive</span>}
      <Sources sources={m.sources} msgId={m.id} />
      {m.latency_ms != null && <div className="meta">{(m.latency_ms / 1000).toFixed(1)}s</div>}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const [showFilters, setShowFilters] = useState(false);
  const [filters, setFilters] = useState({ company: "", dateFrom: "", dateTo: "" });
  const endRef = useRef(null);
  const nextId = useRef(1);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: "down" }));
  }, []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  const filterCount = [filters.company.trim(), filters.dateFrom, filters.dateTo].filter(Boolean).length;
  const badRange = filters.dateFrom && filters.dateTo && filters.dateFrom > filters.dateTo;

  async function ask(text) {
    const message = text.trim();
    if (!message || loading || badRange) return;
    const history = messages
      .filter((m) => !m.error)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [...prev, { id: nextId.current++, role: "user", content: message }]);
    setInput("");
    setLoading(true);
    try {
      const res = await sendChat({ message, history, filters });
      setMessages((prev) => [
        ...prev,
        { id: nextId.current++, role: "assistant", content: res.answer, grounded: res.grounded, sources: res.sources, latency_ms: res.latency_ms },
      ]);
    } catch (err) {
      setMessages((prev) => [...prev, { id: nextId.current++, role: "assistant", content: err.message, error: true }]);
    } finally {
      setLoading(false);
    }
  }

  const empty = messages.length === 0;
  return (
    <div className="app">
      <header>
        <div>
          <h1>Financial News Assistant</h1>
          <p className="sub">
            Answers come only from scraped Indian financial news, with links to the source articles.
          </p>
        </div>
        <div className="header-right">
          {health?.status === "down" && <span className="pill bad">Backend offline</span>}
          {health?.status === "empty" && <span className="pill bad">Archive empty</span>}
          {health?.status === "ok" && (
            <span className="pill">
              {health.articles} articles · {fmtDate(health.from)} to {fmtDate(health.to)}
            </span>
          )}
          {!empty && (
            <button className="ghost" onClick={() => setMessages([])}>
              New chat
            </button>
          )}
        </div>
      </header>

      <main>
        {empty && (
          <div className="welcome">
            <h2>Ask about Indian markets, companies and the economy</h2>
            <div className="chips">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="chip" onClick={() => ask(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m) => (
          <Message key={m.id} m={m} />
        ))}
        {loading && (
          <div className="msg bot typing" aria-live="polite">
            <span /> <span /> <span />
          </div>
        )}
        <div ref={endRef} />
      </main>

      <footer>
        <button className={`ghost ${filterCount ? "active" : ""}`} onClick={() => setShowFilters((v) => !v)} aria-expanded={showFilters}>
          Filters{filterCount ? ` (${filterCount})` : ""}
        </button>
        {showFilters && (
          <div className="filters">
            <label>
              Company
              <input placeholder="e.g. Adani, HDFC Bank" value={filters.company} onChange={(e) => setFilters({ ...filters, company: e.target.value })} />
            </label>
            <label>
              From
              <input type="date" value={filters.dateFrom} onChange={(e) => setFilters({ ...filters, dateFrom: e.target.value })} />
            </label>
            <label>
              To
              <input type="date" value={filters.dateTo} onChange={(e) => setFilters({ ...filters, dateTo: e.target.value })} />
            </label>
            {filterCount > 0 && (
              <button className="ghost" onClick={() => setFilters({ company: "", dateFrom: "", dateTo: "" })}>
                Clear
              </button>
            )}
            {badRange && <span className="field-error">"From" must be before "To".</span>}
          </div>
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a question about the news…"
            maxLength={1000}
            aria-label="Your question"
            autoFocus
          />
          <button type="submit" disabled={loading || !input.trim() || badRange}>
            {loading ? "Thinking…" : "Ask"}
          </button>
        </form>
      </footer>
    </div>
  );
}
