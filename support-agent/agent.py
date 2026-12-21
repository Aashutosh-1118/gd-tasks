"""ShopKart support agent: tickets, Pydantic tools, anger escalation."""
import json, os, re, threading, time
from pathlib import Path
from typing import Literal, Optional

import groq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Llama on Groq is Enterprise-only since Aug 2026. If you have it, set GROQ_MODEL.
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
llm = ChatGroq(model=MODEL, temperature=0.2, max_tokens=1024, timeout=20, max_retries=1,
               **({"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}))
vader = SentimentIntensityAnalyzer()
DB = Path("tickets.json")
LOCK = threading.RLock()
SESSIONS: dict[str, list] = {}
ORDERS = {"A100": {"email": "demo@example.com", "status": "Shipped", "eta": "Dec 23"}}

SYSTEM = """You are the support rep for ShopKart, an online store. Be warm and brief (1-3 sentences).
Ask one follow-up question at a time until the issue is clear, then create a ticket.
Check get_ticket before creating one, so you don't duplicate. Add new facts with update_ticket.
Policies (never invent others): returns within 7 days of delivery; refunds are approved only by
humans; password reset is the 'Forgot password' link on the login page.
Never promise refunds, dates or actions your tools can't do. Decline off-topic requests.
Call escalate_to_human if the customer asks for a person, is frustrated (any language),
or needs something you can't do."""

# ---------- tool schemas ----------
class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")

Priority = Literal["low", "medium", "high", "urgent"]

class CreateTicket(Args):
    """Open a ticket for a clearly understood issue."""
    title: str = Field(max_length=80)
    description: str
    category: Literal["order", "refund", "account", "technical", "other"]
    priority: Priority

class GetTicket(Args):
    """Look up this customer's tickets. Omit ticket_id to list all."""
    ticket_id: Optional[str] = None

class UpdateTicket(Args):
    """Add a note, or change priority or status."""
    ticket_id: str
    note: str
    priority: Optional[Priority] = None
    status: Optional[Literal["open", "waiting_on_customer", "resolved"]] = None

class GetOrder(Args):
    """Check the status of this customer's order."""
    order_id: str

class Escalate(Args):
    """Hand the chat to a human."""
    reason: str
    summary: list[str] = Field(min_length=3, max_length=3,
        description="Exactly 3 bullets: the issue, what was done, what the human should do next")

MODELS = {"create_ticket": CreateTicket, "get_ticket": GetTicket,
          "update_ticket": UpdateTicket, "get_order": GetOrder,
          "escalate_to_human": Escalate}
TOOLS = [{"type": "function", "function": {"name": n, "description": m.__doc__,
          "parameters": m.model_json_schema()}} for n, m in MODELS.items()]

# ---------- storage ----------
def load() -> dict:
    return json.loads(DB.read_text()) if DB.exists() else {}

def save(db: dict):
    DB.write_text(json.dumps(db, indent=2))

def new_ticket(db, email, **fields) -> dict:
    tid = f"T{len(db) + 1:04d}"
    db[tid] = {"id": tid, "email": email, "status": "open", "notes": [],
               "handoff": None, "created": time.strftime("%F %T"), **fields}
    return db[tid]

def escalate(email: str, a: Escalate) -> dict:
    with LOCK:
        db = load()
        mine = [t for t in db.values() if t["email"] == email and t["status"] != "resolved"]
        t = mine[-1] if mine else new_ticket(db, email, title="Human handoff",
                description=a.reason, category="other", priority="high")
        t.update(status="escalated", priority="urgent",
                 handoff={"reason": a.reason, "summary": a.summary})
        save(db)
        return t

def run_tool(email: str, name: str, raw: dict) -> dict:
    a = MODELS[name].model_validate(raw)
    if name == "escalate_to_human":
        return {"ticket_id": escalate(email, a)["id"], "status": "escalated"}
    if name == "get_order":
        o = ORDERS.get(a.order_id.upper())
        return o if o and o["email"] == email else {"error": "order not found"}
    with LOCK:
        db = load()
        if name == "create_ticket":
            t = new_ticket(db, email, **a.model_dump())
            save(db)
            return t
        if name == "get_ticket":
            return {"tickets": [t for t in db.values() if t["email"] == email
                                and a.ticket_id in (None, t["id"])]}
        t = db.get(a.ticket_id)
        if not t or t["email"] != email:  # never expose other customers
            return {"error": "ticket not found"}
        t["notes"].append(a.note)
        if a.priority:
            t["priority"] = a.priority
        if a.status and t["status"] != "escalated":
            t["status"] = a.status
        save(db)
        return t

# ---------- sentiment: local, no LLM call ----------
ANGER = re.compile(
    r"\b(furious|angry|pissed|wtf|scam|fraud|worst|useless|pathetic|ridiculous|"
    r"unacceptable|bakwas|bekar|ghatiya|(real|actual) (person|human)|"
    r"(talk|speak) (to|with) (a |an )?(human|person|agent|manager))\b", re.I)

def is_angry(text: str) -> bool:
    score = vader.polarity_scores(text)["compound"]
    shouting = text.isupper() and len(text) > 8
    return bool(ANGER.search(text)) or score <= -0.65 or (shouting and score < 0)

def summarise_handoff(email: str, history: list):
    """Runs in the background so the angry customer never waits."""
    try:
        transcript = "\n".join(f"{m.type}: {m.content}" for m in history if m.content)
        bot = llm.bind_tools([TOOLS[-1]], tool_choice="escalate_to_human")
        r = bot.invoke([SystemMessage("Summarise this support chat in exactly 3 factual bullets."),
                        HumanMessage(transcript)])
        escalate(email, Escalate.model_validate(r.tool_calls[0]["args"]))
    except Exception as e:  # the fallback summary stays in place
        print("summary failed:", e)

# ---------- chat ----------
def chat(email: str, text: str):
    """Yields the reply as it streams."""
    history = SESSIONS.get(email, []) + [HumanMessage(text)]

    if is_angry(text):
        t = escalate(email, Escalate(reason="Angry or asked for a human", summary=[
            f"Customer said: {text[:200]}",
            "Flagged automatically; chat summary pending",
            "Contact the customer and review the ticket"]))
        reply = (f"I'm sorry about this. I've passed you to a human teammate "
                 f"under ticket {t['id']}, so you won't need to start over.")
        SESSIONS[email] = history + [AIMessage(reply)]
        threading.Thread(target=summarise_handoff, args=(email, SESSIONS[email])).start()
        yield reply
        return

    bot = llm.bind_tools(TOOLS)
    try:
        for _ in range(5):  # tool-loop cap
            msg = None
            for chunk in bot.stream([SystemMessage(SYSTEM)] + history):
                msg = chunk if msg is None else msg + chunk
                if chunk.content:
                    yield chunk.content
            history.append(msg)
            if not msg.tool_calls and not msg.invalid_tool_calls:
                SESSIONS[email] = history
                return
            for c in msg.tool_calls:
                try:
                    out, status = run_tool(email, c["name"], c["args"]), "success"
                except (ValidationError, KeyError) as e:
                    out, status = {"error": str(e)}, "error"  # model retries
                history.append(ToolMessage(json.dumps(out), tool_call_id=c["id"], status=status))
            for c in msg.invalid_tool_calls:
                history.append(ToolMessage("Invalid JSON arguments, try again.",
                                           tool_call_id=c["id"], status="error"))
        yield " Sorry, I couldn't finish that. Please ask for a human."
    except groq.APIError as e:
        print("Groq error:", e)
        yield "Sorry, I'm having trouble right now. Please try again."
