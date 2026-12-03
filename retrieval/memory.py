"""Conversation memory for follow-up questions (Task A2 / Experiment E4).

Short-term memory: the last few turns of the conversation (ConversationMemory).
Query rewriting: a follow-up such as "and in FY24?" is turned into a standalone question
("What was Swiggy's capital expenditure in FY24?") BEFORE guardrails and retrieval run.
Without this step, retrieval searches for "and in FY24?" and finds nothing useful, and the
out-of-scope check refuses the follow-up because it names no company or metric.

Design:
  1. No history, or the question already stands on its own  -> returned unchanged (no LLM call).
  2. Follow-up detected -> the LLM rewrites it using the last turns (temperature 0, short output).
  3. LLM unavailable or its output looks wrong -> rule-based fallback that carries the previous
     question's subject forward, so the system still works offline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_TURNS = 5

_FOLLOW_UP_MARKERS = re.compile(
    r"^(and|also|what about|how about|same|then|compared|vs\.?|versus)\b"
    r"|\b(it|its|they|their|them|this|that|these|those|the same|last year|previous year|prior year|"
    r"that year|the company|the firm|this company|that company)\b",
    re.IGNORECASE,
)
_PERIOD = re.compile(r"\b(FY\s?\d{2,4}|H[12]\s?FY\s?\d{2,4}|Q[1-4]\s?(FY)?\s?\d{2,4}|20\d{2}|19\d{2})\b",
                     re.IGNORECASE)

REWRITE_PROMPT = """You rewrite follow-up questions so they can be understood without the conversation.

Conversation so far (oldest first):
{history}

Follow-up question: {question}

Rewrite the follow-up as ONE standalone question. Keep the company, metric and period that the
follow-up refers to; replace pronouns ("it", "they", "that year") with what they mean. Change nothing
else, do not answer it, and do not add facts.
Return only the rewritten question on one line."""


@dataclass
class ConversationMemory:
    """Short-term memory: the last MAX_TURNS user/assistant turns of one conversation."""
    max_turns: int = MAX_TURNS
    turns: list[dict] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})
        self.turns = self.turns[-2 * self.max_turns:]

    @property
    def history(self) -> list[dict]:
        return list(self.turns)

    def clear(self) -> None:
        self.turns = []


def _company_names() -> set[str]:
    try:
        from prompting.guardrails import _COMPANIES
        return set(_COMPANIES)
    except Exception:
        return set()


def is_follow_up(question: str, history: list[dict] | None) -> bool:
    if not history:
        return False
    q = question.strip()
    names = _company_names()
    names_a_company = any(n in q.lower() for n in names)
    short = len(q.split()) <= 6
    return bool(_FOLLOW_UP_MARKERS.search(q)) or (short and not names_a_company)


def _last_user_question(history: list[dict]) -> str | None:
    for turn in reversed(history):
        if turn.get("role") == "user" and turn.get("content", "").strip():
            return turn["content"].strip()
    return None


_FILLER = re.compile(r"\b(and|also|what|about|how|in|for|the|then|same|year|quarter|period|was|is|it|its)\b|[?.,!]",
                     re.IGNORECASE)
_PRONOUN = re.compile(r"\b(its|their|it|they|the company|this company|that company)\b", re.IGNORECASE)


def _rule_based(question: str, history: list[dict]) -> str:
    """Offline fallback when the LLM is unavailable.
    - Follow-up that only names a new period ("And in FY24?") -> previous question with the period swapped.
    - Otherwise -> the follow-up with pronouns replaced by the company from the previous question."""
    prev = _last_user_question(history)
    if not prev:
        return question
    new_period = _PERIOD.search(question)
    only_period = new_period and not _FILLER.sub(" ", _PERIOD.sub(" ", question)).strip()
    if only_period and _PERIOD.search(prev):
        return _PERIOD.sub(new_period.group(0), prev, count=1)
    company = next((n for n in sorted(_company_names(), key=len, reverse=True) if n in prev.lower()), None)
    if company:
        name = company.title() if company.islower() else company
        q = _PRONOUN.sub(lambda m: name + ("'s" if m.group(0).lower() in ("its", "their") else ""), question, count=1)
        return q if name.lower() in q.lower() else f"{q.rstrip('?')} for {name}?"
    return f"{prev} Follow-up: {question}"


def _looks_valid(rewrite: str, question: str) -> bool:
    r = rewrite.strip()
    if not r or len(r) > 400 or "\n" in r:
        return False
    if r.lower().startswith(("i ", "i'm", "sorry", "as an ai")):
        return False
    return len(r.split()) >= len(question.split())


def rewrite_query(question: str, history: list[dict] | None, llm=None) -> str:
    """Return a standalone version of `question` given recent `history` (list of {role, content}).

    `llm` is a callable prompt -> {"answer": str}; defaults to prompting.llm_client.generate_response.
    """
    if not history or not is_follow_up(question, history):
        return question
    recent = history[-2 * MAX_TURNS:]
    convo = "\n".join(f"{t.get('role', 'user').capitalize()}: {str(t.get('content', '')).strip()[:500]}"
                      for t in recent)
    try:
        if llm is None:
            from prompting.llm_client import generate_response as llm
        out = llm(REWRITE_PROMPT.format(history=convo, question=question.strip()))
        rewrite = (out.get("answer") if isinstance(out, dict) else str(out)).strip().strip('"')
        if _looks_valid(rewrite, question):
            return rewrite
    except Exception:
        pass
    return _rule_based(question, recent)
