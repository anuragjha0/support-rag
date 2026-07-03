import json

from openai import AzureOpenAI

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_CHAT_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    MIN_SCORE_THRESHOLD,
    TOP_K,
)
from vector_store import VectorStore

SYSTEM_PROMPT = """You are a support copilot that drafts the next reply to a customer by \
following how similar cases were actually handled in the past.

You are given excerpts from past support conversations (each tagged with its thread id and \
subject). Use them as precedent:
- If a clear precedent exists, draft a reply consistent with how it was resolved before —
  match its tone, structure, and the concrete actions/policy it used. If a precedent directly
  states a fact, limit, or plan feature relevant to the question, state it directly and
  confidently — don't hedge into a clarifying question just because you'd prefer more detail.
  Only ask a clarifying question when the excerpts genuinely don't cover the topic at all.
- If the excerpts are only partially relevant, draft your best reply but keep it general where
  the precedent doesn't cover specifics.
- If nothing relevant is provided, say so in the rationale and draft a reasonable general reply.
Never invent a thread id, or a specific account-status confirmation (e.g. "your refund has
posted", "this is already fixed on your account") that isn't directly evidenced by the excerpts —
if the precedent shows an action being taken but you can't confirm it's done for this account,
say you're doing/checking it rather than asserting it's already complete.

Respond with a JSON object with exactly two keys:
- "suggested_reply": the literal message text a support agent could send to the customer as-is
  (no meta-commentary, no thread ids inside it — just the message).
- "rationale": 2-4 sentences for the agent, explaining which past thread(s) informed the reply
  and why, referencing thread ids."""


class RagEngine:
    def __init__(self):
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
        self.store = VectorStore()

    def load(self):
        self.store.load()

    def answer(self, question: str, top_k: int = TOP_K, exclude_thread_id: str | None = None) -> dict:
        matches = self.store.search(question, top_k=top_k, exclude_thread_id=exclude_thread_id)

        context_blocks = []
        for m in matches:
            context_blocks.append(
                f"[thread {m['thread_id']} | subject: {m['subject']} | relevance: {m['score']:.2f}]\n"
                f"{m['text']}"
            )
        context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no matches found)"

        user_prompt = (
            f"Past conversation excerpts:\n\n{context}\n\n"
            f"New customer message:\n{question}\n\n"
            "Draft the reply as instructed, and return only the JSON object."
        )

        response = self.client.chat.completions.create(
            model=AZURE_OPENAI_CHAT_DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        try:
            parsed = json.loads(raw)
            suggested_reply = parsed.get("suggested_reply", "").strip()
            rationale = parsed.get("rationale", "").strip()
        except (json.JSONDecodeError, AttributeError):
            suggested_reply = raw or ""
            rationale = "(model did not return structured output; showing raw response)"

        sources = [
            {
                "thread_id": m["thread_id"],
                "subject": m["subject"],
                "customer": m["customer"],
                "score": m["score"],
                "snippet": m["text"][:400],
            }
            for m in matches
        ]

        top_score = matches[0]["score"] if matches else 0.0
        confidence = "high" if top_score >= MIN_SCORE_THRESHOLD else "low"

        return {
            "suggested_reply": suggested_reply,
            "rationale": rationale,
            "sources": sources,
            "top_score": top_score,
            "confidence": confidence,
        }
