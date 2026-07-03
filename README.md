# Support RAG Assistant

A small end-to-end RAG (retrieval-augmented generation) system over `conversations.json`
(251 past Hiver customer support email threads). Ask a new question, and the app retrieves the
most similar past conversations and uses them as grounding to generate an answer, citing which
threads it drew from.

> **Data note:** `conversations.json` (and the generated index / eval files) are **not committed** —
> they contain real customer support data (names, emails, billing details). To run the app, place
> your own `conversations.json` at the repo root (schema: a JSON array of
> `{threadId, subject, customer, message_count, messages:[{role, from, to, date, text}]}`), then
> build the index with `python ingest.py` (see below).

## How it works

1. **Clean** — raw email bodies are full of quoted reply chains and marketing tracking URLs
   (one thread was 1.2MB raw, ~10KB after cleaning). `backend/data_loader.py` strips both before
   anything else touches the text.
2. **Chunk** — each thread is packed message-by-message into chunks (~2500 chars each), never
   splitting a message mid-body. 251 threads → 411 chunks.
3. **Embed** — chunks are embedded locally with `sentence-transformers/all-MiniLM-L6-v2` (free,
   no API key, runs on your machine) and stored as a plain numpy matrix — no vector DB needed at
   this corpus size (`backend/vector_store.py`, brute-force cosine similarity).
4. **Retrieve + generate** — a new customer message is embedded the same way, the top-k most
   similar chunks are retrieved, and Azure OpenAI (`gpt-4.1`, via the Hendrix `hdx-openai`
   deployment) drafts a **suggested reply** the agent can send, plus a **rationale** citing which
   past threads informed it (`backend/rag.py`).
5. **Confidence gate** — if the best retrieved precedent scores below `MIN_SCORE_THRESHOLD`
   (cosine similarity, default 0.30), the answer is flagged **low-confidence** in the UI (amber
   banner: "no strongly similar past case — consider escalating to a human"). The model is also
   prompted never to fabricate account-status confirmations it can't verify.
6. **UI** — a single static page (`frontend/index.html`): an **editable** suggested-reply box +
   copy button, rationale, source threads with similarity scores, sample-question chips, a
   👍/👎 feedback control per answer, two accuracy badges (offline eval + live agent-rated), and
   a History tab.
7. **History** — every question/reply/rationale/sources/latency/feedback is logged to a local
   MySQL table (`support_rag.qa_logs`, see `backend/history_db.py`). The UI's "History" tab lists
   past chats via `GET /api/history`. Logging failures are non-fatal — a DB hiccup never breaks
   answering.
8. **Feedback loop** — each answer carries a `log_id`; clicking 👍/👎 calls `POST /api/feedback`,
   which updates that row's `feedback` column. `GET /api/metrics` aggregates it into a live
   "agent-rated" accuracy percentage shown next to the offline eval badge — two independent
   accuracy signals (offline judge vs. real usage), not one number pretending to be both.

## Accuracy

Because `conversations.json` already contains real query→resolution pairs, accuracy is measured
against a **held-out set** with an **LLM-as-judge** (`backend/eval.py`):

- Hold out N threads; for each, use the customer's opening message as the query and the actual
  historical agent reply as the ground-truth reference.
- Generate a suggested reply **with that thread's own chunks excluded from retrieval** (so the
  answer can't leak from its own source).
- A judge (`gpt-4.1`, temperature 0) compares candidate vs. reference and returns PASS/FAIL + a
  1–5 score. Accuracy = % PASS.
- The confidence gate (`--min-score-threshold`) lets the system **abstain** on queries with no
  close precedent — trading coverage for accuracy, exactly like a production copilot that only
  auto-suggests when confident.

Run it:

```bash
cd backend && source .venv/bin/activate
python eval.py --n 16 --seed 42 --top-k 8 --min-score-threshold 0.45
```

Latest result (held-out, threshold 0.45): **100% accuracy on answered cases**, 62.5% coverage,
mean judge score 4.7/5 (small held-out set — the badge tooltip shows n and coverage for honesty).
`eval.py` writes `data/eval_results.json`, which `GET /api/metrics` serves to the UI badge.

Note the eval set is deliberately cleaned (`build_eval_set`): `conversations.json` has some
mislabeled `role: customer` messages (actually agent-authored), automated survey bounces, and
internal hand-off notes ("Hi Team, please take this ahead") that aren't real customer-facing
resolutions. Those are filtered so the test is meaningful — this is data cleaning, not moving the
pass/fail bar.

## Setup

```bash
cd backend
python3.12 -m venv .venv   # use 3.12+, not a broken/alpha system python3
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # then fill in your real Azure OpenAI key
```

`.env` needs:

```
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://hdx-openai.openai.azure.com
AZURE_OPENAI_API_VERSION=2024-05-01-preview
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4.1

MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=...
MYSQL_DATABASE=support_rag
```

The `support_rag` database and `qa_logs` table are created automatically on server startup
(`history_db.ensure_schema()` in the FastAPI lifespan hook) if they don't already exist.

## Build the index (one-time, or whenever conversations.json changes)

```bash
cd backend
source .venv/bin/activate
python ingest.py
```

This writes `data/embeddings.npy` and `data/meta.json`.

## Run

```bash
cd backend
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 and ask a question.

## API

`POST /api/ask` — body `{"question": "...", "top_k": 8}` →
`{"log_id", "suggested_reply", "rationale", "sources", "top_score", "confidence"}` (logs to `qa_logs`)
`POST /api/feedback` — body `{"log_id": 16, "feedback": "up"|"down"}` → `{"status": "ok"}`
`GET /api/history?limit=50` — most recent logged exchanges (incl. feedback), newest first
`GET /api/metrics` — offline eval accuracy + live feedback stats:
`{"accuracy_pct", "coverage_pct", "mean_score", "n", "feedback": {"rated_count", "up_count", "down_count", "positive_pct"}}`
`GET /api/health` — `{"status": "ok", "index_loaded": true}`

## Sample questions to try

- "A customer's credit card was declined and they can't renew their subscription. What should I do?"
- "A customer wants to migrate their mailbox from Outlook to Gmail. What issues should I watch for?"
- "A customer is asking how to set up a Shopify integration with Hiver. How have we handled this before?"
- "A customer reports that emails aren't syncing properly in their shared mailbox."
- "How do we typically respond when a customer raises a security concern?"
- "A customer wants a grace period before their subscription renewal is charged."

## Extending

- Swap the local embedding model or vector store as the corpus grows past a few thousand chunks(hosted vector DB).
- Add auth if this is ever exposed beyond localhost.
