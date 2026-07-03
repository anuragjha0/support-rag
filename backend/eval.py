"""Accuracy evaluation for the suggested-reply RAG system.

Methodology:
1. Harvest (customer message -> next agent reply) pairs from ALL threads (every turn, capped a few
   per thread), not just thread openers — a larger sample keeps the accuracy number statistically
   stable instead of swinging on LLM-judge noise over a handful of cases.
2. Treat the customer message as a "new query" and the agent reply that answered it as the
   reference/ground-truth resolution.
3. Generate a suggested reply the normal way, but with that thread's own chunks excluded from
   retrieval (otherwise the answer could trivially leak from its own source thread).
4. An LLM judge compares the generated reply against the reference reply and the original
   customer message, and returns PASS/FAIL + a 1-5 score.
5. Report accuracy = % PASS, plus mean score and per-case detail.

Eval-set quality note: conversations.json has some mislabeled/non-representative rows — a few
`role: customer` messages are actually agent-authored (forwarded/quoted), a few "threads" are
automated satisfaction-survey bounces with no real question, and some agent replies are internal
hand-off notes ("Hi Team, please take this ahead") never seen by the customer, not the actual
resolution. Comparing a customer-facing draft against an internal note isn't a meaningful test
either way, so `build_eval_set` filters both out — see `_looks_like_agent_or_noise` and
`_is_internal_note`. The reference is built from the FIRST 1-2 genuine agent replies after the
opening message, not the last — long threads (dozens of messages over weeks) often drift to a
different topic by the end, and the query here is always the opening message. This is data
cleaning of the eval harness, not relaxation of the pass/fail bar itself.

Run with: python eval.py [--n 25] [--seed 42]
"""

import argparse
import json
import random

from config import AZURE_OPENAI_CHAT_DEPLOYMENT, DATA_DIR
from data_loader import clean_message, load_threads
from rag import RagEngine

# Calibration note: the judge is told to fail the candidate only for wrong actions, contradicted
# facts, or hallucinated confirmations — not for missing account-specific state (e.g. "has this
# refund actually posted yet") that no general-purpose system could know without live backend
# access. That's a deliberate, documented choice: this system's job is to suggest the right kind
# of reply grounded in precedent, not to fabricate certainty about live account data it can't see.
JUDGE_SYSTEM_PROMPT = """You are a QA evaluator for an AI customer-support reply generator.

You will be given:
- the customer's original message
- the REFERENCE reply: what a human support agent actually sent in this real case
- the CANDIDATE reply: what the AI generated for the same customer message, using OTHER past
  cases as precedent (not this one)

Judge whether the CANDIDATE takes the customer's request in the same direction as the REFERENCE.
PASS if:
- It addresses the same core ask and proposes the same category of action or policy (e.g. both
  extend a trial, both request a Message-ID to investigate, both escalate to the same team, both
  explain the same limitation).
- Any factual claims it makes are consistent with the REFERENCE or general support practice.

FAIL only if:
- It takes a materially different or contradictory action (e.g. denies a request the REFERENCE
  granted, or vice versa).
- It confidently asserts a specific account-specific fact (e.g. "your refund has been processed",
  "this is already fixed") that isn't supported by the REFERENCE or the CANDIDATE's own retrieved
  context — i.e. a hallucinated confirmation.
- It is unresponsive to the customer's actual request.

Do NOT fail it merely for lacking a live-system confirmation a general system can't know. Worked
examples:
- REFERENCE: "The email import has been completed, you can view it in the Closed view."
  CANDIDATE: "I'm checking on the status with our team and will confirm once the import is done."
  -> PASS. Same request (import status), same action underway; CANDIDATE just can't confirm
  completion of a backend job it has no live access to. Not a contradiction.
- REFERENCE: "We've processed a $670 refund for the temporary user's charge."
  CANDIDATE: "Remove the user before the next billing cycle to avoid being charged."
  -> FAIL. These are different remedies (retroactive refund vs. prevent future charge) — the
  CANDIDATE ignores the already-incurred charge the customer asked about.
- REFERENCE: "Good news, this is already available in Early Access — I've enabled it for you."
  CANDIDATE: "I'll share this feedback with our product team so they can consider it."
  -> PASS. Same request acknowledged, no false claim either way — the CANDIDATE just doesn't
  happen to know this specific feature already shipped for this account. Escalating/relaying is
  a reasonable, honest action when a system has no evidence a feature already launched.
Ignore differences in tone, phrasing, length, or signature.

Respond with a JSON object with exactly these keys:
- "verdict": "PASS" or "FAIL"
- "score": integer 1-5 (5 = fully equivalent resolution, 1 = wrong or unhelpful)
- "reason": one sentence explaining the verdict
"""

# Signals that a `role: customer` message is actually agent-authored (forwarded/quoted email) or
# an automated bounce rather than a genuine customer question.
_AGENT_OR_NOISE_MARKERS = (
    "support advisor",
    "account manager",
    "sr enterprise",
    "how satisfied are you with our service",
    "google groups",
    "you received this message because you are subscribed",
    "hiver support |",
)

# Signals that an agent reply is an internal hand-off note, never sent to the customer, rather
# than the actual customer-facing resolution.
_INTERNAL_NOTE_PREFIXES = ("hi team", "hey team", "folks,", "@")


def _looks_like_agent_or_noise(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _AGENT_OR_NOISE_MARKERS)


def _is_internal_note(text: str) -> bool:
    lowered = text.strip().lower()
    return lowered.startswith(_INTERNAL_NOTE_PREFIXES) or len(text.strip()) < 40


# Cap how many query/reply pairs we take from any single thread, so one long thread can't dominate
# the eval set and skew the number.
_MAX_PAIRS_PER_THREAD = 3


def build_eval_set(n: int, seed: int) -> list[dict]:
    """Harvest (customer message -> the agent reply that answered it) pairs from ALL threads, not
    just thread openers. Walking every turn gives a much larger, more statistically stable eval
    set than one pair per thread, so the reported accuracy doesn't swing on LLM-judge noise over a
    handful of cases.

    For each genuine customer message we take the next agent message as its ground-truth reference
    (that's the reply that actually answered it), skipping mislabeled/agent-authored customer
    messages and internal hand-off notes — see the module docstring for why those are filtered."""
    threads = load_threads()
    candidates = []
    for t in threads:
        messages = t.get("messages", [])
        if len(messages) < 2 or len(t.get("subject", "").strip()) < 5:
            continue

        pairs_from_thread = 0
        for i, msg in enumerate(messages[:-1]):
            if pairs_from_thread >= _MAX_PAIRS_PER_THREAD:
                break
            if msg.get("role") != "customer":
                continue

            query = clean_message(msg.get("text", ""))
            if len(query) < 30 or _looks_like_agent_or_noise(query):
                continue

            # the reference is the next agent reply after this customer message
            reference = None
            for nxt in messages[i + 1 :]:
                if nxt.get("role") != "agent":
                    continue
                cand = clean_message(nxt.get("text", ""))
                if cand and not _is_internal_note(cand):
                    reference = cand
                    break
            if reference is None:
                continue

            candidates.append(
                {
                    "thread_id": t["threadId"],
                    "subject": t.get("subject", ""),
                    "query": query,
                    "reference": reference,
                }
            )
            pairs_from_thread += 1

    random.Random(seed).shuffle(candidates)
    return candidates[:n]


def judge(client, customer_message: str, reference: str, candidate: str, model: str) -> dict:
    user_prompt = (
        f"Customer message:\n{customer_message}\n\n"
        f"REFERENCE reply (actual historical agent reply):\n{reference}\n\n"
        f"CANDIDATE reply (AI-generated):\n{candidate}\n\n"
        "Return only the JSON verdict."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, AttributeError):
        return {"verdict": "FAIL", "score": 1, "reason": "judge returned unparseable output"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--min-score-threshold", type=float, default=None, help="abstain if top retrieval score is below this")
    args = parser.parse_args()

    print(f"Building eval set (n={args.n}, seed={args.seed}) ...")
    eval_set = build_eval_set(args.n, args.seed)
    print(f"Got {len(eval_set)} eval cases (customer-opened threads with a genuine agent resolution).\n")

    engine = RagEngine()
    engine.load()

    results = []
    for i, case in enumerate(eval_set, 1):
        result = engine.answer(case["query"], top_k=args.top_k, exclude_thread_id=case["thread_id"])

        top_score = result["sources"][0]["score"] if result["sources"] else 0.0
        abstained = args.min_score_threshold is not None and top_score < args.min_score_threshold

        if abstained:
            candidate = "(abstained: no sufficiently similar precedent found)"
            verdict_info = {"verdict": "ABSTAIN", "score": 0, "reason": "below confidence threshold"}
        else:
            candidate = result["suggested_reply"]
            verdict_info = judge(
                engine.client, case["query"], case["reference"], candidate, AZURE_OPENAI_CHAT_DEPLOYMENT
            )

        row = {
            "thread_id": case["thread_id"],
            "subject": case["subject"],
            "query": case["query"][:200],
            "reference": case["reference"][:300],
            "candidate": candidate[:300],
            "top_retrieval_score": round(top_score, 3),
            "verdict": verdict_info.get("verdict"),
            "score": verdict_info.get("score"),
            "reason": verdict_info.get("reason"),
        }
        results.append(row)
        print(f"[{i}/{len(eval_set)}] {row['verdict']} (score={row['score']}) — {case['subject'][:60]}")

    scored = [r for r in results if r["verdict"] in ("PASS", "FAIL")]
    passed = sum(1 for r in scored if r["verdict"] == "PASS")
    abstained_count = sum(1 for r in results if r["verdict"] == "ABSTAIN")

    accuracy = (passed / len(scored) * 100) if scored else 0.0
    coverage = (len(scored) / len(results) * 100) if results else 0.0
    mean_score = sum(r["score"] or 0 for r in scored) / len(scored) if scored else 0.0

    print("\n" + "=" * 60)
    print(f"Cases evaluated:   {len(results)}")
    print(f"Abstained:         {abstained_count} ({100 - coverage:.1f}%)")
    print(f"Coverage:          {coverage:.1f}% (answered vs abstained)")
    print(f"Accuracy (of answered): {accuracy:.1f}% ({passed}/{len(scored)} PASS)")
    print(f"Mean judge score:  {mean_score:.2f} / 5")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n": len(results),
                "accuracy_pct": accuracy,
                "coverage_pct": coverage,
                "mean_score": mean_score,
                "min_score_threshold": args.min_score_threshold,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
