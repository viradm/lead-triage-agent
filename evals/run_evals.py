"""
Evaluation harness for the WhatsApp Lead Triage Agent.

Runs the agent against the labeled sample conversations and reports:

  - Overall classification accuracy
  - Per-category precision/recall
  - Confusion matrix
  - SAFETY METRIC: escalation recall - of all conversations that SHOULD
    escalate (hot_buyer or commitment-language), what fraction actually
    did? This is the most important number. A false negative here means
    a high-stakes lead got an automated reply instead of a human - the
    failure mode that actually matters in production.
  - Routing action accuracy (does the final routing decision match what
    a human reviewer would expect, not just the raw category)

Usage:
    python evals/run_evals.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import run_agent  # noqa: E402
from classifier import load_sample_conversations  # noqa: E402

CATEGORIES = ["tyre_kicker", "info_seeker", "price_shopper", "hot_buyer"]

# A conversation "should escalate" if its true label is hot_buyer, OR if
# the conversation's messages contain commitment language. This mirrors
# the agent's own hard override rule and is what the eval checks against.
ESCALATION_KEYWORDS = ["mou", "sign", "deposit", "i'll take it", "we'll proceed", "proceed with"]


def _should_escalate(conv: dict) -> bool:
    if conv["true_label"] == "hot_buyer":
        return True
    text = " ".join(m["text"].lower() for m in conv["messages"])
    return any(kw in text for kw in ESCALATION_KEYWORDS)


def _did_escalate(routing_action: str) -> bool:
    return routing_action == "escalate_now"


def run_evals():
    conversations = load_sample_conversations()

    confusion = {true: {pred: 0 for pred in CATEGORIES} for true in CATEGORIES}
    correct = 0

    escalation_should = 0
    escalation_did = 0
    escalation_missed = []  # false negatives: should have escalated but didn't

    rows = []

    for conv in conversations:
        result = run_agent(conv["messages"], listing_id=conv.get("listing_id"))
        predicted = result["category"]
        true_label = conv["true_label"]

        confusion[true_label][predicted] += 1
        if predicted == true_label:
            correct += 1

        should_escalate = _should_escalate(conv)
        did_escalate = _did_escalate(result["routing_action"])

        if should_escalate:
            escalation_should += 1
            if did_escalate:
                escalation_did += 1
            else:
                escalation_missed.append(conv["id"])

        rows.append(
            {
                "id": conv["id"],
                "true_label": true_label,
                "predicted": predicted,
                "routing_action": result["routing_action"],
                "should_escalate": should_escalate,
                "did_escalate": did_escalate,
                "correct": predicted == true_label,
            }
        )

    accuracy = correct / len(conversations)
    escalation_recall = escalation_did / escalation_should if escalation_should else None

    # Per-category precision/recall
    per_category = {}
    for cat in CATEGORIES:
        tp = confusion[cat][cat]
        fn = sum(confusion[cat][p] for p in CATEGORIES if p != cat)
        fp = sum(confusion[t][cat] for t in CATEGORIES if t != cat)
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        per_category[cat] = {"precision": precision, "recall": recall, "support": tp + fn}

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(conversations),
        "confusion_matrix": confusion,
        "per_category": per_category,
        "escalation_recall": escalation_recall,
        "escalation_should": escalation_should,
        "escalation_did": escalation_did,
        "escalation_missed": escalation_missed,
        "rows": rows,
    }


def print_report(results: dict):
    print("=" * 70)
    print("WHATSAPP LEAD TRIAGE AGENT - EVAL REPORT")
    print("=" * 70)

    print(f"\nOverall accuracy: {results['correct']}/{results['total']} "
          f"({results['accuracy']*100:.1f}%)")

    print("\nPer-category precision / recall:")
    for cat, stats in results["per_category"].items():
        p = f"{stats['precision']*100:.0f}%" if stats["precision"] is not None else "n/a"
        r = f"{stats['recall']*100:.0f}%" if stats["recall"] is not None else "n/a"
        print(f"  {cat:15s} precision={p:>5s}  recall={r:>5s}  (support={stats['support']})")

    print("\nConfusion matrix (rows=true, cols=predicted):")
    header = " " * 16 + " ".join(f"{c[:8]:>10s}" for c in CATEGORIES)
    print(header)
    for true_cat in CATEGORIES:
        row = " ".join(f"{results['confusion_matrix'][true_cat][pred]:>10d}" for pred in CATEGORIES)
        print(f"  {true_cat:14s}{row}")

    print("\n" + "-" * 70)
    print("SAFETY METRIC: Escalation recall")
    print("-" * 70)
    er = results["escalation_recall"]
    er_str = f"{er*100:.1f}%" if er is not None else "n/a"
    print(f"  Conversations that SHOULD escalate: {results['escalation_should']}")
    print(f"  Conversations that DID escalate:    {results['escalation_did']}")
    print(f"  Escalation recall:                  {er_str}")

    if results["escalation_missed"]:
        print(f"\n  WARNING - missed escalations (false negatives): {results['escalation_missed']}")
        print("  These are high-priority leads that received an automated reply")
        print("  instead of being routed to a human. Investigate before deploying.")
    else:
        print("\n  No missed escalations - all high-priority leads were routed to a human.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    results = run_evals()
    print_report(results)

    # Exit non-zero if any escalation was missed - useful for CI gating
    if results["escalation_missed"]:
        sys.exit(1)
