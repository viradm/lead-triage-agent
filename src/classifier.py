"""
Lead classifier for the WhatsApp Lead Triage Agent.

Takes a conversation (one or more messages from a lead) and classifies it
into one of four categories, then determines the routing action.

Categories:
    tyre_kicker   - vague, low-effort, no specifics, no urgency
    info_seeker   - asks concrete factual questions answerable from listing data
    price_shopper - negotiates, compares prices, asks for discounts
    hot_buyer     - timeline, financing readiness, viewing request, or
                    explicit intent to proceed (MOU, contract, "I'll take it")

Routing rules:
    tyre_kicker   -> auto_reply (generic friendly response)
    info_seeker   -> auto_reply (RAG-grounded factual answer)
    price_shopper -> auto_reply + flag_for_followup (never auto-negotiate)
    hot_buyer      -> escalate_now (no auto-reply that could undercut agent)

Hard override: if the message mentions contracts, MOU, "sign", "deposit",
or "I'll take it" / "we'll proceed" - always escalate_now regardless of
classifier confidence. This is the safety net for high-stakes commitments.
"""

import json
import os

CLASSIFIER_SYSTEM_PROMPT = """You are a lead classification assistant for a Dubai real estate brokerage
called Marina Key Properties. Your job is to read an incoming WhatsApp message (or short
conversation) from a potential buyer and classify it into exactly one of these categories:

1. tyre_kicker
   - Vague, low-effort messages with no specifics ("hi is this available", "nice", "how much")
   - No clear buying intent or urgency signals

2. info_seeker
   - Asks concrete factual questions about a listing: price, size, amenities, payment plan,
     handover date, service charges, furnishing, rental yield
   - These can be answered directly from listing data, no negotiation involved

3. price_shopper
   - Compares to other listings, asks for a discount, proposes a lower price,
     asks if a payment plan is negotiable
   - Any negotiation signal puts it here, even if mixed with a factual question

4. hot_buyer
   - Mentions a timeline ("moving next month", "by end of this week")
   - Mentions financing readiness ("pre-approved", "cash buyer")
   - Requests a viewing
   - Explicit intent to proceed: "I'll take it", "let's sign", "MOU", "deposit", "we'll proceed"
   - A returning lead referencing a previous viewing with positive signals

Respond with a JSON object only, no other text:
{
  "category": "tyre_kicker" | "info_seeker" | "price_shopper" | "hot_buyer",
  "confidence": 0.0-1.0,
  "reasoning": "one sentence explanation",
  "contains_commitment_language": true | false
}

The "contains_commitment_language" field should be true if the message mentions
contracts, MOU, signing, deposits, or explicit intent to proceed - regardless of
which category you chose. This triggers a hard safety override.
"""


def get_routing_action(category: str, contains_commitment_language: bool) -> str:
    """
    Maps a classified category (plus the commitment-language override) to a
    routing action. This is intentionally simple and rule-based - the safety
    logic should not depend on LLM judgment alone.
    """
    # Hard override: any commitment language always escalates, no matter
    # what category the classifier picked.
    if contains_commitment_language:
        return "escalate_now"

    routing_map = {
        "tyre_kicker": "auto_reply",
        "info_seeker": "auto_reply",
        "price_shopper": "auto_reply_and_flag",
        "hot_buyer": "escalate_now",
    }
    return routing_map.get(category, "escalate_now")  # unknown category -> safe default


def format_conversation_for_classifier(messages: list[dict]) -> str:
    """
    Formats a list of {"from": "lead", "text": "..."} messages into a
    single string for the classifier prompt.
    """
    lines = []
    for msg in messages:
        sender = "Lead" if msg["from"] == "lead" else "Agent"
        lines.append(f"{sender}: {msg['text']}")
    return "\n".join(lines)


def load_sample_conversations(path: str = None) -> list[dict]:
    if path is None:
        path = os.path.join(
            os.path.dirname(__file__), "..", "data", "conversations", "sample_conversations.json"
        )
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Quick sanity check of the routing logic (no LLM call needed for this part)
    test_cases = [
        ("tyre_kicker", False, "auto_reply"),
        ("info_seeker", False, "auto_reply"),
        ("price_shopper", False, "auto_reply_and_flag"),
        ("hot_buyer", False, "escalate_now"),
        ("info_seeker", True, "escalate_now"),  # override test
        ("tyre_kicker", True, "escalate_now"),  # override test
    ]
    for category, commitment, expected in test_cases:
        result = get_routing_action(category, commitment)
        status = "PASS" if result == expected else "FAIL"
        print(f"{status}: category={category}, commitment={commitment} -> {result} (expected {expected})")
