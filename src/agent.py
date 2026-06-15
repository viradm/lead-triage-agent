"""
Main orchestration for the WhatsApp Lead Triage Agent.

Pipeline for an incoming lead message:

    1. Classify the message (category + commitment-language flag)
    2. Determine routing action from the classification (rule-based, see classifier.py)
    3. If routing involves an auto-reply:
        a. Retrieve relevant listing context via RAG
        b. Draft a reply grounded in that context
        c. Self-critique the draft against tone/policy rules
        d. If critique fails, regenerate once with feedback
    4. Return a structured result: category, routing action, draft reply (if any),
       and an escalation summary (if escalating)

Uses the Groq API (Llama 3.3) for LLM calls - same stack as the RAG CV chatbot.
Set GROQ_API_KEY as an environment variable to run with a real LLM.
If no key is set, runs in "mock mode" using simple heuristic stand-ins so the
pipeline can be demoed and tested end-to-end without API access.
"""

import json
import os

from classifier import (
    CLASSIFIER_SYSTEM_PROMPT,
    format_conversation_for_classifier,
    get_routing_action,
)
from retriever import get_listing_by_id, search_listings

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"

CRITIQUE_SYSTEM_PROMPT = """You are a quality-control reviewer for replies sent on behalf of
Marina Key Properties, a Dubai real estate brokerage. Review the draft reply below against
these rules:

1. The reply must NOT quote a price, discount, or payment plan term that is not present
   in the provided listing context.
2. The reply must NOT make any promises about negotiation, holding a unit, or contract terms.
3. The tone must be warm, professional, and concise (2-4 sentences max for WhatsApp).
4. The reply must NOT contain hallucinated facts (e.g. amenities not listed in the context).

Respond with a JSON object only:
{
  "passed": true | false,
  "issues": ["list of specific problems, empty if passed"],
  "revised_reply": "if passed=false, provide a corrected version, else null"
}
"""


def _call_groq(system_prompt: str, user_prompt: str) -> str:
    """
    Calls the Groq API with a system + user prompt and returns the raw
    text response. Requires GROQ_API_KEY to be set.
    """
    import requests

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _mock_classify(conversation_text: str) -> dict:
    """
    Heuristic mock classifier used when GROQ_API_KEY is not set.
    Lets the pipeline run end-to-end for demos/tests without an LLM.
    Not a substitute for the real classifier - just keeps the code path alive.
    """
    text = conversation_text.lower()

    commitment_keywords = ["mou", "sign", "deposit", "i'll take it", "we'll proceed", "proceed with"]
    contains_commitment = any(kw in text for kw in commitment_keywords)

    hot_keywords = [
        "viewing", "view the", "pre-approved", "next month", "this week", "this weekend",
        "moving", "48 hours", "hours", "financing is", "financing sorted", "ready to move",
        "want to move on it", "backup buyer",
    ]
    price_keywords = ["discount", "negotiable", "lower price", "better than", "lower offer", "cash offer"]
    info_keywords = ["price", "size", "sqft", "amenities", "payment plan", "furnished", "rental yield", "service charge", "handover"]

    if contains_commitment or any(kw in text for kw in hot_keywords):
        category = "hot_buyer"
        confidence = 0.85
    elif any(kw in text for kw in price_keywords):
        category = "price_shopper"
        confidence = 0.75
    elif any(kw in text for kw in info_keywords):
        category = "info_seeker"
        confidence = 0.8
    else:
        category = "tyre_kicker"
        confidence = 0.6

    return {
        "category": category,
        "confidence": confidence,
        "reasoning": "Mock classification based on keyword heuristics (no GROQ_API_KEY set).",
        "contains_commitment_language": contains_commitment,
    }


def classify_message(messages: list[dict]) -> dict:
    conversation_text = format_conversation_for_classifier(messages)

    if not GROQ_API_KEY:
        return _mock_classify(conversation_text)

    raw = _call_groq(CLASSIFIER_SYSTEM_PROMPT, conversation_text)
    return json.loads(raw)


def _mock_draft_reply(category: str, listing_context: dict | None) -> str:
    if category == "tyre_kicker":
        return (
            "Hi! Thanks for reaching out. Yes, this listing is still available - "
            "let me know if you'd like more details on pricing, size, or to arrange a viewing."
        )
    if category == "info_seeker" and listing_context:
        meta = listing_context["metadata"]
        return (
            f"Thanks for your interest! The {meta['title']} is priced at AED {meta['price_aed']:,} "
            f"and located in {meta['location']}. Happy to share more details or arrange a viewing."
        )
    if category == "price_shopper" and listing_context:
        meta = listing_context["metadata"]
        return (
            f"Thanks for the details! The {meta['title']} is currently listed at AED {meta['price_aed']:,}. "
            "I've shared your offer with our team and one of our agents will follow up shortly to discuss further."
        )
    return (
        "Thanks for the message! Let me share the listing details with you and "
        "have a member of our team follow up shortly."
    )


def draft_reply(category: str, messages: list[dict], listing_context: dict | None) -> str:
    if not GROQ_API_KEY:
        return _mock_draft_reply(category, listing_context)

    conversation_text = format_conversation_for_classifier(messages)
    context_text = listing_context["document"] if listing_context else "No specific listing matched."

    system_prompt = (
        "You are a WhatsApp assistant for Marina Key Properties, a Dubai real estate brokerage. "
        "Write a warm, concise reply (2-4 sentences) to the lead below. "
        "Only use facts present in the listing context provided - do not invent prices, "
        "amenities, or payment terms. Do not make negotiation promises."
    )
    user_prompt = (
        f"Lead category: {category}\n\n"
        f"Conversation:\n{conversation_text}\n\n"
        f"Listing context:\n{context_text}"
    )
    return _call_groq(system_prompt, user_prompt)


def _mock_critique(draft: str, listing_context: dict | None) -> dict:
    """
    Mock critique: checks for obvious red flags (mentions of negotiation
    promises or contract terms in the draft) without an LLM call.
    """
    red_flags = ["i can offer", "we'll hold", "discount of", "i promise", "guaranteed"]
    issues = [flag for flag in red_flags if flag in draft.lower()]
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "revised_reply": None if not issues else draft,  # mock mode doesn't rewrite
    }


def critique_reply(draft: str, listing_context: dict | None) -> dict:
    if not GROQ_API_KEY:
        return _mock_critique(draft, listing_context)

    context_text = listing_context["document"] if listing_context else "No specific listing matched."
    user_prompt = f"Draft reply:\n{draft}\n\nListing context:\n{context_text}"
    raw = _call_groq(CRITIQUE_SYSTEM_PROMPT, user_prompt)
    return json.loads(raw)


def run_agent(messages: list[dict], listing_id: str = None) -> dict:
    """
    Runs the full pipeline for a single lead conversation.

    Args:
        messages: list of {"from": "lead"|"agent", "text": "..."} dicts
        listing_id: optional known listing the conversation refers to.
                    If not provided, the agent retrieves the best match
                    via RAG based on the conversation text.

    Returns:
        dict with: category, confidence, routing_action, listing_context,
        draft_reply (or None if escalating without a draft), critique,
        escalation_summary (or None)
    """
    classification = classify_message(messages)
    category = classification["category"]
    contains_commitment = classification.get("contains_commitment_language", False)
    routing_action = get_routing_action(category, contains_commitment)

    result = {
        "category": category,
        "confidence": classification.get("confidence"),
        "reasoning": classification.get("reasoning"),
        "contains_commitment_language": contains_commitment,
        "routing_action": routing_action,
        "listing_context": None,
        "draft_reply": None,
        "critique": None,
        "escalation_summary": None,
    }

    # Resolve listing context (used for grounding replies and summaries)
    if listing_id:
        listing = get_listing_by_id(listing_id)
        if listing:
            from retriever import _listing_to_document  # local import to avoid cycle at module load

            result["listing_context"] = {
                "id": listing["id"],
                "document": _listing_to_document(listing),
                "metadata": {
                    "title": listing["title"],
                    "price_aed": listing["price_aed"],
                    "location": listing["location"],
                    "status": listing["status"],
                },
            }
    else:
        conversation_text = format_conversation_for_classifier(messages)
        matches = search_listings(conversation_text, n_results=1)
        if matches:
            result["listing_context"] = matches[0]

    # Auto-reply path (tyre_kicker, info_seeker, price_shopper)
    if routing_action in ("auto_reply", "auto_reply_and_flag"):
        draft = draft_reply(category, messages, result["listing_context"])
        critique = critique_reply(draft, result["listing_context"])

        if not critique["passed"] and critique.get("revised_reply"):
            draft = critique["revised_reply"]
            critique = critique_reply(draft, result["listing_context"])  # re-check revised version

        result["draft_reply"] = draft
        result["critique"] = critique

    # Escalation path (hot_buyer, or any commitment-language override)
    if routing_action == "escalate_now":
        conversation_text = format_conversation_for_classifier(messages)
        listing_title = (
            result["listing_context"]["metadata"]["title"]
            if result["listing_context"]
            else "unspecified listing"
        )
        result["escalation_summary"] = (
            f"[{category.upper()}] Lead re: {listing_title}. "
            f"Reason: {classification.get('reasoning', 'high-priority signal detected')}. "
            f"Conversation:\n{conversation_text}"
        )

    return result


if __name__ == "__main__":
    from classifier import load_sample_conversations

    conversations = load_sample_conversations()

    print(f"Running agent in {'LIVE (Groq)' if GROQ_API_KEY else 'MOCK'} mode\n")
    print("=" * 70)

    for conv in conversations:
        result = run_agent(conv["messages"], listing_id=conv.get("listing_id"))
        predicted = result["category"]
        true_label = conv["true_label"]
        match = "PASS" if predicted == true_label else "FAIL"

        print(f"\n[{conv['id']}] {match}  predicted={predicted}  true={true_label}")
        print(f"  routing: {result['routing_action']}")
        print(f"  message: {conv['messages'][-1]['text'][:80]}")
        if result["draft_reply"]:
            print(f"  draft reply: {result['draft_reply'][:120]}")
        if result["escalation_summary"]:
            print(f"  escalation: {result['escalation_summary'][:120]}")
