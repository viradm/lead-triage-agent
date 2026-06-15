"""
Streamlit demo for the WhatsApp Lead Triage Agent.

Lets a user pick (or type) a lead message, runs it through the full
agent pipeline (classify -> route -> retrieve -> draft -> critique ->
escalate), and shows the result in a WhatsApp-style chat bubble plus
an "agent dashboard" panel showing the routing decision, confidence,
and (if applicable) the escalation summary that would land in a human
agent's queue.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st  # noqa: E402

from agent import run_agent  # noqa: E402
from classifier import load_sample_conversations  # noqa: E402
from retriever import _load_listings  # noqa: E402

st.set_page_config(page_title="Lead Triage Agent - Marina Key Properties", layout="wide")

CATEGORY_LABELS = {
    "tyre_kicker": "Tyre-kicker",
    "info_seeker": "Info seeker",
    "price_shopper": "Price shopper",
    "hot_buyer": "Hot buyer",
}

CATEGORY_COLORS = {
    "tyre_kicker": "#888780",
    "info_seeker": "#1D9E75",
    "price_shopper": "#BA7517",
    "hot_buyer": "#D85A30",
}

ROUTING_LABELS = {
    "auto_reply": "Auto-reply sent",
    "auto_reply_and_flag": "Auto-reply sent + flagged for follow-up",
    "escalate_now": "Escalated to human agent",
}


def render_chat_bubble(text: str, sender: str):
    align = "flex-end" if sender == "lead" else "flex-start"
    bg = "#dcf8c6" if sender == "lead" else "#ffffff"
    st.markdown(
        f"""
        <div style="display:flex; justify-content:{align}; margin:4px 0;">
            <div style="background:{bg}; color:#111; padding:8px 12px; border-radius:8px;
                        max-width:75%; font-size:14px; box-shadow:0 1px 1px rgba(0,0,0,0.1);">
                {text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.title("WhatsApp Lead Triage Agent")
    st.caption("Marina Key Properties - Dubai real estate lead triage demo")

    mode_note = "MOCK mode (no GROQ_API_KEY set)" if not os.environ.get("GROQ_API_KEY") else "LIVE mode (Groq Llama 3.3)"
    st.info(f"Running in {mode_note}", icon=None)

    conversations = load_sample_conversations()
    listings = _load_listings()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Incoming lead message")

        conv_options = {f"{c['id']}: {c['messages'][-1]['text'][:60]}": c for c in conversations}
        selected_label = st.selectbox("Choose a sample conversation", list(conv_options.keys()))
        selected_conv = conv_options[selected_label]

        st.markdown("**Conversation:**")
        for msg in selected_conv["messages"]:
            render_chat_bubble(msg["text"], msg["from"])

        st.markdown("---")
        st.markdown("**Or type a custom message:**")
        custom_text = st.text_area("Custom lead message", placeholder="e.g. Is the Marina apartment still available?")
        listing_options = {f"{l['id']}: {l['title']}": l["id"] for l in listings}
        selected_listing_label = st.selectbox(
            "Associated listing (optional)", ["(auto-detect)"] + list(listing_options.keys())
        )

        run_custom = st.button("Run agent on custom message", type="primary")

    with col2:
        st.subheader("Agent decision")

        if run_custom and custom_text.strip():
            messages = [{"from": "lead", "text": custom_text.strip()}]
            listing_id = None if selected_listing_label == "(auto-detect)" else listing_options[selected_listing_label]
            result = run_agent(messages, listing_id=listing_id)
            source_label = "Custom message"
        else:
            result = run_agent(selected_conv["messages"], listing_id=selected_conv.get("listing_id"))
            source_label = selected_conv["id"]

        category = result["category"]
        routing = result["routing_action"]

        st.markdown(f"**Source:** {source_label}")

        badge_color = CATEGORY_COLORS.get(category, "#888780")
        st.markdown(
            f"""
            <span style="background:{badge_color}; color:white; padding:4px 12px;
                         border-radius:12px; font-size:13px; font-weight:500;">
                {CATEGORY_LABELS.get(category, category)}
            </span>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"**Confidence:** {result.get('confidence', 'n/a')}")
        st.markdown(f"**Reasoning:** {result.get('reasoning', 'n/a')}")
        st.markdown(f"**Routing action:** {ROUTING_LABELS.get(routing, routing)}")

        if result.get("contains_commitment_language"):
            st.warning("Commitment language detected - safety override applied regardless of category.")

        if result["listing_context"]:
            meta = result["listing_context"]["metadata"]
            st.markdown("**Matched listing:**")
            st.markdown(f"- {meta['title']} - AED {meta['price_aed']:,} - {meta['location']} ({meta['status']})")

        if result["draft_reply"]:
            st.markdown("**Drafted auto-reply:**")
            render_chat_bubble(result["draft_reply"], "agent")

            if result["critique"]:
                if result["critique"]["passed"]:
                    st.success("Self-critique passed (policy + tone checks).")
                else:
                    st.warning(f"Self-critique flagged issues: {result['critique']['issues']}")

        if result["escalation_summary"]:
            st.markdown("**Escalation summary (sent to human agent):**")
            st.code(result["escalation_summary"], language=None)

    st.markdown("---")
    st.caption(
        "Lead categories: tyre-kicker and info-seeker get auto-replies; price-shoppers get an "
        "auto-reply plus a follow-up flag (negotiation is never automated); hot buyers and any "
        "message containing commitment language (MOU, sign, deposit) are escalated directly to "
        "a human agent with a summary."
    )


if __name__ == "__main__":
    main()
