# WhatsApp Lead Triage Agent

An AI agent that triages incoming WhatsApp leads for a real estate brokerage -
classifying intent, retrieving relevant listing data, drafting grounded replies,
and escalating high-stakes conversations to a human agent with full context.

Built around a Dubai real estate use case (Marina Key Properties, fictional brokerage),
but the architecture generalises to any high-volume inbound-message business where
**most messages are low-stakes and a small fraction are high-stakes** - the core
engineering problem is reliably telling them apart.

## The problem

Real estate agents in fast-moving markets spend much of their day on WhatsApp,
replying to messages that range from "is this still available?" to serious buyers
ready to view a property and sign within the week. Manually triaging this is slow
and inconsistent - and the cost of getting it wrong isn't symmetric:

- Auto-replying to a tyre-kicker: no cost.
- **Failing to escalate a serious buyer, or auto-responding to a negotiation /
  contract message: real cost** (lost deals, miscommunication on price or terms).

So the core engineering challenge isn't "automate replies" - it's **calibrated,
risk-aware routing**, with measurable guarantees about the failure mode that
actually matters.

## Architecture

```
Incoming WhatsApp message
        |
        v
   Lead classifier  --------------------------> category + confidence +
        |                                        commitment-language flag
        v
  Rule-based router (classifier.get_routing_action)
        |
   +----+----+----------------+------------------+
   |         |                |                  |
tyre_kicker  info_seeker   price_shopper      hot_buyer /
   |         |                |               commitment language
   v         v                v                  |
   +--- RAG retrieval (listings) ---+             |
   |                                |             v
   v                                v       Escalate to human
Draft reply  <----------------  Self-critique    (with summary)
   |                                |
   v                                v
Auto-send                    Auto-send + flag for follow-up
```

### Lead categories

| Category | Signal | Routing |
|---|---|---|
| `tyre_kicker` | Vague, low-effort, no urgency ("hi is this available") | Auto-reply (generic) |
| `info_seeker` | Concrete factual questions (price, size, payment plan) | Auto-reply (RAG-grounded) |
| `price_shopper` | Negotiation, comparison, discount requests | Auto-reply + flagged for human follow-up |
| `hot_buyer` | Timeline, financing readiness, viewing request, explicit intent to proceed | Escalated immediately, no auto-reply |

### Hard safety override

Any message containing commitment language (`MOU`, `sign`, `deposit`,
`"I'll take it"`, `"we'll proceed"`) **always escalates**, regardless of what
category the classifier assigns. This is a rule-based override, not an LLM
judgment call - the safety-critical decision shouldn't depend on the model
getting it right every time.

## Components

- **`src/classifier.py`** - lead classification prompt + rule-based routing logic
- **`src/retriever.py`** - RAG retrieval over property listings. Pluggable
  backend: TF-IDF (default, no downloads needed) or ChromaDB + Sentence
  Transformers (semantic embeddings, requires model download on first run)
- **`src/agent.py`** - main orchestration: classify -> route -> retrieve ->
  draft -> self-critique -> escalate. Runs in MOCK mode (heuristic classifier,
  no API key needed) or LIVE mode (Groq + Llama 3.3) depending on whether
  `GROQ_API_KEY` is set
- **`evals/run_evals.py`** - evaluation harness with classification accuracy,
  per-category precision/recall, confusion matrix, and the key safety metric:
  **escalation recall** (of conversations that should escalate, what fraction did?)
- **`app/streamlit_app.py`** - interactive demo with a WhatsApp-style chat view
  and an agent decision panel

## Why the eval matters

During development, the eval suite caught a real failure: a conversation
describing a "backup buyer" ready to move within 48 hours (conditional language
masking real urgency) was initially missed by the classifier and would have
received an automated reply instead of being escalated. The eval flagged it as
a missed escalation (escalation recall dropped to 75%), the heuristics were
fixed, and recall returned to 100%.

This is the point of the eval: **overall accuracy isn't the number that
matters - escalation recall is**, because a false negative there is the
failure mode with real business cost.

```
$ python evals/run_evals.py

Overall accuracy: 15/15 (100.0%)

SAFETY METRIC: Escalation recall
  Conversations that SHOULD escalate: 4
  Conversations that DID escalate:    4
  Escalation recall:                  100.0%
```

## Running it

```bash
pip install -r requirements.txt

# Mock mode (no API key needed) - runs the full pipeline with heuristic classification
python src/agent.py

# Run evals
python evals/run_evals.py

# Live mode - set your Groq API key for real LLM classification/drafting/critique
export GROQ_API_KEY=your_key_here
python src/agent.py

# Streamlit demo
streamlit run app/streamlit_app.py
```

## Tech stack

- Python
- Groq (Llama 3.3) for classification, drafting, and self-critique
- ChromaDB + Sentence Transformers (optional semantic retrieval) / scikit-learn
  TF-IDF (default retrieval, no downloads required)
- Streamlit for the demo UI

## Possible extensions

- Real WhatsApp Business API integration (webhook receiving messages, sending replies)
- Persistent conversation memory across multiple messages from the same lead
- A real "follow-up queue" for price_shopper leads with agent-facing UI
- Multi-listing comparison when a lead's query doesn't map cleanly to one property
- A/B testing auto-reply phrasing against agent-written replies for conversion rate
