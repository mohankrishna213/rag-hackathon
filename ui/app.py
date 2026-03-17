"""
ui/app.py

Full Streamlit app.
Run with:  streamlit run ui/app.py

Layout:
  Left  (2/3) — Chat interface with query input + answer + citations + RAGAS scores
  Right (1/3) — Live telemetry dashboard: latency, confidence trend, query type breakdown
"""
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import streamlit as st
import pandas as pd

from config.settings import settings
from graph.workflow   import run_query
from telemetry.tracker import get_telemetry_history, get_telemetry_summary

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "🔍 Agentic RAG Intelligence Hub",
    layout     = "wide",
    initial_sidebar_state = "collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stTextInput > div > div > input { font-size: 16px; }
  .confidence-badge {
      display: inline-block; padding: 4px 14px;
      border-radius: 20px; font-weight: 600; font-size: 14px;
  }
  .badge-high   { background: #d4edda; color: #155724; }
  .badge-medium { background: #fff3cd; color: #856404; }
  .badge-low    { background: #f8d7da; color: #721c24; }
  .agent-step {
      background: #f8f9fa; border-left: 3px solid #6f42c1;
      padding: 8px 12px; margin: 4px 0; border-radius: 0 6px 6px 0;
      font-size: 13px; color: #444;
  }
  .source-pill {
      display: inline-block; background: #e9ecef;
      padding: 3px 10px; border-radius: 12px;
      font-size: 12px; margin: 2px; color: #495057;
  }
  .metric-card {
      background: #f8f9fa; border-radius: 8px;
      padding: 12px 16px; margin: 6px 0;
      border: 1px solid #e9ecef;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
if "chat_history"  not in st.session_state: st.session_state.chat_history  = []
if "query_count"   not in st.session_state: st.session_state.query_count   = 0
if "last_result"   not in st.session_state: st.session_state.last_result   = None


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🔍 Agentic RAG Intelligence Hub")
st.markdown("*Multi-agent retrieval · Azure AI Foundry · Grounded answers with evaluation*")
st.divider()

# ── Main layout: Chat | Telemetry Dashboard ───────────────────────────────────
col_chat, col_dash = st.columns([2, 1], gap="large")


# ══════════════════════════════════════════════════════
# LEFT COLUMN — Chat
# ══════════════════════════════════════════════════════
with col_chat:

    # ── Canned queries for demo ──────────────────────
    st.markdown("**Quick demo queries:**")
    demo_queries = {
        "Policy":     "What is the data retention policy for customer records?",
        "Code":       "Explain how the authentication module works and what methods it exposes.",
        "Data":       "What are the key metrics in the dataset and what do they show?",
        "Regulation": "What are our GDPR obligations for EU customer data?",
        "Unknown":    "What is the CEO's personal email address?",   # Low confidence demo
    }
    demo_cols = st.columns(len(demo_queries))
    selected_demo = None
    for i, (label, q) in enumerate(demo_queries.items()):
        if demo_cols[i].button(label, use_container_width=True):
            selected_demo = q

    st.divider()

    # ── Query input ──────────────────────────────────
    query = st.text_input(
        "Ask a question about your knowledge base:",
        value = selected_demo or "",
        placeholder = "e.g. What does the refund policy say about digital products?",
        key = "query_input",
    )

    ask_col, clear_col = st.columns([4, 1])
    ask_clicked   = ask_col.button("🔎 Ask", type="primary", use_container_width=True)
    clear_clicked = clear_col.button("🗑 Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.chat_history = []
        st.session_state.last_result  = None
        st.rerun()

    # ── Run query ────────────────────────────────────
    if ask_clicked and query.strip():
        with st.spinner("🤖 Agents working: routing → retrieving → verifying → synthesizing..."):
            result = run_query(query.strip())

        st.session_state.last_result = result
        st.session_state.query_count += 1
        st.session_state.chat_history.append({
            "query":  query.strip(),
            "result": result,
        })

    # ── Display chat history ─────────────────────────
    for turn in reversed(st.session_state.chat_history):
        q = turn["query"]
        r = turn["result"]

        st.markdown(f"**🧑 You:** {q}")

        # Confidence badge
        label = r.get("confidence_label", "Unknown")
        score = r.get("confidence_score", 0.0)
        badge_class = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(label, "badge-medium")
        st.markdown(
            f'<span class="confidence-badge {badge_class}">⚡ {label} Confidence — {score:.0%}</span>',
            unsafe_allow_html=True,
        )

        # Answer
        st.markdown("**🤖 Answer:**")
        st.markdown(r.get("answer_with_citations", r.get("final_answer", "No answer generated.")))

        # Agent trace (collapsible)
        with st.expander("🔬 Agent trace"):
            node_lats = r.get("node_latencies", {})
            for node, ms in node_lats.items():
                st.markdown(
                    f'<div class="agent-step">⬡ <b>{node.capitalize()}</b> — {ms:.0f}ms</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(f"**Query type detected:** `{r.get('query_type', '?')}`")
            st.markdown(f"**Retrieval strategy:** `{r.get('retrieval_strategy', '?')}`")
            st.markdown(f"**Router reasoning:** {r.get('router_reasoning', '')}")
            if r.get("search_filter"):
                st.markdown(f"**Search filter applied:** `{r.get('search_filter')}`")

        # Citations
        citations = r.get("citations", [])
        if citations:
            st.markdown("**📄 Sources:**")
            pills_html = " ".join(f'<span class="source-pill">📄 {c}</span>' for c in citations)
            st.markdown(pills_html, unsafe_allow_html=True)

        # RAGAS eval scores
        eval_scores = r.get("eval_scores", {})
        if eval_scores:
            e1, e2, e3 = st.columns(3)
            e1.metric("Faithfulness",      f"{eval_scores.get('faithfulness',0):.2f}",      help="Does the answer only use retrieved context?")
            e2.metric("Answer Relevancy",  f"{eval_scores.get('answer_relevancy',0):.2f}",  help="Is the answer on-topic?")
            e3.metric("Context Precision", f"{eval_scores.get('context_precision',0):.2f}", help="Are the right chunks ranked first?")

        st.divider()


# ══════════════════════════════════════════════════════
# RIGHT COLUMN — Telemetry Dashboard
# ══════════════════════════════════════════════════════
with col_dash:
    st.markdown("### 📊 Live Telemetry")

    summary = get_telemetry_summary()
    history = get_telemetry_history()

    # Top-level KPIs
    k1, k2 = st.columns(2)
    k1.metric("Total Queries",   summary["total_queries"])
    k2.metric("Avg Latency",     f"{summary['avg_latency_ms']:.0f}ms")

    k3, k4 = st.columns(2)
    k3.metric("Avg Confidence",  f"{summary['avg_confidence']:.0%}")
    k4.metric("Avg Faithfulness",f"{summary['avg_faithfulness']:.2f}")

    k5, k6 = st.columns(2)
    k5.metric("High Conf %",     f"{summary['high_conf_pct']}%")
    k6.metric("Low Conf %",      f"{summary['low_conf_pct']}%",
              delta=f"-{summary['low_conf_pct']}%" if summary['low_conf_pct'] > 20 else None,
              delta_color="inverse")

    st.divider()

    # Confidence trend chart
    if len(history) >= 2:
        st.markdown("**Confidence score trend**")
        conf_df = pd.DataFrame([
            {"Query #": i+1, "Confidence": m["confidence_score"]}
            for i, m in enumerate(history)
        ])
        st.line_chart(conf_df.set_index("Query #"), height=160, use_container_width=True)

        # Latency per node (last query)
        last = history[-1]
        node_lat_keys = [k for k in last if k.startswith("latency_") and k.endswith("_ms") and k != "latency_ms"]
        if node_lat_keys:
            st.markdown("**Node latencies (last query)**")
            lat_df = pd.DataFrame([
                {"Node": k.replace("latency_", "").replace("_ms", ""), "ms": last[k]}
                for k in node_lat_keys
            ])
            st.bar_chart(lat_df.set_index("Node"), height=160, use_container_width=True)

        # Query type distribution
        if summary.get("query_types"):
            st.markdown("**Query type breakdown**")
            type_df = pd.DataFrame([
                {"Type": k, "Count": v}
                for k, v in summary["query_types"].items()
            ])
            st.bar_chart(type_df.set_index("Type"), height=140, use_container_width=True)

    else:
        st.info("📈 Metrics appear after your first query.")

    st.divider()

    # LangSmith deep link
    langsmith_project = settings.LANGCHAIN_PROJECT
    st.markdown(f"**🔗 Full traces in LangSmith:**")
    st.markdown(f"[smith.langchain.com →](https://smith.langchain.com/o/0/projects/p/{langsmith_project})")

    # Index stats button
    if st.button("🗂 Refresh index stats"):
        try:
            from ingest.indexer import get_index_stats
            stats = get_index_stats()
            st.success(f"Index docs: {stats['document_count']} | Size: {stats['storage_size_bytes']//1024}KB")
        except Exception as e:
            st.error(f"Index stats failed: {e}")
