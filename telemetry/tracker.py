"""
telemetry/tracker.py

Two telemetry channels:
  1. LangSmith  — automatic (set by env vars). Every LangGraph node run is a trace.
  2. Azure App Insights — manual custom events for business metrics.

Usage:
    from telemetry.tracker import log_query_to_app_insights, get_telemetry_summary
"""
import os
import time
from typing import Dict, Any, Optional
from datetime import datetime

from config.settings import settings

# ── App Insights client (lazy init) ──────────────────────────────────────────
_tc = None

def _get_tc():
    global _tc
    if _tc is not None:
        return _tc

    conn_str = settings.APPINSIGHTS_CONNECTION_STRING
    if not conn_str or "InstrumentationKey=YOUR_KEY" in conn_str:
        return None  # App Insights not configured — skip silently

    try:
        from applicationinsights import TelemetryClient
        _tc = TelemetryClient()
        _tc.context.instrumentation_key = conn_str.split(";")[0].split("=", 1)[1]
        return _tc
    except Exception as e:
        print(f"[Telemetry] App Insights init failed: {e}")
        return None


# ── In-memory metrics store (for Streamlit dashboard) ────────────────────────
_metrics_history = []

def log_query_to_app_insights(state: Dict[str, Any]):
    """
    Log a completed query to Azure Application Insights as a custom event.
    Also appends to in-memory history for the Streamlit metrics panel.
    """
    tc = _get_tc()

    metrics = {
        "query_length":       len(state.get("query", "")),
        "query_type":         state.get("query_type", "unknown"),
        "confidence_score":   state.get("confidence_score", 0.0),
        "confidence_label":   state.get("confidence_label", "Unknown"),
        "latency_ms":         state.get("latency_ms", 0.0),
        "token_count":        state.get("token_count", 0),
        "chunks_retrieved":   len(state.get("retrieved_chunks", [])),
        "chunks_verified":    len(state.get("verified_chunks", [])),
        "citations_count":    len(state.get("citations", [])),
        "faithfulness":       state.get("eval_scores", {}).get("faithfulness", 0),
        "answer_relevancy":   state.get("eval_scores", {}).get("answer_relevancy", 0),
        "context_precision":  state.get("eval_scores", {}).get("context_precision", 0),
        "timestamp":          datetime.utcnow().isoformat(),
        "run_id":             state.get("run_id", ""),
        "router_reasoning":   state.get("router_reasoning", ""),
    }

    # Node-level latencies
    node_lats = state.get("node_latencies", {})
    metrics.update({f"latency_{k}_ms": v for k, v in node_lats.items()})

    # Send to App Insights
    if tc:
        try:
            tc.track_event("rag_query_completed", metrics)
            tc.flush()
        except Exception as e:
            print(f"[Telemetry] App Insights log failed: {e}")

    # Store in memory for the Streamlit dashboard
    _metrics_history.append(metrics)
    if len(_metrics_history) > 200:
        _metrics_history.pop(0)


def get_telemetry_history() -> list:
    """Return the in-memory metrics history for dashboard rendering."""
    return list(_metrics_history)


def get_telemetry_summary() -> Dict[str, Any]:
    """Compute aggregate stats from in-memory history."""
    if not _metrics_history:
        return {
            "total_queries":    0,
            "avg_latency_ms":   0,
            "avg_confidence":   0,
            "avg_faithfulness": 0,
            "high_conf_pct":    0,
            "low_conf_pct":     0,
        }

    n = len(_metrics_history)
    return {
        "total_queries":    n,
        "avg_latency_ms":   round(sum(m["latency_ms"] for m in _metrics_history) / n, 1),
        "avg_confidence":   round(sum(m["confidence_score"] for m in _metrics_history) / n, 3),
        "avg_faithfulness": round(sum(m["faithfulness"] for m in _metrics_history) / n, 3),
        "high_conf_pct":    round(sum(1 for m in _metrics_history if m["confidence_label"] == "High") / n * 100, 1),
        "low_conf_pct":     round(sum(1 for m in _metrics_history if m["confidence_label"] == "Low")  / n * 100, 1),
        "query_types":      {qt: sum(1 for m in _metrics_history if m["query_type"] == qt)
                             for qt in set(m["query_type"] for m in _metrics_history)},
    }
