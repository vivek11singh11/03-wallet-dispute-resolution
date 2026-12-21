import json
from pathlib import Path
import psycopg
from psycopg.rows import dict_row
import redis
import streamlit as st

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.graph.triage_graph import (
    resume_hitl_decision,
    run_dispute_triage,
)
from wallet_dispute_resolution.ingestion.load_disputes import run_ingestion
from wallet_dispute_resolution.tools.dispute_tools import get_dispute_full_context

st.set_page_config(
    page_title="Wallet Dispute & Chargeback Workbench",
    page_icon="??",
    layout="wide",
)

st.title("?? Multi-Modal Digital Wallet Dispute & Chargeback Resolution")
st.caption("PostgreSQL + pgvector | Qdrant Policy RAG | Redis Streams | FastMCP | LangGraph HITL | Arize Phoenix")

with st.sidebar:
    st.header("?? Controls & Telemetry")
    selected_model = st.selectbox(
        "Adjudication Model",
        [settings.default_model, settings.reasoning_benchmark_model],
        index=0,
    )
    reviewer_name = st.text_input("HITL Analyst ID", value="LEAD_ANALYST_SINGH")
    if st.button("?? Reset & Re-Ingest Synthetic Cases", use_container_width=True):
        with st.spinner("Seeding Postgres, Qdrant & Redis..."):
            stats = run_ingestion()
        st.success(f"Loaded {stats['cases_loaded']} cases | Qdrant: {stats['qdrant_points']} pts")

    st.divider()
    r_client = redis.from_url(settings.redis_url, decode_responses=True)
    st.metric("Redis Stream Events", r_client.xlen(settings.redis_stream_key))
    st.markdown(f"- **HITL Gate:** `>${settings.hitl_payout_threshold_usd:.2f}`")
    st.markdown("- **Phoenix UI:** [http://localhost:6006](http://localhost:6006)")

with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
    with conn.cursor() as cur:
        cur.execute("SELECT dispute_id, status, claimed_amount_usd::float, triage_verdict FROM dispute_cases ORDER BY dispute_id")
        cases = list(cur.fetchall())

if not cases:
    st.warning("No dispute cases found. Click 'Reset & Re-Ingest Synthetic Cases' in the sidebar.")
    st.stop()

case_options = {
    f"{c['dispute_id']} | ${c['claimed_amount_usd']:.2f} | [{c['status']}]": c["dispute_id"]
    for c in cases
}
selected_label = st.selectbox("Select Dispute Case", list(case_options.keys()))
dispute_id = case_options[selected_label]
ctx = get_dispute_full_context(dispute_id)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Claimed Amount", f"${ctx['claimed_amount_usd']:.2f}")
m2.metric("IEEE Fraud Score", f"{ctx['ieee_fraud_score']:.3f}")
m3.metric("Acoustic Stress", f"{ctx['acoustic_stress_score']:.2f}")
m4.metric("Redis Velocity", ctx["redis_wallet_dispute_velocity"])
m5.metric("Status", ctx["status"])

col_left, col_right = st.columns([1.1, 1])

with col_left:
    st.subheader("?? Multi-Modal Evidence")
    tab_rcpt, tab_audio, tab_chat, tab_ring = st.tabs([
        "Receipt Image & OCR", "Voice Note & Stress", "Support Chat", "Device Ring CTE"
    ])
    with tab_rcpt:
        img_path = Path(ctx["receipt_image_path"])
        if img_path.exists():
            st.image(str(img_path), caption=img_path.name, use_container_width=True)
        st.code(ctx["receipt_ocr_text"], language="text")
    with tab_audio:
        aud_path = Path(ctx["audio_note_path"])
        if aud_path.exists():
            st.audio(str(aud_path))
        st.info(f"**Transcript:** {ctx['audio_transcript']}")
    with tab_chat:
        st.text_area("Chat Transcript", ctx["chat_log_excerpt"], height=160, disabled=True)
    with tab_ring:
        ring = ctx.get("device_ring_exposure", [])
        if ring:
            st.dataframe(ring, use_container_width=True)
        else:
            st.success("No multi-hop shared device rings detected for this wallet.")

with col_right:
    st.subheader("?? LangGraph Adjudication & HITL Gate")
    if st.button("?? Run Multi-Modal Triage Agent", type="primary", use_container_width=True):
        with st.spinner(f"Running LangGraph triage with {selected_model}..."):
            res = run_dispute_triage(dispute_id, model_name=selected_model)
        st.session_state[f"triage_{dispute_id}"] = res
        st.rerun()

    triage_out = st.session_state.get(f"triage_{dispute_id}")
    if triage_out:
        st.markdown(f"**Recommended Action:** `{triage_out['recommended_action']}` (Confidence: `{triage_out['confidence']:.2f}`)")
        st.markdown(f"**Policy Citation:** `{triage_out['policy_citation']}`")
        st.write(f"**Rationale:** {triage_out['rationale']}")
        if triage_out.get("fraud_signals"):
            st.warning("Fraud Signals: " + ", ".join(triage_out["fraud_signals"]))

    if ctx["status"] == "PENDING_HITL":
        st.error(f"?? Payout of ${ctx['claimed_amount_usd']:.2f} exceeds ${settings.hitl_payout_threshold_usd:.2f} HITL threshold. Senior Analyst sign-off required.")
        b1, b2 = st.columns(2)
        if b1.button("? Approve Refund Settlement", use_container_width=True):
            resume_hitl_decision(dispute_id, approved=True, reviewer=reviewer_name)
            st.rerun()
        if b2.button("?? Reject & Deny Claim", use_container_width=True):
            resume_hitl_decision(dispute_id, approved=False, reviewer=reviewer_name)
            st.rerun()
    elif ctx.get("resolution_memo"):
        st.success(f"**Resolution Memo ({ctx.get('hitl_approved_by') or 'AUTO'}):** {ctx['resolution_memo']}")
