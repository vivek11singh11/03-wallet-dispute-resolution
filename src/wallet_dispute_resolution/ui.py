import json
from pathlib import Path
import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    page_title="Chargeback Operations Command Center",
    page_icon="???",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1rem; }
    div[data-testid="stMetric"] {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        padding: 12px 16px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

def load_all_cases() -> list[dict]:
    sql = '''
    SELECT dc.dispute_id, dc.tx_id, dc.wallet_id, dc.claim_reason_code,
           dc.claimed_amount_usd::float, dc.acoustic_stress_score::float,
           dc.status, dc.triage_verdict, dc.hitl_required, dc.hitl_approved_by,
           dc.resolution_memo, wt.merchant_name, wt.ieee_fraud_score::float,
           wt.status AS tx_status
    FROM dispute_cases dc
    JOIN wallet_transactions wt ON dc.tx_id = wt.tx_id
    ORDER BY dc.dispute_id ASC
    '''
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return list(cur.fetchall())

def load_ledger_actions() -> list[dict]:
    sql = '''
    SELECT action_id, dispute_id, tx_id, action_type, amount_usd::float,
           actor, notes, created_at
    FROM ledger_actions
    ORDER BY action_id DESC
    '''
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return list(cur.fetchall())

def stream_via_fastapi(dispute_id: str, model_name: str) -> tuple[list[dict], dict | None]:
    events: list[dict] = []
    final_payload: dict | None = None
    url = f"http://127.0.0{dispute_id}/stream"
    with httpx.stream("GET", url, params={"model": model_name}, timeout=920.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line.startswith("data: "):
                data = json.loads(line[6:])
                events.append(data)
                if data.get("stage") in {"COMPLETED", "PAUSED_HITL", "ERROR"}:
                    final_payload = data
    return events, final_payload

with st.sidebar:
    st.title("??? Ops Control Plane")
    selected_model = st.selectbox(
        "Adjudication LLM",
        [settings.default_model, settings.reasoning_benchmark_model],
        index=0,
        help="qwen2.5:3b (~30s fast edge) vs qwen3:8b (~7m deep reasoning)",
    )
    use_sse = st.toggle("Stream via FastAPI SSE (:8003)", value=True)
    reviewer_name = st.text_input("Senior Analyst ID", value="LEAD_ANALYST_SINGH")

    if st.button("?? Reset & Re-Seed All 5 Cases", use_container_width=True):
        with st.spinner("Re-seeding Postgres, pgvector, Qdrant & Redis..."):
            stats = run_ingestion()
        st.session_state.clear()
        st.success(f"Seeded {stats['cases_loaded']} cases | Qdrant: {stats['qdrant_points']} pts")
        st.rerun()

    st.divider()
    r_client = redis.from_url(settings.redis_url, decode_responses=True)
    st.caption(f"Redis Stream (`{settings.redis_stream_key}`): **{r_client.xlen(settings.redis_stream_key)}** events")
    st.caption(f"HITL Escalation Gate: **>${settings.hitl_payout_threshold_usd:.2f}**")
    st.markdown("?? [Open Arize Phoenix Traces](http://localhost:6006)")
    st.markdown("? [Open FastAPI Swagger Docs](http://127.0.0)")

st.title("?? Digital Wallet Chargeback & Multi-Modal Dispute Command Center")

cases = load_all_cases()
if not cases:
    st.warning("No dispute cases loaded. Click 'Reset & Re-Seed All 5 Cases' in the sidebar.")
    st.stop()

df_cases = pd.DataFrame(cases)
total_exposure = df_cases["claimed_amount_usd"].sum()
pending_hitl = int((df_cases["status"] == "PENDING_HITL").sum())
resolved_cnt = int(df_cases["status"].str.startswith("RESOLVED").sum() + (df_cases["status"] == "ON_HOLD").sum())
avg_stress = df_cases["acoustic_stress_score"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active Disputes", len(df_cases))
k2.metric("Total Disputed Exposure", f"${total_exposure:,.2f}")
k3.metric("Pending HITL Queue", pending_hitl)
k4.metric("Adjudicated / Held", f"{resolved_cnt} / {len(df_cases)}")
k5.metric("Avg Acoustic Stress", f"{avg_stress:.2f}")

tab_ops, tab_bench, tab_audit = st.tabs([
    "?? Dispute Triage & HITL Workbench",
    "?? Model Benchmark & DeepEval Analytics",
    "?? Immutable Ledger Audit Log",
])

with tab_ops:
    st.subheader("Portfolio Queue")
    st.dataframe(
        df_cases[[
            "dispute_id", "merchant_name", "claim_reason_code", "claimed_amount_usd",
            "ieee_fraud_score", "acoustic_stress_score", "status", "triage_verdict", "hitl_approved_by"
        ]],
        use_container_width=True,
        hide_index=True,
    )

    case_map = {
        f"{r['dispute_id']} ? {r['merchant_name']} (${r['claimed_amount_usd']:,.2f}) [{r['status']}]": r["dispute_id"]
        for r in cases
    }
    selected_label = st.selectbox("Inspect & Adjudicate Case", list(case_map.keys()))
    dispute_id = case_map[selected_label]
    ctx = get_dispute_full_context(dispute_id)

    left_col, right_col = st.columns([1.15, 1.0])

    with left_col:
        st.markdown("#### ?? Multi-Modal Evidence & Risk Signals")
        ev_rcpt, ev_aud, ev_chat, ev_ring, ev_radar = st.tabs([
            "Receipt + OCR", "Voice + Stress", "Support Chat", "Device Ring CTE", "Risk Radar"
        ])
        with ev_rcpt:
            img_p = Path(ctx["receipt_image_path"])
            if img_p.exists():
                st.image(str(img_p), caption=img_p.name, use_container_width=True)
            st.code(ctx["receipt_ocr_text"], language="text")
        with ev_aud:
            aud_p = Path(ctx["audio_note_path"])
            if aud_p.exists():
                st.audio(str(aud_p))
            st.info(f"**Transcript:** {ctx['audio_transcript']}")
            st.progress(min(float(ctx["acoustic_stress_score"]), 1.0), text=f"Acoustic Stress Score: {ctx['acoustic_stress_score']:.2f}")
        with ev_chat:
            st.text_area("Customer & Merchant Chat Log", ctx["chat_log_excerpt"], height=160, disabled=True)
        with ev_ring:
            ring_rows = ctx.get("device_ring_exposure", [])
            if ring_rows:
                st.warning(f"Detected {len(ring_rows)} multi-hop connected wallet(s) via Recursive CTE!")
                st.dataframe(pd.DataFrame(ring_rows), use_container_width=True, hide_index=True)
            else:
                st.success("Zero connected device-ring hops detected.")
        with ev_radar:
            ring_risk = max([r["cumulative_risk"] for r in ctx.get("device_ring_exposure", [])], default=0.0)
            vel_norm = min(ctx["redis_wallet_dispute_velocity"] / 5.0, 1.0)
            auth_risk = 0.0 if (ctx["three_ds_authenticated"] and ctx["avs_match"]) else 0.85
            fig_radar = go.Figure(data=go.Scatterpolar(
                r=[ctx["ieee_fraud_score"], ctx["acoustic_stress_score"], ring_risk, vel_norm, auth_risk],
                theta=["IEEE Fraud", "Acoustic Stress", "Device Ring Risk", "Redis Velocity", "Auth Weakness"],
                fill="toself",
                line_color="#38bdf8",
            ))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=320, margin=dict(t=25, b=25))
            st.plotly_chart(fig_radar, use_container_width=True)

    with right_col:
        st.markdown("#### ?? LangGraph Multi-Modal Adjudication & HITL Gate")
        if st.button("?? Execute Live Triage Pipeline", type="primary", use_container_width=True):
            with st.status(f"Running LangGraph on {dispute_id} via {selected_model}...", expanded=True) as status_box:
                if use_sse:
                    try:
                        events, final_out = stream_via_fastapi(dispute_id, selected_model)
                        for ev in events:
                            st.write(f"SSE Event: `{ev.get('stage')}`")
                        if final_out and final_out.get("stage") != "ERROR":
                            st.session_state[f"res_{dispute_id}"] = final_out
                            status_box.update(label="SSE Triage Complete!", state="complete")
                        else:
                            raise RuntimeError(final_out.get("detail", "SSE stream error") if final_out else "No SSE payload")
                    except Exception as sse_err:
                        st.warning(f"FastAPI SSE unavailable ({sse_err}); running direct LangGraph fallback...")
                        direct_out = run_dispute_triage(dispute_id, model_name=selected_model)
                        st.session_state[f"res_{dispute_id}"] = direct_out
                        status_box.update(label="Direct LangGraph Triage Complete!", state="complete")
                else:
                    direct_out = run_dispute_triage(dispute_id, model_name=selected_model)
                    st.session_state[f"res_{dispute_id}"] = direct_out
                    status_box.update(label="LangGraph Triage Complete!", state="complete")
            st.rerun()

        res = st.session_state.get(f"res_{dispute_id}")
        if res:
            c_act, c_conf, c_pol = st.columns(3)
            c_act.metric("Verdict", res.get("recommended_action", "N/A"))
            c_conf.metric("Confidence", f"{float(res.get('confidence', 0.0)):.2f}")
            c_pol.metric("Policy", res.get("policy_citation", "N/A"))
            st.write(f"**Rationale:** {res.get('rationale', '')}")
            if res.get("fraud_signals"):
                st.warning("**Fraud Signals:** " + ", ".join(res["fraud_signals"]))

        if ctx["status"] == "PENDING_HITL":
            st.error(f"?? **HITL GATE ACTIVE:** Refund of **${ctx['claimed_amount_usd']:,.2f}** exceeds the **${settings.hitl_payout_threshold_usd:,.2f}** autonomous limit.")
            h1, h2 = st.columns(2)
            if h1.button("? Approve & Settle Refund", type="primary", use_container_width=True):
                resume_hitl_decision(dispute_id, approved=True, reviewer=reviewer_name)
                st.rerun()
            if h2.button("? Reject & Deny Claim", use_container_width=True):
                resume_hitl_decision(dispute_id, approved=False, reviewer=reviewer_name)
                st.rerun()
        elif ctx.get("resolution_memo"):
            st.success(f"**Final Settlement Memo (`{ctx.get('hitl_approved_by') or 'AUTO'}`):** {ctx['resolution_memo']}")

with tab_bench:
    st.subheader("Layer 7 Benchmark: `ollama/qwen2.5:3b` vs `ollama/qwen3:8b`")
    bench_path = Path("docs/benchmark_report.json")
    if not bench_path.exists():
        st.info("Run `uv run python -m wallet_dispute_resolution.evals.run_evals` to generate `docs/benchmark_report.json`.")
    else:
        report = json.loads(bench_path.read_text(encoding="utf-8"))
        agg_rows = []
        for m_name, metrics in report["aggregate"].items():
            agg_rows.append({"Model": m_name, **metrics})
        df_agg = pd.DataFrame(agg_rows)

        b_left, b_right = st.columns(2)
        with b_left:
            fig_acc = px.bar(
                df_agg.melt(id_vars="Model", value_vars=["accuracy", "avg_faithfulness"]),
                x="Model", y="value", color="variable", barmode="group",
                title="Decision Accuracy vs. DeepEval Faithfulness",
                range_y=[0, 1],
            )
            st.plotly_chart(fig_acc, use_container_width=True)
        with b_right:
            fig_lat = px.bar(
                df_agg, x="Model", y="avg_latency_sec", color="Model",
                title="Average Adjudication Latency (Seconds)",
            )
            st.plotly_chart(fig_lat, use_container_width=True)

        st.markdown("#### Case-by-Case Breakdown")
        detail_rows = []
        for m_name, items in report["details"].items():
            for item in items:
                detail_rows.append({"model": m_name, **item})
        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)

with tab_audit:
    st.subheader("PostgreSQL Immutable Ledger Actions (`ledger_actions`)")
    actions = load_ledger_actions()
    if actions:
        st.dataframe(pd.DataFrame(actions), use_container_width=True, hide_index=True)
    else:
        st.info("No ledger actions recorded yet. Run triage on a dispute case to generate audit records.")
