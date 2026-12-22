from typing import Any, Literal, TypedDict
from common.telemetry import init_telemetry
from wallet_dispute_resolution.config import settings

# CRITICAL GUARDRAIL: Initialize telemetry BEFORE importing litellm
init_telemetry(settings.project_name)

import json
import litellm
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from wallet_dispute_resolution.tools.dispute_tools import (
    execute_ledger_action,
    get_dispute_full_context,
    search_chargeback_policies,
)


class TriageDecisionSchema(BaseModel):
    recommended_action: Literal["REFUND", "PLACE_HOLD", "DENY_CLAIM"]
    confidence: float = Field(ge=0.0, le=1.0)
    fraud_signals_detected: list[str]
    policy_citation: str
    rationale: str


class DisputeState(TypedDict, total=False):
    dispute_id: str
    model_name: str
    context: dict[str, Any]
    policies: list[dict[str, Any]]
    recommended_action: str
    confidence: float
    fraud_signals: list[str]
    policy_citation: str
    rationale: str
    requires_hitl: bool
    hitl_approved: bool
    hitl_reviewer: str
    execution_result: dict[str, Any]


def gather_evidence_node(state: DisputeState) -> dict[str, Any]:
    dispute_id = state["dispute_id"]
    ctx = get_dispute_full_context(dispute_id)
    if "error" in ctx:
        raise ValueError(ctx["error"])

    query = (
        f"{ctx['claim_reason_code']} {ctx['claim_description']} "
        f"3DS={ctx['three_ds_authenticated']} AVS={ctx['avs_match']}"
    )
    policies = search_chargeback_policies(query=query, limit=3)
    return {"context": ctx, "policies": policies}


def multimodal_adjudicate_node(state: DisputeState) -> dict[str, Any]:
    ctx = state["context"]
    policies = state["policies"]
    model = state.get("model_name") or settings.default_model

    policy_summary = "\n".join(
        f"- [{p.get('policy_id')}] {p.get('title')}: {p.get('rule_text')}"
        for p in policies
    )

    ring_count = len(ctx.get("device_ring_exposure", []))
    prompt = f'''You are a Senior Payment Dispute & Chargeback Adjudicator.
Analyze all structured ledger data, OCR receipt text, acoustic stress score, voice transcript, chat logs, and device-ring telemetry to decide on the dispute.

DISPUTE CASE:
- Dispute ID: {ctx['dispute_id']} | Claimed Amount: ${ctx['claimed_amount_usd']:.2f}
- Reason Code: {ctx['claim_reason_code']}
- Claim Description: {ctx['claim_description']}
- Merchant: {ctx['merchant_name']} ({ctx['merchant_category']})
- IEEE Fraud Score: {ctx['ieee_fraud_score']} | 3DS Auth: {ctx['three_ds_authenticated']} | AVS Match: {ctx['avs_match']}
- Redis Wallet Dispute Velocity: {ctx['redis_wallet_dispute_velocity']}
- Connected Device Ring Hops: {ring_count} ({json.dumps(ctx.get('device_ring_exposure', []))})

MULTIMODAL EVIDENCE:
- Receipt OCR Text:\n{ctx['receipt_ocr_text']}
- Customer Voice Transcript (Acoustic Stress={ctx['acoustic_stress_score']}): "{ctx['audio_transcript']}"
- Support Chat Log:\n{ctx['chat_log_excerpt']}

APPLICABLE CHARGEBACK POLICIES:
{policy_summary}

DECISION RULES:
1. Choose REFUND if valid defect/non-delivery evidence matches scheme rules and no tampering or device-ring fraud is present.
2. Choose PLACE_HOLD if connected device-ring exposure exists or high velocity warrants temporary account freeze pending investigation.
3. Choose DENY_CLAIM if 3DS/AVS succeeded AND receipt/metadata indicates visual tampering or first-party friendly fraud.

Respond ONLY with valid JSON matching these keys:
{{
  "recommended_action": "REFUND" | "PLACE_HOLD" | "DENY_CLAIM",
  "confidence": 0.0 to 1.0,
  "fraud_signals_detected": ["signal1", "signal2"],
  "policy_citation": "POL-...",
  "rationale": "concise 2-sentence explanation citing multimodal evidence"
}}
'''

    resp = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        api_base=settings.ollama_api_base,
        format="json",
        temperature=0.1,
        timeout=900,
    )
    raw = resp.choices[0].message.content.strip()
    parsed = TriageDecisionSchema.model_validate_json(raw)

    claimed = float(ctx["claimed_amount_usd"])
    requires_hitl = (
        parsed.recommended_action == "REFUND"
        and claimed > settings.hitl_payout_threshold_usd
    )

    return {
        "recommended_action": parsed.recommended_action,
        "confidence": parsed.confidence,
        "fraud_signals": parsed.fraud_signals_detected,
        "policy_citation": parsed.policy_citation,
        "rationale": parsed.rationale,
        "requires_hitl": requires_hitl,
        "hitl_approved": not requires_hitl,
        "hitl_reviewer": "AUTO_POLICY_ENGINE" if not requires_hitl else "",
    }


def route_after_adjudication(state: DisputeState) -> Literal["hitl_gate", "execute_settlement"]:
    if state.get("requires_hitl") and not state.get("hitl_approved"):
        return "hitl_gate"
    return "execute_settlement"


def hitl_gate_node(state: DisputeState) -> dict[str, Any]:
    '''Marks dispute as PENDING_HITL in Postgres before graph interrupts for human sign-off.'''
    ctx = state["context"]
    res = execute_ledger_action(
        dispute_id=state["dispute_id"],
        action_type=state["recommended_action"],
        amount_usd=float(ctx["claimed_amount_usd"]),
        actor="LANGGRAPH_HITL_GATE",
        notes=f"Paused for HITL approval: {state['rationale']}",
        hitl_approved=False,
    )
    return {"execution_result": res}


def execute_settlement_node(state: DisputeState) -> dict[str, Any]:
    ctx = state["context"]
    reviewer = state.get("hitl_reviewer") or "AUTO_POLICY_ENGINE"
    res = execute_ledger_action(
        dispute_id=state["dispute_id"],
        action_type=state["recommended_action"],
        amount_usd=float(ctx["claimed_amount_usd"]),
        actor=reviewer,
        notes=f"[{state.get('policy_citation')}] {state.get('rationale')}",
        hitl_approved=bool(state.get("hitl_approved", False)),
    )
    return {"execution_result": res}


def build_graph(checkpointer: PostgresSaver):
    builder = StateGraph(DisputeState)
    builder.add_node("gather_evidence", gather_evidence_node)
    builder.add_node("multimodal_adjudicate", multimodal_adjudicate_node)
    builder.add_node("hitl_gate", hitl_gate_node)
    builder.add_node("execute_settlement", execute_settlement_node)

    builder.add_edge(START, "gather_evidence")
    builder.add_edge("gather_evidence", "multimodal_adjudicate")
    builder.add_conditional_edges(
        "multimodal_adjudicate",
        route_after_adjudication,
        {"hitl_gate": "hitl_gate", "execute_settlement": "execute_settlement"},
    )
    builder.add_edge("hitl_gate", "execute_settlement")
    builder.add_edge("execute_settlement", END)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["execute_settlement"],
    )


def run_dispute_triage(
    dispute_id: str,
    model_name: str | None = None,
    thread_id: str | None = None,
) -> dict[str, Any]:
    tid = thread_id or f"thread-{dispute_id}"
    config = {"configurable": {"thread_id": tid}}
    with PostgresSaver.from_conn_string(settings.postgres_dsn) as checkpointer:
        checkpointer.setup()
        graph = build_graph(checkpointer)
        initial_state: DisputeState = {
            "dispute_id": dispute_id,
            "model_name": model_name or settings.default_model,
        }
        result = graph.invoke(initial_state, config=config)
        snapshot = graph.get_state(config)
        result["next_nodes"] = list(snapshot.next)
        result["thread_id"] = tid
        return result


def resume_hitl_decision(
    dispute_id: str,
    approved: bool,
    reviewer: str = "SENIOR_ANALYST_01",
    thread_id: str | None = None,
) -> dict[str, Any]:
    tid = thread_id or f"thread-{dispute_id}"
    config = {"configurable": {"thread_id": tid}}
    with PostgresSaver.from_conn_string(settings.postgres_dsn) as checkpointer:
        graph = build_graph(checkpointer)
        snapshot = graph.get_state(config)
        current_values = snapshot.values
        updates: dict[str, Any] = {
            "hitl_approved": approved,
            "hitl_reviewer": reviewer,
        }
        if not approved:
            updates["recommended_action"] = "DENY_CLAIM"
            updates["rationale"] = f"HITL Reviewer ({reviewer}) rejected payout: {current_values.get('rationale', '')}"
        graph.update_state(config, updates)
        result = graph.invoke(None, config=config)
        result["next_nodes"] = list(graph.get_state(config).next)
        return result


if __name__ == "__main__":
    out = run_dispute_triage("DSP-2026-001")
    print(json.dumps({
        "dispute_id": out["dispute_id"],
        "recommended_action": out["recommended_action"],
        "requires_hitl": out["requires_hitl"],
        "next_nodes": out["next_nodes"],
        "execution_result": out.get("execution_result"),
    }, indent=2))
