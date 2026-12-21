import asyncio
import json
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.graph.triage_graph import (
    resume_hitl_decision,
    run_dispute_triage,
)

app = FastAPI(title="Wallet Dispute & Chargeback Resolution API", version="0.1.0")


class HitlRequest(BaseModel):
    approved: bool
    reviewer: str = "SENIOR_ANALYST_SINGH"


@app.get("/api/disputes")
def list_disputes() -> list[dict]:
    sql = '''
    SELECT dc.dispute_id, dc.tx_id, dc.wallet_id, dc.claim_reason_code,
           dc.claimed_amount_usd::float, dc.acoustic_stress_score::float,
           dc.status, dc.triage_verdict, dc.hitl_required, dc.hitl_approved_by,
           dc.resolution_memo, wt.merchant_name, wt.ieee_fraud_score::float
    FROM dispute_cases dc
    JOIN wallet_transactions wt ON dc.tx_id = wt.tx_id
    ORDER BY dc.dispute_id ASC
    '''
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            return list(cur.fetchall())


@app.get("/api/disputes/{dispute_id}/stream")
async def stream_dispute_triage(dispute_id: str, model: str | None = None):
    async def event_generator() -> AsyncGenerator[str, None]:
        yield f"data: {json.dumps({'stage': 'STARTED', 'dispute_id': dispute_id})}

"
        await asyncio.sleep(0.05)
        try:
            result = await asyncio.to_thread(run_dispute_triage, dispute_id, model)
            payload = {
                "stage": "COMPLETED" if not result.get("next_nodes") else "PAUSED_HITL",
                "dispute_id": dispute_id,
                "recommended_action": result.get("recommended_action"),
                "confidence": result.get("confidence"),
                "fraud_signals": result.get("fraud_signals", []),
                "policy_citation": result.get("policy_citation"),
                "rationale": result.get("rationale"),
                "requires_hitl": result.get("requires_hitl", False),
                "next_nodes": result.get("next_nodes", []),
                "execution_result": result.get("execution_result"),
            }
            yield f"data: {json.dumps(payload)}

"
        except Exception as exc:
            yield f"data: {json.dumps({'stage': 'ERROR', 'detail': str(exc)})}

"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/disputes/{dispute_id}/hitl")
def submit_hitl(dispute_id: str, body: HitlRequest) -> dict:
    try:
        res = resume_hitl_decision(
            dispute_id=dispute_id,
            approved=body.approved,
            reviewer=body.reviewer,
        )
        return {
            "dispute_id": dispute_id,
            "approved": body.approved,
            "execution_result": res.get("execution_result"),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
