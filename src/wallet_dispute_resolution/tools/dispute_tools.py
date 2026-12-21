from datetime import datetime, timezone
import httpx
import psycopg
from psycopg.rows import dict_row
import redis
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.db.schema import query_device_ring_exposure

mcp = FastMCP("wallet-dispute-ledger-tools")


def _embed_query(text: str) -> list[float]:
    model_name = settings.embedding_model.replace("ollama/", "")
    resp = httpx.post(
        f"{settings.ollama_api_base}/api/embeddings",
        json={"model": model_name, "prompt": text},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


@mcp.tool()
def get_dispute_full_context(dispute_id: str) -> dict:
    '''Fetch joined dispute case, IEEE-CIS transaction telemetry, and Redis velocity counter.'''
    sql = '''
    SELECT
        dc.*,
        wt.merchant_name, wt.merchant_category, wt.amount_usd AS settled_amount_usd,
        wt.device_fingerprint, wt.ip_country, wt.avs_match,
        wt.three_ds_authenticated, wt.ieee_fraud_score, wt.status AS tx_status
    FROM dispute_cases dc
    JOIN wallet_transactions wt ON dc.tx_id = wt.tx_id
    WHERE dc.dispute_id = %s
    '''
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (dispute_id,))
            row = cur.fetchone()
            if not row:
                return {"error": f"Dispute {dispute_id} not found"}

    row.pop("evidence_embedding", None)
    for k, v in list(row.items()):
        if isinstance(v, datetime):
            row[k] = v.isoformat()
        elif hasattr(v, "__float__"):
            row[k] = float(v)

    r_client = redis.from_url(settings.redis_url, decode_responses=True)
    velocity = r_client.get(f"ts:wallet:dispute_count:{row['wallet_id']}") or "0"
    row["redis_wallet_dispute_velocity"] = int(velocity)
    row["device_ring_exposure"] = [
        {k: float(v) if hasattr(v, "__float__") and not isinstance(v, int) else v for k, v in item.items()}
        for item in query_device_ring_exposure(row["wallet_id"])
    ]
    return row


@mcp.tool()
def search_chargeback_policies(query: str, limit: int = 3) -> list[dict]:
    '''Semantic search over Visa/Mastercard chargeback rules and internal HITL policies in Qdrant.'''
    vec = _embed_query(query)
    qdrant = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    hits = qdrant.query_points(
        collection_name=settings.qdrant_collection,
        query=vec,
        query_filter=Filter(
            must=[FieldCondition(key="doc_type", match=MatchValue(value="policy"))]
        ),
        limit=limit,
    ).points
    return [
        {"score": round(h.score, 4), **(h.payload or {})}
        for h in hits
    ]


@mcp.tool()
def execute_ledger_action(
    dispute_id: str,
    action_type: str,
    amount_usd: float,
    actor: str,
    notes: str,
    hitl_approved: bool = False,
) -> dict:
    '''Execute REFUND, PLACE_HOLD, or DENY_CLAIM on the wallet ledger with $500 HITL enforcement.'''
    action_type = action_type.upper()
    if action_type == "REFUND" and amount_usd > settings.hitl_payout_threshold_usd and not hitl_approved:
        with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE dispute_cases SET status = 'PENDING_HITL', hitl_required = TRUE WHERE dispute_id = %s",
                    (dispute_id,),
                )
        return {
            "executed": False,
            "status": "PENDING_HITL",
            "reason": f"Refund of ${amount_usd:.2f} exceeds ${settings.hitl_payout_threshold_usd:.2f} HITL threshold.",
        }

    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT tx_id FROM dispute_cases WHERE dispute_id = %s", (dispute_id,))
            row = cur.fetchone()
            if not row:
                return {"executed": False, "error": f"Dispute {dispute_id} not found"}
            tx_id = row["tx_id"]

            cur.execute(
                '''
                INSERT INTO ledger_actions (dispute_id, tx_id, action_type, amount_usd, actor, notes)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING action_id
                ''',
                (dispute_id, tx_id, action_type, amount_usd, actor, notes),
            )
            action_id = cur.fetchone()["action_id"]

            new_tx_status = "REFUNDED" if action_type == "REFUND" else ("HELD" if action_type == "PLACE_HOLD" else "SETTLED")
            new_dispute_status = "RESOLVED_REFUNDED" if action_type == "REFUND" else ("ON_HOLD" if action_type == "PLACE_HOLD" else "RESOLVED_DENIED")

            cur.execute("UPDATE wallet_transactions SET status = %s WHERE tx_id = %s", (new_tx_status, tx_id))
            cur.execute(
                '''
                UPDATE dispute_cases
                SET status = %s,
                    triage_verdict = %s,
                    hitl_approved_by = CASE WHEN %s THEN %s ELSE hitl_approved_by END,
                    resolution_memo = %s
                WHERE dispute_id = %s
                ''',
                (new_dispute_status, action_type, hitl_approved, actor, notes, dispute_id),
            )

    return {
        "executed": True,
        "action_id": action_id,
        "dispute_id": dispute_id,
        "tx_id": tx_id,
        "action_type": action_type,
        "amount_usd": amount_usd,
        "new_dispute_status": new_dispute_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    mcp.run()
