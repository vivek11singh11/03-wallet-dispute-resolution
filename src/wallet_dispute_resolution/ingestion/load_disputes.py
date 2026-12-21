import json
from pathlib import Path
import httpx
import psycopg
import redis
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.db.schema import init_schema


CHARGEBACK_POLICIES = [
    {
        "policy_id": "POL-VISA-13.3",
        "reason_code": "VISA_13.3_DAMAGED_DEFECTIVE",
        "title": "Visa Reason Code 13.3 - Damaged or Defective Merchandise",
        "rule_text": "Cardholder is entitled to full chargeback if goods arrive physically damaged or defective, photographic/unboxing evidence is provided, and merchant refuses RMA replacement regardless of 'final sale' disclaimers.",
    },
    {
        "policy_id": "POL-VISA-10.4",
        "reason_code": "VISA_10.4_OTHER_FRAUD_CNP",
        "title": "Visa Reason Code 10.4 - Card-Absent Environment Fraud & Friendly Fraud",
        "rule_text": "If 3DS authentication succeeded, AVS matched, and receipt metadata shows visual tampering or device-ring linkage, deny chargeback as first-party misuse (friendly fraud) and place temporary hold.",
    },
    {
        "policy_id": "POL-MC-4853",
        "reason_code": "MC_4853_GOODS_NOT_PROVIDED",
        "title": "Mastercard 4853 - Goods or Services Not Provided / Cancelled Recurring",
        "rule_text": "Approve refund if customer provides timestamped cancellation chat logs prior to billing cycle and acoustic stress/transcript corroborates unrecognized renewal.",
    },
    {
        "policy_id": "POL-HITL-500",
        "reason_code": "INTERNAL_HITL_THRESHOLD",
        "title": "Internal Payout Governance - $500 HITL Escalation Gate",
        "rule_text": "Any automated ledger refund or credit exceeding $500.00 USD MUST pause for Human-in-the-Loop (HITL) senior analyst sign-off before funds settle.",
    },
]


def get_embedding(text: str) -> list[float]:
    model_name = settings.embedding_model.replace("ollama/", "")
    resp = httpx.post(
        f"{settings.ollama_api_base}/api/embeddings",
        json={"model": model_name, "prompt": text},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def seed_device_links(cur: psycopg.Cursor, cases: list[dict]) -> None:
    wallet_ids = [c["wallet_id"] for c in cases]
    if len(wallet_ids) >= 3:
        links = [
            (wallet_ids[1], wallet_ids[2], "DEV-RING-99X", 0.8500),
            (wallet_ids[2], wallet_ids[3], "DEV-RING-99X", 0.7200),
            (wallet_ids[1], wallet_ids[4], "DEV-RING-77B", 0.4500),
        ]
        for parent_w, linked_w, dev_id, weight in links:
            cur.execute(
                '''
                INSERT INTO device_links (parent_wallet_id, linked_wallet_id, shared_device_id, risk_weight)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (parent_wallet_id, linked_wallet_id) DO NOTHING
                ''',
                (parent_w, linked_w, dev_id, weight),
            )


def run_ingestion() -> dict:
    init_schema()
    manifest_path = Path("data/synthetic/dispute_manifest.json")
    cases = json.loads(manifest_path.read_text(encoding="utf-8"))

    qdrant = QdrantClient(url=settings.qdrant_url)
    if qdrant.collection_exists(settings.qdrant_collection):
        qdrant.delete_collection(settings.qdrant_collection)
    qdrant.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

    qdrant_points = []
    for idx, pol in enumerate(CHARGEBACK_POLICIES, start=1):
        vec = get_embedding(f"{pol['reason_code']} {pol['title']}: {pol['rule_text']}")
        qdrant_points.append(
            PointStruct(
                id=idx,
                vector=vec,
                payload={"doc_type": "policy", **pol},
            )
        )

    r_client = redis.from_url(settings.redis_url, decode_responses=True)
    r_client.delete(settings.redis_stream_key)

    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            for offset, c in enumerate(cases, start=100):
                receipt_ocr = "\n".join(c.get("receipt_lines", []))
                receipt_path = f"data/receipts/{c['dispute_id']}_receipt.png"
                audio_path = f"data/audio_notes/{c['dispute_id']}_voicenote.wav"

                cur.execute(
                    '''
                    INSERT INTO wallet_transactions (
                        tx_id, wallet_id, merchant_name, merchant_category, amount_usd,
                        device_fingerprint, ip_country, avs_match, three_ds_authenticated,
                        ieee_fraud_score, tx_timestamp, status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'DISPUTED')
                    ''',
                    (
                        c["tx_id"], c["wallet_id"], c["merchant_name"], c["merchant_category"],
                        c["amount_usd"], c["device_fingerprint"], c["ip_country"], c["avs_match"],
                        c["three_ds_authenticated"], c["ieee_fraud_score"], c["tx_timestamp"],
                    ),
                )

                combined_evidence = (
                    f"Dispute {c['dispute_id']} ({c['claim_reason_code']}): {c['claim_description']} | "
                    f"Receipt: {receipt_ocr} | Voice: {c['audio_transcript']} | Chat: {c['chat_log_excerpt']}"
                )
                emb = get_embedding(combined_evidence)
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"

                cur.execute(
                    '''
                    INSERT INTO dispute_cases (
                        dispute_id, tx_id, wallet_id, claim_reason_code, claim_description,
                        claimed_amount_usd, receipt_image_path, receipt_ocr_text,
                        audio_note_path, audio_transcript, acoustic_stress_score,
                        chat_log_excerpt, evidence_embedding, status, hitl_required
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, 'OPEN', %s)
                    ''',
                    (
                        c["dispute_id"], c["tx_id"], c["wallet_id"], c["claim_reason_code"],
                        c["claim_description"], c["claimed_amount_usd"], receipt_path, receipt_ocr,
                        audio_path, c["audio_transcript"], c["acoustic_stress_score"],
                        c["chat_log_excerpt"], vec_literal,
                        float(c["claimed_amount_usd"]) > settings.hitl_payout_threshold_usd,
                    ),
                )

                qdrant_points.append(
                    PointStruct(
                        id=offset,
                        vector=emb,
                        payload={
                            "doc_type": "dispute_case",
                            "dispute_id": c["dispute_id"],
                            "wallet_id": c["wallet_id"],
                            "reason_code": c["claim_reason_code"],
                            "amount_usd": c["claimed_amount_usd"],
                            "tampered": c.get("tampered", False),
                            "text": combined_evidence,
                        },
                    )
                )

                r_client.xadd(
                    settings.redis_stream_key,
                    {
                        "dispute_id": c["dispute_id"],
                        "tx_id": c["tx_id"],
                        "wallet_id": c["wallet_id"],
                        "amount_usd": str(c["claimed_amount_usd"]),
                        "reason_code": c["claim_reason_code"],
                    },
                )
                r_client.incr(f"ts:wallet:dispute_count:{c['wallet_id']}")

            seed_device_links(cur, cases)

    qdrant.upsert(collection_name=settings.qdrant_collection, points=qdrant_points)
    return {
        "cases_loaded": len(cases),
        "qdrant_points": len(qdrant_points),
        "redis_stream_len": r_client.xlen(settings.redis_stream_key),
    }


if __name__ == "__main__":
    print(run_ingestion())
