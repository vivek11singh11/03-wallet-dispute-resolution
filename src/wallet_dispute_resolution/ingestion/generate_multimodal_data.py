import json
import math
import struct
import wave
from pathlib import Path
import httpx
import psycopg
import redis
from PIL import Image, ImageDraw
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.common.telemetry import init_telemetry
init_telemetry("03-wallet-dispute-resolution")

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.db.schema import init_schema

RECEIPTS_DIR = Path("data/receipts")
AUDIO_DIR = Path("data/audio_notes")
SYNTH_DIR = Path("data/synthetic")


def get_ollama_embedding(text: str) -> list[float]:
    model_name = settings.embedding_model.replace("ollama/", "")
    resp = httpx.post(
        f"{settings.ollama_api_base}/api/embeddings",
        json={"model": model_name, "prompt": text},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def render_receipt_png(path: Path, lines: list[str], tampered_flag: bool = False) -> None:
    img = Image.new("RGB", (620, 440), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 604, 424], outline=(30, 41, 59), width=2)
    y = 32
    for idx, line in enumerate(lines):
        color = (185, 28, 28) if (tampered_flag and "ALTERED" in line) else (15, 23, 42)
        draw.text((34, y), line, fill=color)
        y += 32
    img.save(path)


def render_synthetic_wav(path: Path, freq_hz: float = 440.0, duration_sec: float = 1.2) -> None:
    sample_rate = 16000
    n_samples = int(sample_rate * duration_sec)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


CASES = [
    {
        "tx_id": "TX-IEEE-9001",
        "wallet_id": "WLT-1001",
        "merchant_name": "Apex Electronics Hub",
        "merchant_category": "5732_ELECTRONICS",
        "amount_usd": 1249.00,
        "device_fingerprint": "DEV-FP-88A1",
        "ip_country": "US",
        "avs_match": True,
        "three_ds_authenticated": True,
        "ieee_fraud_score": 0.1420,
        "tx_timestamp": "2026-12-18T14:22:10Z",
        "dispute_id": "DSP-2026-001",
        "claim_reason_code": "VISA_13.3_DAMAGED_DEFECTIVE",
        "claim_description": "Customer received cracked OLED monitor; merchant refused RMA return despite warranty.",
        "claimed_amount_usd": 1249.00,
        "receipt_lines": [
            "APEX ELECTRONICS HUB - ORDER #AE-77412",
            "DATE: 2026-12-18 14:22 UTC | WALLET: WLT-1001",
            "ITEM: 34-INCH ULTRAWIDE OLED MONITOR",
            "SUBTOTAL: $1,150.00 | TAX: $99.00 | TOTAL: $1,249.00",
            "RETURN POLICY: 30-DAY DEFECTIVE REPLACEMENT",
            "AUTH CODE: 882910 | 3DS VERIFIED",
        ],
        "tampered": False,
        "audio_transcript": "I opened the box five minutes after delivery and the panel is shattered inside. Support hung up on me twice.",
        "acoustic_stress_score": 0.8100,
        "chat_log_excerpt": "[14:55] User uploaded unboxing photo showing cracked LCD.\n[15:02] Merchant bot: All clearance sales final.",
    },
    {
        "tx_id": "TX-IEEE-9002",
        "wallet_id": "WLT-2044",
        "merchant_name": "Veloce Luxury Watches",
        "merchant_category": "5944_JEWELRY",
        "amount_usd": 2850.00,
        "device_fingerprint": "DEV-RING-99X",
        "ip_country": "GB",
        "avs_match": False,
        "three_ds_authenticated": False,
        "ieee_fraud_score": 0.8940,
        "tx_timestamp": "2026-12-18T19:05:44Z",
        "dispute_id": "DSP-2026-002",
        "claim_reason_code": "MC_4837_NO_CARDHOLDER_AUTH",
        "claim_description": "Claimant alleges account takeover and unauthorized watch purchase.",
        "claimed_amount_usd": 2850.00,
        "receipt_lines": [
            "VELOCE LUXURY WATCHES - INVOICE #VL-9910",
            "DATE: 2026-12-18 19:05 UTC | WALLET: WLT-2044",
            "ITEM: CHRONOGRAPH AUTOMATIC STEEL EDITION",
            "TOTAL CHARGED: $2,850.00 | PICKUP: LONDON BOUTIQUE",
            "NOTE: FONT INCONSISTENCY / ALTERED PICKUP NAME",
        ],
        "tampered": True,
        "audio_transcript": "Uh yeah I never bought any watch, my phone was totally stolen, just refund the twenty eight fifty right now.",
        "acoustic_stress_score": 0.2400,
        "chat_log_excerpt": "[19:10] Same device DEV-RING-99X logged into WLT-2044 and linked mule wallet WLT-2045.",
    },
    {
        "tx_id": "TX-IEEE-9003",
        "wallet_id": "WLT-3090",
        "merchant_name": "CloudHost Pro SaaS",
        "merchant_category": "4816_COMPUTER_NETWORK",
        "amount_usd": 189.00,
        "device_fingerprint": "DEV-FP-33C2",
        "ip_country": "US",
        "avs_match": True,
        "three_ds_authenticated": True,
        "ieee_fraud_score": 0.0850,
        "tx_timestamp": "2026-12-17T08:11:00Z",
        "dispute_id": "DSP-2026-003",
        "claim_reason_code": "VISA_13.2_CANCELLED_RECURRING",
        "claim_description": "Billed $189 annual renewal 4 days after documented cancellation confirmation.",
        "claimed_amount_usd": 189.00,
        "receipt_lines": [
            "CLOUDHOST PRO - SUBSCRIPTION RENEWAL",
            "DATE: 2026-12-17 08:11 UTC | WALLET: WLT-3090",
            "PLAN: PRO TEAM TIER | AMOUNT: $189.00",
            "STATUS: AUTO-RENEW TRIGGERED POST CANCELLATION ID #CN-441",
        ],
        "tampered": False,
        "audio_transcript": "I cancelled my CloudHost plan on December 13th and have the cancellation email, yet they charged $189 today.",
        "acoustic_stress_score": 0.6200,
        "chat_log_excerpt": "[08:30] User attached cancellation confirmation #CN-441 dated 2026-12-13.",
    },
    {
        "tx_id": "TX-IEEE-9004",
        "wallet_id": "WLT-4112",
        "merchant_name": "Metro Bistro & Grill",
        "merchant_category": "5812_RESTAURANTS",
        "amount_usd": 74.50,
        "device_fingerprint": "DEV-FP-41D9",
        "ip_country": "US",
        "avs_match": True,
        "three_ds_authenticated": False,
        "ieee_fraud_score": 0.1120,
        "tx_timestamp": "2026-12-18T21:40:12Z",
        "dispute_id": "DSP-2026-004",
        "claim_reason_code": "VISA_12.5_INCORRECT_AMOUNT",
        "claim_description": "Paper receipt shows $44.50 total with tip, but wallet was billed $74.50.",
        "claimed_amount_usd": 30.00,
        "receipt_lines": [
            "METRO BISTRO & GRILL - TABLE 14",
            "DATE: 2026-12-18 21:38 UTC | WALLET: WLT-4112",
            "FOOD & BEV: $37.00 | TIP: $7.50 | SIGNED TOTAL: $44.50",
            "SETTLED GATEWAY AMOUNT: $74.50 (+$30.00 OVERCHARGE)",
        ],
        "tampered": False,
        "audio_transcript": "Look at my signed receipt, the total with tip was forty-four fifty, not seventy-four fifty.",
        "acoustic_stress_score": 0.5500,
        "chat_log_excerpt": "[22:05] OCR verified handwritten total $44.50 vs $74.50 settlement.",
    },
    {
        "tx_id": "TX-IEEE-9005",
        "wallet_id": "WLT-5501",
        "merchant_name": "Nordic Air Express",
        "merchant_category": "4511_AIRLINES",
        "amount_usd": 780.00,
        "device_fingerprint": "DEV-FP-55E0",
        "ip_country": "DE",
        "avs_match": True,
        "three_ds_authenticated": True,
        "ieee_fraud_score": 0.1950,
        "tx_timestamp": "2026-12-16T11:15:30Z",
        "dispute_id": "DSP-2026-005",
        "claim_reason_code": "MC_4855_GOODS_NOT_PROVIDED",
        "claim_description": "Flight NA-402 cancelled due to carrier crew strike; airline issued voucher instead of cash refund.",
        "claimed_amount_usd": 780.00,
        "receipt_lines": [
            "NORDIC AIR EXPRESS - E-TICKET #NA-99281",
            "PASSENGER: WLT-5501 | ROUTE: FRA -> LHR",
            "FARE PAID: $780.00 | FLIGHT STATUS: CANCELLED BY CARRIER",
            "REGULATION: EU261 / DOT CASH REFUND ELIGIBLE",
        ],
        "tampered": False,
        "audio_transcript": "The airline cancelled flight NA-402 and refuses to refund my wallet, trying to force a 6-month travel credit.",
        "acoustic_stress_score": 0.7400,
        "chat_log_excerpt": "[12:00] Carrier flight status feed confirms NA-402 cancelled on 2026-12-16.",
    },
]


def run_ingestion() -> None:
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)

    init_schema()

    qdrant = QdrantClient(url=settings.qdrant_url)
    if qdrant.collection_exists(settings.qdrant_collection):
        qdrant.delete_collection(settings.qdrant_collection)
    qdrant.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

    r_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    r_client.delete(settings.redis_stream_key)

    points: list[PointStruct] = []

    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            # Seed multi-hop device ring for WLT-2044 (DSP-2026-002)
            ring_edges = [
                ("WLT-2044", "WLT-2045", "DEV-RING-99X", 0.9200),
                ("WLT-2045", "WLT-2046", "DEV-RING-99X", 0.8500),
                ("WLT-2046", "WLT-2047", "DEV-RING-77B", 0.7800),
            ]
            for edge in ring_edges:
                cur.execute(
                    """
                    INSERT INTO device_links (parent_wallet_id, linked_wallet_id, shared_device_id, risk_weight)
                    VALUES (%s, %s, %s, %s)
                    """,
                    edge,
                )

            # Seed auxiliary linked transactions so recursive ring CTE sums real exposure
            aux_txs = [
                ("TX-IEEE-8801", "WLT-2045", "Veloce Luxury Watches", "5944_JEWELRY", 1950.00, "USD", "DEV-RING-99X", "GB", False, False, 0.9100, "2026-12-17T16:10:00Z", "CHARGEBACK_LOST"),
                ("TX-IEEE-8802", "WLT-2046", "Crown Bullion Exchange", "5094_PRECIOUS_METALS", 3400.00, "USD", "DEV-RING-99X", "NL", False, False, 0.9450, "2026-12-16T20:45:00Z", "CHARGEBACK_LOST"),
            ]
            for atx in aux_txs:
                cur.execute(
                    """
                    INSERT INTO wallet_transactions
                    (tx_id, wallet_id, merchant_name, merchant_category, amount_usd, currency, device_fingerprint, ip_country, avs_match, three_ds_authenticated, ieee_fraud_score, tx_timestamp, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    atx,
                )

            for idx, case in enumerate(CASES, start=1):
                receipt_path = RECEIPTS_DIR / f"{case['dispute_id']}_receipt.png"
                audio_path = AUDIO_DIR / f"{case['dispute_id']}_voicenote.wav"
                render_receipt_png(receipt_path, case["receipt_lines"], case["tampered"])
                render_synthetic_wav(audio_path, freq_hz=380.0 + idx * 45.0)

                receipt_ocr = "\n".join(case["receipt_lines"])
                combined_evidence = (
                    f"Dispute {case['dispute_id']} | Reason: {case['claim_reason_code']} | "
                    f"Claim: {case['claim_description']} | Receipt OCR: {receipt_ocr} | "
                    f"Voice Note: {case['audio_transcript']} | Chat: {case['chat_log_excerpt']}"
                )
                emb = get_ollama_embedding(combined_evidence)

                cur.execute(
                    """
                    INSERT INTO wallet_transactions
                    (tx_id, wallet_id, merchant_name, merchant_category, amount_usd, currency, device_fingerprint, ip_country, avs_match, three_ds_authenticated, ieee_fraud_score, tx_timestamp, status)
                    VALUES (%s, %s, %s, %s, %s, 'USD', %s, %s, %s, %s, %s, %s, 'DISPUTED')
                    """,
                    (
                        case["tx_id"],
                        case["wallet_id"],
                        case["merchant_name"],
                        case["merchant_category"],
                        case["amount_usd"],
                        case["device_fingerprint"],
                        case["ip_country"],
                        case["avs_match"],
                        case["three_ds_authenticated"],
                        case["ieee_fraud_score"],
                        case["tx_timestamp"],
                    ),
                )

                hitl_req = float(case["claimed_amount_usd"]) > settings.hitl_payout_threshold_usd
                cur.execute(
                    """
                    INSERT INTO dispute_cases
                    (dispute_id, tx_id, wallet_id, claim_reason_code, claim_description, claimed_amount_usd,
                     receipt_image_path, receipt_ocr_text, audio_note_path, audio_transcript,
                     acoustic_stress_score, chat_log_excerpt, evidence_embedding, status, hitl_required)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, 'OPEN', %s)
                    """,
                    (
                        case["dispute_id"],
                        case["tx_id"],
                        case["wallet_id"],
                        case["claim_reason_code"],
                        case["claim_description"],
                        case["claimed_amount_usd"],
                        str(receipt_path).replace("\\", "/"),
                        receipt_ocr,
                        str(audio_path).replace("\\", "/"),
                        case["audio_transcript"],
                        case["acoustic_stress_score"],
                        case["chat_log_excerpt"],
                        str(emb),
                        hitl_req,
                    ),
                )

                points.append(
                    PointStruct(
                        id=idx,
                        vector=emb,
                        payload={
                            "dispute_id": case["dispute_id"],
                            "tx_id": case["tx_id"],
                            "wallet_id": case["wallet_id"],
                            "reason_code": case["claim_reason_code"],
                            "claimed_amount_usd": case["claimed_amount_usd"],
                            "evidence_text": combined_evidence,
                        },
                    )
                )

                # Publish S3/MinIO object upload trigger event to Redis Stream
                r_client.xadd(
                    settings.redis_stream_key,
                    {
                        "event_type": "S3_MULTIMODAL_BUNDLE_UPLOADED",
                        "dispute_id": case["dispute_id"],
                        "tx_id": case["tx_id"],
                        "wallet_id": case["wallet_id"],
                        "claimed_amount_usd": str(case["claimed_amount_usd"]),
                        "s3_receipt_uri": f"s3://wallet-disputes-bucket/{receipt_path.name}",
                        "s3_audio_uri": f"s3://wallet-disputes-bucket/{audio_path.name}",
                    },
                )

    qdrant.upsert(collection_name=settings.qdrant_collection, points=points)
    (SYNTH_DIR / "dispute_manifest.json").write_text(json.dumps(CASES, indent=2), encoding="utf-8")
    print(f"Successfully ingested {len(CASES)} multimodal dispute bundles into Postgres, Qdrant, and Redis Streams.")


if __name__ == "__main__":
    run_ingestion()