import psycopg
from psycopg.rows import dict_row
from wallet_dispute_resolution.config import settings


def ensure_database() -> None:
    with psycopg.connect(settings.postgres_admin_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = 'wallet_disputes'")
            if not cur.fetchone():
                cur.execute("CREATE DATABASE wallet_disputes")


def init_schema() -> None:
    ensure_database()
    ddl = """
    CREATE EXTENSION IF NOT EXISTS vector;

    DROP TABLE IF EXISTS ledger_actions CASCADE;
    DROP TABLE IF EXISTS dispute_cases CASCADE;
    DROP TABLE IF EXISTS device_links CASCADE;
    DROP TABLE IF EXISTS wallet_transactions CASCADE;

    CREATE TABLE wallet_transactions (
        tx_id TEXT PRIMARY KEY,
        wallet_id TEXT NOT NULL,
        merchant_name TEXT NOT NULL,
        merchant_category TEXT NOT NULL,
        amount_usd NUMERIC(10, 2) NOT NULL,
        currency TEXT NOT NULL DEFAULT 'USD',
        device_fingerprint TEXT NOT NULL,
        ip_country TEXT NOT NULL,
        avs_match BOOLEAN NOT NULL,
        three_ds_authenticated BOOLEAN NOT NULL,
        ieee_fraud_score NUMERIC(6, 4) NOT NULL,
        tx_timestamp TIMESTAMPTZ NOT NULL,
        status TEXT NOT NULL DEFAULT 'SETTLED'
    );

    CREATE TABLE device_links (
        parent_wallet_id TEXT NOT NULL,
        linked_wallet_id TEXT NOT NULL,
        shared_device_id TEXT NOT NULL,
        risk_weight NUMERIC(10, 4) NOT NULL,
        PRIMARY KEY (parent_wallet_id, linked_wallet_id)
    );

    CREATE TABLE dispute_cases (
        dispute_id TEXT PRIMARY KEY,
        tx_id TEXT NOT NULL REFERENCES wallet_transactions(tx_id),
        wallet_id TEXT NOT NULL,
        claim_reason_code TEXT NOT NULL,
        claim_description TEXT NOT NULL,
        claimed_amount_usd NUMERIC(10, 2) NOT NULL,
        receipt_image_path TEXT NOT NULL,
        receipt_ocr_text TEXT NOT NULL,
        audio_note_path TEXT NOT NULL,
        audio_transcript TEXT NOT NULL,
        acoustic_stress_score NUMERIC(6, 4) NOT NULL,
        chat_log_excerpt TEXT NOT NULL,
        evidence_embedding vector(768),
        status TEXT NOT NULL DEFAULT 'OPEN',
        triage_verdict TEXT,
        hitl_required BOOLEAN NOT NULL DEFAULT FALSE,
        hitl_approved_by TEXT,
        resolution_memo TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE ledger_actions (
        action_id SERIAL PRIMARY KEY,
        dispute_id TEXT NOT NULL REFERENCES dispute_cases(dispute_id),
        tx_id TEXT NOT NULL REFERENCES wallet_transactions(tx_id),
        action_type TEXT NOT NULL,
        amount_usd NUMERIC(10, 2) NOT NULL,
        actor TEXT NOT NULL,
        notes TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """
    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)


def query_device_ring_exposure(root_wallet_id: str) -> list[dict]:
    """Recursive CTE tracing multi-hop shared device rings & cumulative chargeback risk."""
    sql = """
    WITH RECURSIVE ring_cte AS (
        SELECT
            dl.parent_wallet_id AS root_wallet,
            dl.linked_wallet_id AS connected_wallet,
            dl.shared_device_id,
            1 AS hop_depth,
            ROUND(dl.risk_weight, 4)::numeric(10, 4) AS cumulative_risk
        FROM device_links dl
        WHERE dl.parent_wallet_id = %s

        UNION ALL

        SELECT
            r.root_wallet,
            dl.linked_wallet_id,
            dl.shared_device_id,
            r.hop_depth + 1 AS hop_depth,
            ROUND(r.cumulative_risk * dl.risk_weight, 4)::numeric(10, 4) AS cumulative_risk
        FROM device_links dl
        INNER JOIN ring_cte r ON dl.parent_wallet_id = r.connected_wallet
        WHERE r.hop_depth < 4
    )
    SELECT
        r.root_wallet,
        r.connected_wallet,
        r.shared_device_id,
        r.hop_depth,
        r.cumulative_risk,
        COALESCE(SUM(wt.amount_usd), 0.00)::numeric(10, 2) AS linked_tx_volume_usd
    FROM ring_cte r
    LEFT JOIN wallet_transactions wt ON wt.wallet_id = r.connected_wallet
    GROUP BY r.root_wallet, r.connected_wallet, r.shared_device_id, r.hop_depth, r.cumulative_risk
    ORDER BY r.hop_depth ASC, r.cumulative_risk DESC;
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (root_wallet_id,))
            return list(cur.fetchall())