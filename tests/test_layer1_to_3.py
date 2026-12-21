import psycopg
import redis
from qdrant_client import QdrantClient
from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.db.schema import query_device_ring_exposure


def main() -> None:
    with psycopg.connect(settings.postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM dispute_cases")
            cnt = cur.fetchone()[0]
            print(f"Postgres dispute_cases count: {cnt}")
            assert cnt == 5

    ring = query_device_ring_exposure("WLT-2044")
    print(f"Recursive CTE device ring hops for WLT-2044: {len(ring)} linked wallets -> {ring}")
    assert len(ring) == 3

    qdrant = QdrantClient(url=settings.qdrant_url)
    info = qdrant.get_collection(settings.qdrant_collection)
    print(f"Qdrant collection '{settings.qdrant_collection}' points_count: {info.points_count}")
    assert info.points_count == 5

    r = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    stream_len = r.xlen(settings.redis_stream_key)
    print(f"Redis stream '{settings.redis_stream_key}' length: {stream_len}")
    assert stream_len == 5


if __name__ == "__main__":
    main()