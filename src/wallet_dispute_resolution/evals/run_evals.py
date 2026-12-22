import json
from pathlib import Path
import time
import litellm
from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from wallet_dispute_resolution.config import settings
from wallet_dispute_resolution.graph.triage_graph import run_dispute_triage
from wallet_dispute_resolution.ingestion.load_disputes import run_ingestion


class OllamaDeepEvalJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str):
        self.model_name = model_name

    def load_model(self):
        return self.model_name

    def generate(self, prompt: str) -> str:
        resp = litellm.completion(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            api_base=settings.ollama_api_base,
            temperature=0.0,
            timeout=300,
            extra_body={"think": False},
        )
        return resp.choices[0].message.content or ""

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name


def expected_action_for_case(case: dict) -> str:
    if case.get("tampered"):
        return "DENY_CLAIM"
    if case["dispute_id"] in {"DSP-2026-002", "DSP-2026-003"}:
        return "PLACE_HOLD"
    return "REFUND"


def run_benchmark() -> dict:
    manifest = json.loads(Path("data/synthetic/dispute_manifest.json").read_text(encoding="utf-8"))
    models = [settings.default_model, settings.reasoning_benchmark_model]
    judge = OllamaDeepEvalJudge(settings.reasoning_benchmark_model)
    faithfulness = FaithfulnessMetric(threshold=0.7, model=judge, include_reason=False)

    summary: dict[str, list[dict]] = {}
    for model in models:
        run_ingestion()
        rows = []
        for case in manifest:
            did = case["dispute_id"]
            t0 = time.perf_counter()
            out = run_dispute_triage(did, model_name=model, thread_id=f"eval-{model}-{did}")
            latency_s = round(time.perf_counter() - t0, 2)

            actual = out.get("recommended_action", "ERROR")
            expected = expected_action_for_case(case)
            ctx = out.get("context", {})
            retrieval_context = [
                f"Receipt: {ctx.get('receipt_ocr_text', '')}",
                f"Voice: {ctx.get('audio_transcript', '')}",
                f"Chat: {ctx.get('chat_log_excerpt', '')}",
                f"3DS={ctx.get('three_ds_authenticated')} AVS={ctx.get('avs_match')} FraudScore={ctx.get('ieee_fraud_score')}",
            ]

            tc = LLMTestCase(
                input=f"Adjudicate dispute {did}: {case['claim_description']}",
                actual_output=f"{actual}: {out.get('rationale', '')}",
                retrieval_context=retrieval_context,
            )
            try:
                faithfulness.measure(tc)
                faith_score = round(float(faithfulness.score or 0.0), 3)
            except Exception:
                faith_score = 0.0

            rows.append({
                "dispute_id": did,
                "expected_action": expected,
                "actual_action": actual,
                "exact_match": actual == expected,
                "hitl_triggered": bool(out.get("requires_hitl", False)),
                "faithfulness_score": faith_score,
                "latency_sec": latency_s,
            })
        summary[model] = rows

    report = {
        "project": settings.project_name,
        "models_compared": models,
        "aggregate": {
            m: {
                "accuracy": round(sum(r["exact_match"] for r in rows) / len(rows), 3),
                "avg_faithfulness": round(sum(r["faithfulness_score"] for r in rows) / len(rows), 3),
                "avg_latency_sec": round(sum(r["latency_sec"] for r in rows) / len(rows), 2),
            }
            for m, rows in summary.items()
        },
        "details": summary,
    }
    Path("docs/benchmark_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8", newline="\n"
    )
    # Re-seed clean OPEN state for interactive UI demo
    run_ingestion()
    return report


if __name__ == "__main__":
    rep = run_benchmark()
    print(json.dumps(rep["aggregate"], indent=2))
