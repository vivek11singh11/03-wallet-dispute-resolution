import time
from dataclasses import dataclass
from typing import List
from src.common.config import ModelProfile, generate_text

@dataclass
class BenchmarkResult:
    profile_name: str
    model_id: str
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    output_preview: str
    error: str | None = None

def run_architecture_benchmark(
    task_name: str,
    prompt: str,
    profiles: List[ModelProfile],
    system_prompt: str = "You are a precise enterprise AI analyst.",
) -> List[BenchmarkResult]:
    """Runs the same task across different model architectures and records telemetry."""
    results: List[BenchmarkResult] = []
    print(f"\n🚀 Running Benchmark: {task_name}")

    for profile in profiles:
        start = time.perf_counter()
        try:
            res = generate_text(
                prompt=prompt,
                profile=profile,
                system_prompt=system_prompt,
            )
            elapsed = round(time.perf_counter() - start, 2)
            results.append(
                BenchmarkResult(
                    profile_name=profile.name,
                    model_id=res["model"],
                    latency_sec=elapsed,
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    total_tokens=res["total_tokens"],
                    output_preview=res["content"][:140].replace("\n", " ") + "...",
                )
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - start, 2)
            results.append(
                BenchmarkResult(
                    profile_name=profile.name,
                    model_id=profile.value,
                    latency_sec=elapsed,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    output_preview="",
                    error=str(exc),
                )
            )
    return results

def to_markdown_table(results: List[BenchmarkResult]) -> str:
    """Formats benchmark metrics into a GitHub/Medium-ready Markdown table."""
    lines = [
        "| Architecture Profile | Model ID | Latency (s) | Prompt Tokens | Completion Tokens | Status / Preview |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        status = f"❌ {r.error[:60]}" if r.error else f"✅ {r.output_preview}"
        lines.append(
            f"| **{r.profile_name}** | `{r.model_id}` | {r.latency_sec}s | {r.prompt_tokens} | {r.completion_tokens} | {status} |"
        )
    return "\n".join(lines)
