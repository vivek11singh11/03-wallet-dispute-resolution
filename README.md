# 03 - Multi-Modal Digital Wallet Dispute & Chargeback Resolution Agent

> **End-to-End 7-Layer Agentic AI Stack:** PostgreSQL (`pgvector` + Recursive Device-Ring CTE) | Qdrant Policy RAG | Redis Streams | FastMCP Ledger Tools | LangGraph `$500` HITL Gate | Arize Phoenix OpenTelemetry | FastAPI SSE & Streamlit Command Center

## System Architecture Flow

```mermaid
flowchart LR
    A[IEEE-CIS Ledger + Receipt OCR + Voice Audio + Chat] --> B[(PostgreSQL + pgvector)]
    A --> C[(Qdrant Chargeback Rules)]
    A --> D[(Redis Streams & Velocity)]
    B & C & D --> E[FastMCP Ledger Tools]
    E --> F{LangGraph Adjudicator}
    F -->|Payout > $500| G[HITL Senior Analyst Gate]
    F -->|Auto / Approved| H[(Immutable Ledger Audit)]
    F -.-> I[Arize Phoenix OTel]
    F --> J[FastAPI SSE + Streamlit UI]
```

## Live Application & Telemetry Showcase

### 1. Chargeback & Multi-Modal Dispute Command Center
![1. Chargeback & Multi-Modal Dispute Command Center](docs/screenshots/01_command_center.png)

### 2. LangGraph Multi-Modal Adjudication & HITL Settlement (DSP-2026-001)
![2. LangGraph Multi-Modal Adjudication & HITL Settlement (DSP-2026-001)](docs/screenshots/02_hitl_gate_settled.png)

### 3. Policy Violation & Device-Ring Denial (DSP-2026-003)
![3. Policy Violation & Device-Ring Denial (DSP-2026-003)](docs/screenshots/03_device_ring_denial.png)

### 4. DeepEval & Model Benchmark Analytics (qwen2.5:3b vs. qwen3:8b)
![4. DeepEval & Model Benchmark Analytics (qwen2.5:3b vs. qwen3:8b)](docs/screenshots/04_model_benchmark.png)

### 5. PostgreSQL Immutable Ledger Audit Log (ledger_actions)
![5. PostgreSQL Immutable Ledger Audit Log (ledger_actions)](docs/screenshots/05_ledger_audit_log.png)

### 6. Arize Phoenix OpenTelemetry Traces
![6. Arize Phoenix OpenTelemetry Traces](docs/screenshots/06_arize_phoenix_traces.png)

## Local Model Benchmark (`qwen2.5:3b` vs. `qwen3:8b`)

Evaluated across 5 multi-modal synthetic dispute scenarios using `DeepEval` (`FaithfulnessMetric` graded by `ollama/qwen3:8b`):

| Model Role | Model | Exact Decision Accuracy | DeepEval Faithfulness | Avg Latency |
| :--- | :--- | :---: | :---: | :---: |
| **Fast Edge Triage** | `ollama/qwen2.5:3b` | 40.0% (2/5) | 0.460 | 30.25s |
| **Deep Reasoning Benchmark** | `ollama/qwen3:8b` | 60.0% (3/5) | 0.633 | 439.17s |

## Quickstart

```powershell
# 1. Sync environment
uv sync

# 2. Seed PostgreSQL, pgvector, Qdrant, and Redis Streams
uv run python -m wallet_dispute_resolution.ingestion.load_disputes

# 3. Launch FastAPI SSE (:8003) + Streamlit Command Center (:8503)
.\run_stack.ps1
```
