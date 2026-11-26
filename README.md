# Adaptive LLM Router (`adaptive-llm-router`)

A lightweight, production-structured **cost- and latency-aware ML query router** that dynamically dispatches incoming prompts between a fast, low-cost small model (e.g., 7B INT8) and a high-capability large model (e.g., 70B FP16).

## Why This Project?
In production AI systems, sending every query to a frontier model wastes compute budget and inflates tail latency. Sending every query to a small model degrades accuracy on complex reasoning tasks. `adaptive-llm-router` trains a hybrid **TF-IDF + structural complexity classifier** to route each request to the cheapest model that meets quality requirements.

## Architecture
- **`src/adaptive_router/features.py`** — Custom scikit-learn transformer extracting linguistic and structural complexity features (token length, multi-clause structure, technical keywords).
- **`src/adaptive_router/router.py`** — `FeatureUnion` (TF-IDF + structural features) + Logistic Regression router with configurable probability thresholds and model serialization (`joblib`).
- **`src/adaptive_router/evaluator.py`** — Policy simulator comparing **Always-Small**, **Always-Large**, and **Adaptive Routing** across cost, latency, and expected accuracy.
- **`src/adaptive_router/api.py`** — FastAPI inference gateway (`/route`, `/health`, `/metrics`) with pluggable model backends (`backends.py`) ready for Ollama, NVIDIA NIM, or OpenAI-compatible APIs.

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Run the cost / latency / accuracy benchmark
python scripts/run_benchmark.py

# 3. Run unit & API tests
pytest -v

# 4. Start the FastAPI routing gateway
uvicorn adaptive_router.api:app --reload
```

## Example API Request
```bash
curl -X POST http://localhost:8000/route \
  -H "Content-Type: application/json" \
  -d '{"query": "Design a zero-downtime database sharding strategy for 100k RPS."}'
```

## Extending to Real Backends
Implement `ModelBackend` in `src/adaptive_router/backends.py` to connect your own Ollama, vLLM, NVIDIA NIM, or OpenAI-compatible endpoints.
