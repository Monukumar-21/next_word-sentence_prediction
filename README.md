# Next Word Sentence Prediction

Production-ready next-word prediction system built in Python with PyTorch using three recurrent architectures:

- Vanilla RNN
- LSTM
- GRU

The project includes:

- Data preprocessing pipeline with versioned artifacts
- Modular model implementations
- Training workflow with EarlyStopping and ModelCheckpoint
- Inference engine with temperature sampling
- FastAPI backend with health and prediction endpoints
- Streamlit frontend UI
- Dockerized multi-service deployment
- Optional GPU runtime support through NVIDIA-enabled Docker Compose

## 1. Project Architecture

```text
project/
│
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── utils/
├── api/
├── app/
├── models/
├── docker/
├── tests/
├── configs/
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── docker-compose.gpu.yml
```

Why this structure is used:

- Separation of concerns: preprocessing, modeling, training, and serving are isolated.
- Scalability: you can extend each module independently.
- Production readiness: API, UI, and deployment artifacts are first-class components.
- Testability: independent packages make targeted unit and integration tests simple.

## 2. Data Pipeline

Implemented in:

- src/preprocessing/text_cleaner.py
- src/preprocessing/tokenizer.py
- src/preprocessing/sequence_builder.py
- src/preprocessing/pipeline.py

Transformations:

1. Load corpus from data/raw/sample_corpus.txt.
2. Clean text: lowercase, normalize unicode, strip punctuation noise.
3. Fit tokenizer and build vocabulary with special tokens: <pad>, <unk>, <bos>, <eos>.
4. Convert text into token IDs.
5. Build supervised sliding-window sequences for next-word prediction.
6. Split into train and validation subsets.
7. Save processed arrays to data/processed/sequences.npz.
8. Save tokenizer to models/tokenizer.json.
9. Save versioned metadata to data/processed/metadata.json with a dataset fingerprint.

Run preprocessing directly:

```bash
python -m src.preprocessing.pipeline --config configs/project.yaml
```

## 3. Model Development

Implemented in:

- src/models/base.py
- src/models/rnn.py
- src/models/lstm.py
- src/models/gru.py
- src/models/factory.py

All models include:

- Embedding layer
- Recurrent backbone (RNN, LSTM, or GRU)
- Dropout
- Final linear classifier to vocabulary logits

Architecture differences:

- RNN: fastest and simplest, but weaker long-context memory due to vanishing gradients.
- LSTM: best for longer dependencies through gated cell state.
- GRU: fewer gates than LSTM, often faster while retaining strong sequence performance.

## 4. Training Pipeline

Implemented in:

- src/training/dataset.py
- src/training/callbacks.py
- src/training/metrics.py
- src/training/trainer.py
- src/training/train.py

Features:

- Trains one model type or all three in one run
- EarlyStopping on validation loss
- ModelCheckpoint for best model per architecture
- Metrics logging: loss, perplexity, top-1 and top-5 accuracy
- GPU support when available
- Mixed precision support on CUDA

Run training:

```bash
python -m src.training.train --config configs/project.yaml --model all
```

Model artifacts are written to:

- models/checkpoints/rnn_best.pt
- models/checkpoints/lstm_best.pt
- models/checkpoints/gru_best.pt

## 5. Inference Engine

Implemented in:

- src/inference/generator.py
- src/inference/service.py
- src/inference/predict.py

Inference logic:

1. Load tokenizer and trained checkpoints.
2. Clean seed text.
3. Convert seed text to token IDs.
4. Iteratively generate next tokens using model logits.
5. Apply temperature sampling to control randomness.
6. Decode token IDs back to words.

CLI example:

```bash
python -m src.inference.predict \
	--text "machine learning" \
	--model lstm \
	--max-words 5 \
	--temperature 0.9
```

## 6. FastAPI Backend

Implemented in:

- api/config.py
- api/schemas.py
- api/main.py

Endpoints:

- GET /health
- POST /predict

Request example:

```json
{
	"text": "machine learning",
	"model": "lstm",
	"max_words": 5,
	"temperature": 1.0
}
```

Response example:

```json
{
	"model": "lstm",
	"seed_text": "machine learning",
	"next_words": ["systems", "learn", "patterns"],
	"generated_text": "machine learning systems learn patterns",
	"inference_ms": 4.23,
	"timestamp": "2026-04-12T00:00:00+00:00"
}
```

Design decisions:

- Models are loaded once at startup.
- Pydantic validates all inputs.
- Centralized exception handling prevents raw tracebacks from leaking.
- Structured logging enables observability in production.

Run API locally:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## 7. Streamlit Frontend

Implemented in:

- app/main.py

UI features:

- Seed text input box
- Model selector (RNN/LSTM/GRU)
- Max words slider
- Temperature slider
- Generate button
- API status and runtime metrics

Frontend-backend flow:

1. User enters text and parameters in Streamlit.
2. Streamlit sends POST /predict request to FastAPI.
3. FastAPI returns generated sequence and metrics.
4. Streamlit renders the output and latency.

Run frontend:

```bash
streamlit run app/main.py --server.port 8501
```

## 8. Dockerization

Implemented in:

- docker/Dockerfile.api
- docker/Dockerfile.app
- Dockerfile (API shortcut build)

Best-practice highlights:

- Lightweight base image: python:3.12-slim
- Non-root runtime user
- Dependency install before source copy for build caching
- Separate API and UI images for independent scaling

## 9. Docker Compose Orchestration

Implemented in:

- docker-compose.yml
- docker-compose.gpu.yml

Services:

- api: FastAPI inference service on port 8000
- app: Streamlit UI on port 8501

Compose capabilities:

- Shared bridge network for internal service communication
- Healthcheck-gated startup ordering
- Volume mounts for models and data

## 10. GPU Support

GPU support is enabled with:

- Preferred device configuration (PREFERRED_DEVICE=cuda)
- Optional NVIDIA-specific override compose file

How GPU acceleration works:

- During startup, the inference and training modules detect CUDA availability.
- If CUDA is available and selected, tensors and model weights are placed on GPU.
- Matrix operations run on CUDA kernels, reducing training/inference latency.

GPU run command:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## 11. Deployment

Local deployment command:

```bash
docker compose up --build
```

Then open:

- API docs: http://localhost:8000/docs
- Frontend: http://localhost:8501

Cloud deployment blueprint (optional):

- AWS ECS/Fargate or EKS with separate API and UI services
- GCP Cloud Run with two services and VPC connector
- Azure Container Apps with internal API ingress and public UI ingress

## 12. Testing and Production Best Practices

Tests implemented in:

- tests/test_preprocessing.py
- tests/test_models.py
- tests/test_inference.py
- tests/test_api.py

Run tests:

```bash
pytest -q
```

Production best practices included:

- Config management with environment variables and YAML config
- Structured logging across training and serving
- Validation and graceful error handling
- Modular architecture for horizontal scalability
- Data and model artifact versioning metadata

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare data:

```bash
python -m src.preprocessing.pipeline --config configs/project.yaml
```

3. Train all models:

```bash
python -m src.training.train --config configs/project.yaml --model all
```

4. Start API:

```bash
uvicorn api.main:app --reload
```

5. Start Streamlit:

```bash
streamlit run app/main.py
```
