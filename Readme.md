# MedBot 🩺

A fine-tuned medical QA language model served via a Flask web interface, containerised with Docker.

---

## Project Structure

```
medbot/
├── app.py                  # Flask application
├── Dockerfile              # Container definition
├── docker-compose.yml      # Local dev orchestration
├── requirements.txt        # Python dependencies
├── README.md
├── config/
│   └── lora_config.py      # LoRA & BitsAndBytes configs
├── data/
│   └── dataset.py          # Dataset loading & preprocessing
├── model/
│   ├── __init__.py
│   ├── loader.py           # Model & tokenizer loading
│   └── trainer.py          # Training logic
├── scripts/
│   ├── train.py            # Main training entry point
│   └── inference.py        # CLI inference
├── templates/
│   └── index.html          # Web UI
└── outputs/                # Saved LoRA adapters (auto-generated)
```

---

## Local Development (no Docker)

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Flask dev server
python app.py
# → open http://localhost:5000
```

> **Dev mode**: if `outputs/` doesn't exist, the app falls back to GPT-2 so you can test the UI without a GPU.

---

## Training the Model

```bash
python scripts/train.py
# Saves LoRA adapters to outputs/
```

---

## Docker — Build & Run

### Option A: Docker Compose (recommended)
```bash
docker compose up --build
# → open http://localhost:5000
```

### Option B: Plain Docker
```bash
# Build
docker build -t medbot:latest .

# Run (CPU / no GPU)
docker run -p 5000:5000 medbot:latest

# Run with GPU (requires nvidia-container-toolkit)
docker run --gpus all -p 5000:5000 \
  -v $(pwd)/outputs:/app/outputs \
  medbot:latest
```

---

## Online Deployment

### 🚀 Option 1 — Render (easiest, free tier)

1. Push this repo to GitHub.
2. Go to [render.com](https://render.com) → **New Web Service** → connect your repo.
3. Set:
   - **Environment**: Docker
   - **Port**: `5000`
4. Add environment variables:
   - `HF_MODEL` = `EleutherAI/gpt-neox-20b`
   - `OUTPUTS_DIR` = `outputs`
5. Click **Deploy**.

> ⚠️ Free tier has no GPU. Use a GPU instance for the full model, or keep GPT-2 demo mode.

---

### 🚀 Option 2 — Railway

```bash
# Install Railway CLI
npm install -g @railway/cli

railway login
railway init          # link or create project
railway up            # deploy from current directory
```

Railway auto-detects the Dockerfile and sets the public URL.

---

### 🚀 Option 3 — AWS EC2 + Docker (GPU support)

```bash
# On a g4dn.xlarge instance (NVIDIA T4, ~$0.50/hr)
sudo apt update && sudo apt install -y docker.io nvidia-container-toolkit
sudo systemctl start docker

git clone https://github.com/YOUR_USERNAME/medbot.git
cd medbot

docker build -t medbot .
docker run --gpus all -d -p 80:5000 \
  -v $(pwd)/outputs:/app/outputs \
  medbot

# App is now live at http://<EC2-PUBLIC-IP>
```

---

### 🚀 Option 4 — Hugging Face Spaces (free GPU)

1. Create a new **Space** on [huggingface.co/spaces](https://huggingface.co/spaces).
2. Choose **Docker** as the SDK.
3. Push this repo to the Space's Git remote.
4. HF will build the Dockerfile and serve the app — free T4 GPU available on ZeroGPU.

---

## Environment Variables

| Variable      | Default                    | Description                        |
|---------------|----------------------------|------------------------------------|
| `PORT`        | `5000`                     | Port Flask listens on              |
| `HF_MODEL`    | `EleutherAI/gpt-neox-20b`  | Base HuggingFace model ID          |
| `OUTPUTS_DIR` | `outputs`                  | Path to saved LoRA adapter folder  |

---

## API

### `POST /generate`
```json
// Request
{ "prompt": "What are symptoms of diabetes?", "max_tokens": 80 }

// Response
{ "prompt": "What are symptoms of diabetes?", "response": "Common symptoms include..." }
```

### `GET /health`
```json
{ "status": "ok" }
```

---

## Disclaimer

MedBot is a **research prototype**. Its outputs are AI-generated and are **not** a substitute for professional medical advice. Always consult a qualified healthcare provider.