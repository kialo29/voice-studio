#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-all}"

echo "==> Checking system dependencies (ffmpeg & espeak-ng)..."
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v espeak-ng >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq ffmpeg espeak-ng libsndfile1
  else
    apt-get update -qq
    apt-get install -y -qq ffmpeg espeak-ng libsndfile1
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [[ "$MODE" != "--cloner-only" ]]; then
  echo "==> Provisioning primary Voice Studio environment (.venv)..."
  if [[ ! -d "$ROOT/.venv" ]]; then
    uv venv "$ROOT/.venv" --python 3.12
  fi
  uv pip install --python "$ROOT/.venv/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    "torch" "kokoro>=0.9.4" "misaki[en]>=0.9.4" \
    soundfile scipy numpy ebooklib beautifulsoup4 lxml pypdf mutagen rich pillow \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
  uv pip install --python "$ROOT/.venv/bin/python" --no-deps -e "$ROOT"
fi

if [[ "$MODE" == "all" || "$MODE" == "--cloner-only" ]]; then
  echo "==> Provisioning CPU Zero-Shot Voice Cloner environment (.venv-cloner)..."
  if [[ ! -d "$ROOT/.venv-cloner" ]]; then
    uv venv "$ROOT/.venv-cloner" --python 3.12
  fi
  uv pip install --python "$ROOT/.venv-cloner/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    "numpy<2.0.0,>=1.24.0" "torch==2.6.0+cpu" "torchaudio==2.6.0+cpu" \
    "transformers==5.2.0" "diffusers==0.29.0" "librosa==0.11.0" \
    s3tokenizer "resemble-perth>=1.0.0" "conformer==0.3.2" "safetensors>=0.5.3" \
    "setuptools<81" omegaconf pyloudnorm soundfile huggingface-hub einops scipy
  uv pip install --python "$ROOT/.venv-cloner/bin/python" --no-deps \
    "git+https://github.com/resemble-ai/chatterbox.git"
fi

mkdir -p "$ROOT/voices/clones" "$ROOT/output" "$ROOT/jobs"
touch "$ROOT/jobs/.gitkeep"
echo "✓ Voice Studio setup complete! CLI available at: $ROOT/.venv/bin/voice-studio"
