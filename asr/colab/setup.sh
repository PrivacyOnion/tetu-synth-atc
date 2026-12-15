#!/usr/bin/env bash
# Prepare a fresh Colab VM for the TSA -> Nemotron streaming-ASR pipeline. Safe to re-run.
#   curl -sL https://raw.githubusercontent.com/PrivacyOnion/tetu-synth-atc/asr-nemotron/asr/colab/setup.sh | bash
set -euo pipefail

BRANCH=${BRANCH:-asr-nemotron}
REPO=/content/tetu-synth-atc
EVAL=/content/evaldata
HF=https://huggingface.co/datasets

# 1. code
if [ -d "$REPO" ]; then
  git -C "$REPO" fetch -q && git -C "$REPO" checkout -q "$BRANCH" && git -C "$REPO" pull -q
else
  git clone -q -b "$BRANCH" https://github.com/PrivacyOnion/tetu-synth-atc.git "$REPO"
fi

# 2. python deps (Colab's torch is kept: the RNN-T loss is pure PyTorch, no torchaudio needed)
pip install -q "transformers>=5.13" sentencepiece onnxruntime espeakng-loader phonemizer-fork pyworld soxr \
  librosa soundfile pandas pyarrow
pip install -q -e "$REPO[tts]" --no-deps
pip install -q --no-deps omnivoice && pip install -q accelerate pydub webdataset tensorboardx

# 3. Piper voices
(cd "$REPO" && python scripts/get_models.py > /content/get_models.log 2>&1)

# 4. real evaluation sets (evaluation only, never used for training)
mkdir -p "$EVAL"
fetch() { [ -f "$EVAL/$1" ] || curl -sL -o "$EVAL/$1" "$HF/$2"; }
fetch atco2.parquet        Jzuluaga/atco2_corpus_1h/resolve/main/data/test-00000-of-00001-112f39d2f116a22b.parquet
fetch uwb_test.parquet     Jzuluaga/uwb_atcc/resolve/main/data/test-00000-of-00001-3a021115ca23c2a5.parquet
fetch atcosim_test.parquet Jzuluaga/atcosim_corpus/resolve/main/data/test-00000-of-00001-01544bdf54b4ccf3.parquet

python -c "import torch, transformers, omnivoice; print('torch', torch.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
echo SETUP_OK
