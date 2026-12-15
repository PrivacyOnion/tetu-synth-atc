#!/usr/bin/env bash
# One-shot Colab VM setup for the TSA -> Nemotron ASR pipeline. Idempotent. Logs to /content/setup.log
set -euo pipefail
cd /content
BRANCH=${BRANCH:-asr-nemotron}
if [ ! -d tetu-synth-atc ]; then
  git clone -q -b "$BRANCH" https://github.com/PrivacyOnion/tetu-synth-atc.git
else
  (cd tetu-synth-atc && git fetch -q && git checkout -q "$BRANCH" && git pull -q)
fi
TV=$(python -c "import torch;print(torch.__version__.split('+')[0])")
CU=$(python -c "import torch;print('cu'+torch.version.cuda.replace('.','') if torch.version.cuda else 'cpu')")
pip install -q "torchaudio==${TV}" --index-url "https://download.pytorch.org/whl/${CU}" || pip install -q torchaudio
pip install -q "transformers>=5.13" onnxruntime espeakng-loader phonemizer-fork pyworld soxr librosa soundfile pandas pyarrow
pip install -q -e "./tetu-synth-atc[tts]" --no-deps
cd tetu-synth-atc
python scripts/get_models.py > /content/get_models.log 2>&1
mkdir -p /content/evaldata
[ -f /content/evaldata/atco2.parquet ] || curl -sL -o /content/evaldata/atco2.parquet \
  https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h/resolve/main/data/test-00000-of-00001-112f39d2f116a22b.parquet
[ -f /content/evaldata/uwb_test.parquet ] || curl -sL -o /content/evaldata/uwb_test.parquet \
  https://huggingface.co/datasets/Jzuluaga/uwb_atcc/resolve/main/data/test-00000-of-00001-3a021115ca23c2a5.parquet
python -c "import torch, torchaudio, transformers; print('torch', torch.__version__, 'ta', torchaudio.__version__, 'tf', transformers.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
echo SETUP_OK
