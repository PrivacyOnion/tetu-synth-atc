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
# no torchaudio: asr/rnnt_loss.py is a pure-PyTorch RNN-T loss (torchaudio stopped at 2.11, Colab ships newer torch)
pip install -q "transformers>=5.13" sentencepiece onnxruntime espeakng-loader phonemizer-fork pyworld soxr librosa soundfile pandas pyarrow
pip install -q -e "./tetu-synth-atc[tts]" --no-deps
# OmniVoice zero-shot TTS (asr/omni_synth.py); --no-deps keeps Colab's torch
pip install -q --no-deps omnivoice && pip install -q accelerate pydub webdataset tensorboardx
cd tetu-synth-atc
python scripts/get_models.py > /content/get_models.log 2>&1
mkdir -p /content/evaldata
[ -f /content/evaldata/atco2.parquet ] || curl -sL -o /content/evaldata/atco2.parquet \
  https://huggingface.co/datasets/Jzuluaga/atco2_corpus_1h/resolve/main/data/test-00000-of-00001-112f39d2f116a22b.parquet
[ -f /content/evaldata/uwb_test.parquet ] || curl -sL -o /content/evaldata/uwb_test.parquet \
  https://huggingface.co/datasets/Jzuluaga/uwb_atcc/resolve/main/data/test-00000-of-00001-3a021115ca23c2a5.parquet
[ -f /content/evaldata/atcosim_test.parquet ] || curl -sL -o /content/evaldata/atcosim_test.parquet \
  https://huggingface.co/datasets/Jzuluaga/atcosim_corpus/resolve/main/data/test-00000-of-00001-01544bdf54b4ccf3.parquet
python -c "import torch, transformers, omnivoice; print('torch', torch.__version__, 'tf', transformers.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
echo SETUP_OK
