# Tetu Synth ATC (TSA)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Languages](https://img.shields.io/badge/Languages-EN%20%2F%20FR-0ea5e9)
![Version](https://img.shields.io/badge/Version-v1.8.0-16a34a)
![License](https://img.shields.io/badge/License-MIT-f59e0b)

**Tetu Synth ATC (TSA)** is a bilingual (**English / French**) synthetic Air Traffic Control (ATC) radio speech generator built for training and evaluating speech recognition (ASR) models such as `wav2vec2`.

### Why TSA?
- **Zero LLM hallucinations**: deterministic stochastic grammar grounded in real European airports, ICAO/SERA phraseology, and automated 10-invariant text auditing.
- **Physically coherent VHF AM channel**: single end-to-end radio chain (cockpit acoustics, ALC pumping, AM envelope, fading, RF noise, SDR/G.711 A-law) instead of ad-hoc augmentation cocktails.
- **Objectively calibrated, zero data leakage**: difficulty and spectral tilt are measured quantitatively against held-out real recordings (**ATCO2** 16 kHz & **UWB-ATCC** 8 kHz) that never enter training or voice cloning.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["1. Phraseology\natc_text.py / fr_gen.py"] --> B["2. Accents & TTS\nEN: Piper ONNX (21 L2)\nFR: Chatterbox 24 kHz"]
    B --> C["3. FR Cleanup & Gate\nfr_post.py / fr_quality.py\nPER <= 15% (<= 3 tries)"]
    C --> D["4. VHF AM Channel\nradio4.py\nATCO2 16k / UWB 8k / Wild OOD"]
    D --> E["5. Calibration\ndifficulty.py / ltas_check.py\nNeutral ASR · LTAS · DNSMOS"]
    E -. Closed-loop tuning .-> D
```

### Core Components

1. **Deterministic Bilingual Phraseology (`tsa/atc_text.py`, `tsa/fr_gen.py`)**
   - Grounded in **47 real European & Francophone airports** (27 French-capable across France, Switzerland, Belgium, Luxembourg + 20 European/UK hubs) with authentic runways, **513 unique real ICAO waypoints/VORs** plus procedural 5-letter pronounceable fixes (18% OOV generalization), authentic ATC units, local greetings, and realistic VHF frequency bands (`gnd 121–122 MHz`, `twr 118–120 MHz`, `ctl 124–136 MHz`, including **8.33 kHz** European channel spacing).
   - **76 weighted airlines**, General Aviation registrations across 18 country prefixes with realistic abbreviation (`F-GABC → F-BC`), helicopters, realistic callsign placement (controller first, pilot readback last), Mach speeds, EN wind gusts, vertical climb rates, light disfluencies, 1–3 word short turns, paired coherent exchanges (`sample_exchange()`), and minority special-case exchanges (self-corrections, blocked/stepped-on calls, *pan pan*, minimum fuel).
   - **French SERA.14035 number rules** (`Num` class: pairs, hundreds, Swiss *septante/nonante/huitante*) and **English ICAO digits** (`tree`, `fife`, `niner`, `double/triple`).
   - **Decoupled ASR labels vs. TTS text**: normalized lowercase transcripts (ATCO2 style) separated from prosodic commas, multi-language code-switching segments (`Utt.segments()`), and 101 French pronunciation respellings (`TTS_RESPELL`).
   - Automated domain audits (`scripts/audit_text_fr.py`, `scripts/audit_text_en.py`) validating invariants across thousands of generated EN/FR utterances (`--strict` CI exit code).

2. **Phonological Transfer & Multi-Accent Speech (`tsa/voices.py`, `tsa/gen4.py`)**
   - **21 English L2 accent profiles** (`fr`, `de`, `es`, `it`, `pt`, `nl`, `cs`, `sk`, `pl`, `ru`, `uk`, `ro`, `hu`, `tr`, `ar`, `sv`, `da`, `fi`, `el`, `vi`, `hi`), **4 French L2 profiles**, plus real **L2-ARCTIC** speakers.
   - Per-segment `espeak-ng` IPA phonemization → probabilistic L1 transfer rules (`s ~ Beta(2.0, 2.6)`) → constrained strictly to each voice's calibrated phoneme inventory (`vo.inventory()` + `FALLBACK`), avoiding unlearned-phoneme artifacts (such as rolled `r` collapsing into an American flap).
   - **English (`gen4.py`)**: **412 screened speakers** retained from **21 active English Piper/VITS ONNX models** (downloaded by default via `scripts/get_models.py`; pass `--all` for the full 56-model catalog), screened at `WER <= 12%` and `DNSMOS SIG >= 3.0`, with per-speaker `sec_per_phone` speaking-rate targeting (`3.7` ATCO / `3.5` pilot wps), ±0.5 semitone timbre jitter, and duration-outlier rejection.
   - **French (`scripts/select_refs.py`, `scripts/cb_batch.py`)**: Chatterbox Multilingual (24 kHz, GPU/CPU resumable batching) conditioned on **222 clean radio-like VoxPopuli FR (CC0) prompts** (72 female / 150 male — **4.11× baseline**, bounded to `5.0 <= art_rate <= 9.0 syll/s`, `t20 <= 85 ms`, `seg_dur >= 4.5 s`) selected out of 320 unique speakers across **100% of all 15 shards** (`test` + `validation` + `train0..12`, 52,260 screened segments) via filter-aware composite z-score and densest 8-second window extraction.

3. **French Post-Processing & Phoneme Quality Gate (`tsa/fr_post.py`, `tsa/fr_quality.py`)**
   - `pyworld` DIO pitch + spectral centroid trimming (`> 3.5 kHz` preserves sibilants) and end-of-utterance truncation rejection.
   - Unvoiced breath removal (`F0 = 0`, `< p90 - 20 dB`, centroid `< 3.2 kHz`, `>= 120 ms`) replaced by realistic 50–200 ms radio pauses (`-70 dBFS` noise floor, 8 ms crossfades) so the radio ALC never pumps speaker inhalations.
   - Speaking-rate alignment via `ffmpeg atempo` (`DNSMOS SIG 3.41` vs `3.09` for Rubber Band at ×1.3).
   - Offline GPU/CPU-batched French ASR (`bofenghuang/asr-wav2vec2-ctc-french`, `asr_batch()`) + `espeak` **Phoneme Error Rate (PER <= 15%)** quality gate with up to 3 attempts (rotating speaker on retry).

4. **Physically Coherent VHF AM Radio Channel (`tsa/radio4.py`)**
   - **PTT-gated talker scene**: cockpit acoustics (jet 55%, piston 22%, turboprop 15%, helicopter 8% with 14–24 Hz rotor modulation) or control-room ambience, plus 20% late key-up (`30–150 ms`).
   - **Mic & TX processor**: boom mic EQ, LTAS-calibrated RBJ `voice_eq`, feed-forward two-time-constant **ALC** (voice + background pumping), asymmetric `tanh` soft clipping + hard clipping, 300–3400 Hz audio filtering.
   - **AM link & propagation**: carrier envelope `car * max(1 + m * x, 0)`, key-up/down ramps, carrier shift, slow + deep fading (`8–20 dB`), complex additive RF noise (CNR).
   - **Receiver & recorder**: wideband SDR (**ATCO2**, 16 kHz peak-normalized, 50 Hz mains hum), narrow IF (**UWB-ATCC**, squelch, 511-tap Kaiser FIR decimation to 8 kHz + **G.711 A-law** `A = 87.6` resampled cleanly back to 16 kHz), plus a **`wild` domain-generalization style** (`voip_stream` with lossy MP3/Opus codec & early PTT cut-offs, `handheld_harsh` with weak-carrier squelch chatter, physical RF `heterodyne` with real 2-voice co-channel crosstalk, `clean_digital` ED-137) and `noise_only()` VHF noise/squelch-only negative clips so trained ASR models generalize beyond ATCO2 and UWB.

---

## Concrete Examples

TSA strictly separates the **normalized ASR target transcript** from the **TTS pronunciation text** (prosodic punctuation + French respellings):

| Language | Role / Airport | Normalized ASR Transcript (`text`) | TTS Pronunciation Input (`tts` / `segments`) |
|---|---|---|---|
| **EN** | ATCO (`LSGG`) | `volotea one eight nine golf taxi holding point alfa two runway zero four via yankee turn right direct xiril` | `volotea one eight nine golf, taxi holding point alpha two runway zero four via yankee, turn right direct xiril` |
| **FR** | ATCO (`LSGS`) | `swiss soixante quinze montez niveau deux cent vingt` | `Souisse soixante quinze, montez niveau deux cent vingt.` |

Example metadata sidecar entry (produced by `scripts/run_lot.py` / `radio4.py`):

```json
{
  "id": "fr01",
  "text": "swiss soixante quinze montez niveau deux cent vingt",
  "lang": "fr",
  "role": "atco",
  "style": "atco2",
  "scenario": "LSGS",
  "tts": {
    "engine": "chatterbox-multilingual",
    "speaker": "vox2_1234_m",
    "tts_text": "Souisse soixante quinze, montez niveau deux cent vingt.",
    "syl_rate": 5.42,
    "per": 0.064,
    "attempts": 1,
    "breaths_removed": 0
  },
  "channel": {
    "style": "atco2",
    "scene": "room",
    "alc_gr_db": 7.4,
    "cnr": 18.2,
    "receiver": "sdr",
    "speech_span": [0.24, 3.18]
  },
  "version": "v1.6.0"
}
```

---

## Objective Calibration Results (`v1.3.0`)

Realism is validated quantitatively against held-out real recordings (**ATCO2** & **UWB-ATCC**) — never by ear alone. The objective is **not** to minimize WER or maximize MOS, but to **match the real acoustic difficulty distribution** (including the hardest 10–25% of transmissions), while reserving ~20% of training audio for the `wild` domain-generalization profile.

Two independent judges evaluate a 140-voice English bank (`2 draws/voice = 280 clips`) against 300 real clips per corpus:
- **Neutral listener (`scripts/difficulty.py`)**: `wav2vec2-large` fine-tuned on **ATCOSIM only** (knows ATC vocabulary, never heard ATCO2 or UWB radios).
- **Spectral & perceptual judges (`scripts/ltas_check.py`, DNSMOS P.835)**:
  - **LTAS Error**: mean absolute spectral difference (dB) across 200 Hz bands (`300–3700 Hz`) on active speech frames (lower = closer spectral tilt to real radio).
  - **DNSMOS SIG / BAK**: perceived speech clarity and background noise scores (target = match the real corpus distribution).

| Profile / Corpus | Mean LTAS Error | Neutral Listener WER (**v1.3** / **Real**) | Very Hard `>=80% WER` (**v1.3** / **Real**) | DNSMOS SIG `[p10 / p50 / p90]` (**v1.3** / **Real**) | DNSMOS BAK `[p10 / p50 / p90]` (**v1.3** / **Real**) |
|---|---|---|---|---|---|
| **ATCO2** (16 kHz SDR) | **`0.45 dB`** | **`79.0%`** / **79.5%** | **`61%`** / **63%** | `1.82 / 3.38 / 3.57` / `1.35 / 3.17 / 3.48` | `1.27 / 2.21 / 3.40` / `1.19 / 2.07 / 2.91` |
| **UWB-ATCC** (8 kHz Tower, `bad=0.20`) | **`0.96 dB`** | **`79.6%`** / **80.6%** | **`62%`** / **60%** | `2.69 / 3.35 / 3.50` / `1.93 / 3.13 / 3.45` | `1.87 / 2.85 / 3.73` / `1.83 / 2.99 / 3.73` |
| **`wild` (OOD Generalization)** | *diverse* | **`75.3%`** (`p25=57%`) | **`61%`** | **`1.25 / 3.20 / 3.53`** *(spans clean → harsh)* | `1.15 / 2.10 / 3.46` |

> *Calibration findings (`v1.3.0`): Re-verifying UWB with `bad=0.20` brought Neutral Listener WER to `79.6%` (vs `80.6%` real) and Very Hard clips to `62%` (vs `60%` real) with identical BAK quantiles (`p10=1.87 vs 1.83`, `p90=3.73 vs 3.73`). A 3-point overdrive sweep confirmed that raising UWB clipping/drive degrades WER (`83.6–86.9%`) without closing `SIG p10`, so UWB defaults stay locked while `wild` (`SIG p10 = 1.25`) covers harsh speech-distortion edge cases. French voices receive a `-2.5 dB` high shelf above `2 kHz` before `radio4`.*

---

## End-to-End Downstream ASR Benchmark (`v1.5.0`)

To prove real downstream ASR impact beyond acoustic proxies, we fine-tuned `Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim` (trained on clean ATCOSIM only, **zero real ATCO2 or UWB training data**) on just **1,200 clean synthetic TSA utterances (75.8 min)** × 6 epochs with on-the-fly [`RadioAugment`](tsa/torch_augment.py) on Kaggle Tesla T4 GPU, and evaluated strictly held-out real **ATCO2** (`n=294`) and **UWB-ATCC** (`n=277`) recordings using [`tsa/atc_metrics.py`](tsa/atc_metrics.py):

| Mode (0 s real ATCO2 / UWB train data) | ATCO2 WER | ATCO2 CER | ATCO2 Digit WER | ATCO2 Very Hard | ATCO2 Callsign F1 | UWB WER | UWB CER | UWB Digit WER | UWB Very Hard | UWB Callsign F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** (`ATCOSIM` only, no TSA) | `79.48%` | `55.12%` | `60.90%` | `63.27%` | `4.15%` | `80.64%` | `56.44%` | `59.56%` | `59.57%` | `3.05%` |
| **TSA `clean_only`** (Piper TTS, no `radio4`) | `76.46%` | `50.53%` | `60.07%` | `55.44%` | `7.31%` | `78.22%` | `51.92%` | `62.91%` | `55.23%` | `4.31%` |
| **TSA `no_wild`** (`radio4` 50% ATCO2 / 50% UWB) | `67.24%` | `40.02%` | `42.23%` | `38.10%` | **`15.35%`** | **`68.23%`** | `42.19%` | `39.05%` | `35.74%` | **`11.35%`** |
| **TSA `full`** (`radio4` **40% ATCO2 / 40% UWB / 20% Wild**) | **`66.79%`** | **`39.79%`** | **`41.67%`** | **`37.07%`** | `13.34%` | `68.34%` | **`42.04%`** | **`38.81%`** | **`35.02%`** | `9.90%` |

- **Key proof**: Clean TTS alone gives only `-2.4` to `-3.0 pts` WER (and degrades UWB Digit WER `59.6% → 62.9%`). Adding TSA's physical VHF AM `radio4` + on-the-fly `RadioAugment` slashes **ATCO2 WER by `-12.7 pts`**, **UWB WER by `-12.3 pts`**, **Digit/Number WER by `-19.2` to `-20.8 pts` (`-32%` to `-35%` relative)**, cuts **Very Hard (`>=80% WER`) clips by `-25` to `-26 pts`**, and multiplies **Callsign F1 by `3.2×–3.7×`**.
- **End-to-end production CLI verification**: `scripts/generate_dataset.py --num-en 20 --num-fr 0 --save-clean --export-parquet --embed-audio` ran live with the 21 active Piper ONNX models (`20/20 written`, `0 dropped`, `0 speaker overlap`, identical `train`/`val` Parquet schemas with embedded binary audio bytes).

---

## Streaming ASR Trained on 100% Synthetic Speech (`asr-nemotron` branch, work in progress)

**Goal:** a near-real-time ATC recognizer that works on *real* radio while seeing **no real speech at all during training**. Every training waveform is produced by TSA (text grammar → TTS → `radio4` VHF channel). Real corpora are used for evaluation only. The target is WER ≤ 7 % on ATCO2 / UWB-ATCC; we are not there yet.

### Results so far (real held-out audio, word error rate, lower is better)

| Model | ATCO2 80 ms | ATCO2 560 ms | UWB 80 ms | UWB 560 ms | ATCOSIM 560 ms¹ |
|---|---:|---:|---:|---:|---:|
| `nvidia/nemotron-3.5-asr-streaming-0.6b`, zero-shot | 78.2 % | 74.2 % | 86.0 % | 81.7 % | 42.4 % |
| run2: Piper TTS only, 600 steps | 39.5 % | 36.1 % | 53.4 % | 49.4 % | – |
| run3: + OmniVoice voices | 37.0 % | 33.6 % | 52.5 % | 47.3 % | – |
| run4: TSA v1.8 + fixed recipe (see below) | 32.4 % | 28.8 % | 45.8 % | 40.9 % | 14.6 % |
| **run5**: run4 continued on more cloned voices | **30.4 %** | **26.6 %** | **43.5 %** | **38.6 %** | **13.1 %** |

Latency = (lookahead + 1) × 80 ms; one checkpoint serves every latency. ATCO2 = public 1 h test set (`Jzuluaga/atco2_corpus_1h`, 871 clips); UWB = `Jzuluaga/uwb_atcc` test split (2,822 clips). Callsign F1 for run5: ATCO2 52.4, UWB 50.4, ATCOSIM 86.5.
¹ ATCOSIM test (`Jzuluaga/atcosim_corpus`) is a generalisation check: different speakers and recording conditions, never used for training or checkpoint selection. The base → run5 gain there (42.4 → 13.1 %) shows the improvement is not specific to UWB/ATCO2.

### Recipe

- **Base model:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (cache-aware FastConformer + RNN-T, 600 M params), fine-tuned in plain PyTorch + 🤗 Transformers (no NeMo), with a pure-PyTorch RNN-T loss (`asr/rnnt_loss.py`, checked against torchaudio to 1e-6) and a time-sliced, checkpointed joint so memory does not scale with the 13 k vocabulary.
- **Voices:** Piper/VITS (rule-based L2 accents) + [OmniVoice](https://github.com/k2-fsa/OmniVoice) zero-shot TTS (`asr/omni_synth.py`): voice design (gender/age/pitch/English accent) and cross-lingual cloning from ~800 VoxPopuli CC0 speakers in 11 languages (cs, sk, pl, hu, ro, de, nl, fr, it, es, accented en), which carries the speaker's L1 accent into English. Each OmniVoice utterance is checked by an ASR round trip (`qc_wer`, ~75 % kept).
- **Text:** TSA v1.8 adds an en-route sector (Praha ACC, `LKAA`) with real fixes, neighbouring-sector hand-offs, a central-European/cargo/charter airline mix and en-route phraseology ("reach … by", requested level, own navigation, ride reports, courtesy talk). Scenario weights can be changed with `TSA_SCEN_BOOST`.
- **Training (`asr/train_nemotron.py`):** multi-latency (lookahead sampled from {0, 3, 6, 13}), long-form concatenation up to 20 s, speed perturbation, SpecAugment, on-the-fly `radio4`, push-to-talk onset/offset clipping, random input level (−42…−12 dBFS), English only.
- **Optimiser (from a weight-space autopsy of run3, `asr/weight_autopsy.py`):** Muon (×3 lr) on the encoder matrices; AdamW for everything else with scale-aware groups: norms and biases ×0.2 with no weight decay; front-end and projectors ×0.2; the LSTM predictor at 5e-6 so it does not memorise the synthetic grammar; the joint head frozen. Also needed: HF's decoder embedding has no `padding_idx`, so the blank/SOS row is pinned to zero by hand, and HF's `layerdrop=0.1` must be disabled.

### Evaluation protocol

- `asr/eval_asr.py`: same ATC normaliser (`asr/atc_norm.py`) on references and hypotheses, aviation metrics from `tsa/atc_metrics.py`. `wer_pct` uses the official references untouched. `wer_fix_pct` additionally corrects 33 unambiguous typos (e.g. `squak`, `singapoore`) on **both** sides; the typos were mined from the UWB-ATCC *train* references only.
- Checkpoints are selected on a fixed subset of the UWB-ATCC **train** split, never on a test split. `asr/error_analysis.py` gives per-word deletions, insertions and substitutions plus WER by clip duration on that dev set.

### Reproduce (Colab A100 or any ≥ 24 GB GPU)

```bash
bash asr/colab_setup.sh                                   # deps, Piper voices, OmniVoice, eval parquets
python scripts/build_omni_prompts.py --per-lang 80 --out /content/omni_prompts
TSA_SCEN_BOOST=LKAA:2 python asr/omni_synth.py --out /content/synth/omni --num 12000 --prompts /content/omni_prompts --fr-keep 0
python asr/make_synth.py --out /content/synth/piper --num 20000 --renders 2 --keep-clean --fr-keep 0.05
TSA_EN_ONLY=1 python asr/train_nemotron.py \
  --train '/content/synth/piper/manifest.w*.jsonl:1.0,/content/synth/omni/manifest.jsonl:2.5' \
  --out /content/runs/r1 --steps 1200 --warmup 100 --lr 5e-5 --p-clip 0.25 --p-concat 0.15 --eval-every 200
TSA_EVAL_DIR=/content/evaldata python asr/eval_asr.py --model /content/runs/r1/best --corpora atco2,uwb,atcosim --lookahead 6,0
```

### Data policy for this branch

- No real speech is used for training. Real audio (ATCO2, UWB-ATCC, ATCOSIM) is used for evaluation only.
- The UWB-ATCC **train** split is used for two things, and its audio is never trained on:
  - checkpoint selection (dev);
  - lexicon coverage analysis: which fixes, airline telephony and phrasings TSA was missing.
- Test splits are never used for any decision.

---

## Repository Structure

```text
tetu-synth-atc/
├── tsa/                      # Core Python library
│   ├── paths.py              # Centralized environment-configurable paths
│   ├── atc_text.py           # English ICAO phraseology & code-switching
│   ├── fr_gen.py             # French ATC phraseology v5 (SERA.14035)
│   ├── voices.py             # IPA phonological transfer (21 EN / 4 FR accents)
│   ├── gen.py                # VoicePool, accent sampler & shared helpers
│   ├── gen4.py               # English Piper/VITS ONNX synthesis & prosody
│   ├── fr_post.py            # French trim, breath removal & atempo pacing
│   ├── fr_quality.py         # French ASR, espeak PER & DNSMOS scoring
│   ├── radio4.py             # Physical VHF AM channel model (ATCO2, UWB & Wild OOD)
│   ├── torch_augment.py      # On-the-fly PyTorch/HF RadioAugment & ATCRadioCollator
│   ├── metrics4.py           # Signal-level metrics & WER normalization
│   ├── atc_metrics.py        # Aviation ASR metrics (WER, CER, Digit WER, Callsign Exact/F1)
│   ├── audit_audio.py        # Prosody, F0, pause & decay auditing
│   ├── tstretch.py           # ffmpeg atempo / Rubber Band wrapper
│   └── noise_shape.py        # Inter-word noise spectral shape analysis
├── scripts/                  # CLI workflows (generation, calibration, audit)
│   ├── run_lot.py            # 3-phase bilingual test lot runner (voices / repost / final)
│   ├── generate_dataset.py   # Production bilingual CLI (speaker-disjoint train/val, Parquet)
│   ├── eval_asr.py           # Standardized held-out ATCO2/UWB ASR evaluator (atc_metrics)
│   ├── train_asr_benchmark.py# End-to-end wav2vec2 fine-tuning & ablation benchmark harness
│   ├── cb_batch.py           # Resumable Chatterbox Multilingual batch runner
│   ├── difficulty.py         # Neutral listener + DNSMOS calibration
│   ├── ltas_check.py         # 200 Hz LTAS real vs synthetic comparison (--lang en|fr)
│   ├── chan_tune.py          # Channel noise & DNSMOS distribution tuner
│   ├── chan_check.py         # Quick channel diagnostics
│   ├── gen_en_bank.py        # Generate 140-voice English calibration bank
│   ├── gen_fr_bank.py        # Generate French calibration bank (+ optional L2 FR prompts)
│   ├── select_refs.py        # VoxPopuli FR radio-likeness prompt selector (--merge-csv)
│   ├── screen_speakers.py    # Screen Piper speakers (WER / DNSMOS / spp)
│   ├── get_models.py         # Download Piper ONNX models from catalog
│   ├── build_omni_prompts.py # VoxPopuli (CC0) multi-language voice prompts for OmniVoice cloning
│   ├── audit_text_fr.py      # Strict domain invariant audit on FR texts
│   ├── audit_text_en.py      # Strict domain invariant audit on EN texts
│   ├── run_audit.py          # Prosody/rhythm batch audit
│   ├── eval_accents.py       # Accent intelligibility evaluation
│   └── ci_workflow.yml       # Ready-to-enable GitHub Actions CI workflow
├── asr/                      # Streaming ASR from synthetic speech (asr-nemotron branch)
│   ├── train_nemotron.py     # Nemotron RNN-T fine-tuning (Muon + scale-aware AdamW, multi-latency, on-the-fly radio4)
│   ├── rnnt_loss.py          # Pure-PyTorch RNN-T loss + checkpointed time-sliced joint
│   ├── omni_synth.py         # OmniVoice engine: voice design + L1-accent cloning, inline ASR QC
│   ├── make_synth.py         # Parallel Piper generator (TTS once, K radio renders)
│   ├── eval_asr.py           # Real-audio evaluation (ATCO2 / UWB-ATCC / ATCOSIM, all latencies)
│   ├── atc_norm.py           # ATC text normaliser, TSA label conventions, typo table
│   ├── error_analysis.py     # Dev-set deletions/insertions/substitutions & WER by duration
│   ├── weight_autopsy.py     # Fine-tuned vs base weight-space diagnostics
│   ├── qc_tts.py             # Offline TTS round-trip QC
│   ├── colab_setup.sh        # One-shot Colab VM setup
│   ├── colab_job.py          # Detached job launcher / log tail for the colab CLI
│   └── hub_sync.py           # Corpus push/pull through a private HF dataset
├── data/                     # Lightweight metadata (bundled inside wheel as tsa/_data/)
│   ├── model_list.txt        # 56 Piper ONNX catalog entries (get_models.py fetches the 21 active EN models by default)
│   ├── speakers.json         # Screened speaker catalog (412 EN + 65 passing FR / 129 total)
│   └── vox_refs2.csv         # Screened VoxPopuli FR prompts (100% / 15 shards: 320 -> 222 clean pool, 72F / 150M)
├── tests/
│   ├── test_smoke.py         # Fast offline smoke tests (4 tests: syntax, paths, grammar, radio4)
│   ├── test_unit.py          # Comprehensive offline unit tests (incl. en-route phraseology)
│   └── test_omni_prompts.py  # Offline test of the VoxPopuli prompt builder  (42 tests collected in total)
├── AGENT.md                  # Engineering conventions & known limits
├── pyproject.toml            # Package metadata & optional dependency extras
├── requirements.txt          # Python dependencies
└── LICENSE                   # MIT License
```

---

## External Models & Data Requirements

| Asset | Source / ID | Required For | Provided By |
|---|---|---|---|
| Metadata catalogs | `data/speakers.json`, `data/vox_refs2.csv`, `data/model_list.txt` | Phraseology, screening, smoke tests | **Bundled in repo & wheel** |
| Piper/VITS ONNX voices | 21 active EN `sherpa-onnx` models (`--all` for full 56 + `fr_FR-mls-medium`) | English TTS (`gen4.py`, `gen_en_bank.py`) | Auto-downloaded via `scripts/get_models.py` |
| Neutral listener ASR (EN) | `Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-atcosim` | `scripts/difficulty.py` | Hugging Face cache (pre-download before offline mode) |
| Screening ASR (EN) | `Jzuluaga/wav2vec2-large-960h-lv60-self-en-atc-uwb-atcc-and-atcosim` | `scripts/gen_en_bank.py`, `scripts/run_lot.py` | Hugging Face cache |
| Quality-gate ASR (FR) | `bofenghuang/asr-wav2vec2-ctc-french` | `tsa/fr_quality.py`, `scripts/run_lot.py` | Hugging Face cache |
| Chatterbox Multilingual | `chatterbox-tts` (`ResembleAI/chatterbox`) | French TTS (`scripts/cb_batch.py`) | Dedicated venv (`./venv_cb`) |
| VoxPopuli FR (CC0) | `./dl_vox/fr_test0.parquet` → `./vox_refs2/*.wav` | French voice prompts (`scripts/select_refs.py`) | User-supplied CC0 dataset |
| Nemotron streaming ASR | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Base model for `asr/train_nemotron.py` | Hugging Face (transformers ≥ 5.13) |
| OmniVoice | `k2-fsa/OmniVoice` (Apache-2.0) | Zero-shot TTS in `asr/omni_synth.py` | `pip install omnivoice` |
| VoxPopuli multi-language (CC0) | `facebook/voxpopuli` parquet shards | Cloning prompts (`scripts/build_omni_prompts.py`) | Downloaded on demand |
| Real evaluation sets | `Jzuluaga/atco2_corpus_1h`, `Jzuluaga/uwb_atcc`, `Jzuluaga/atcosim_corpus` | `asr/eval_asr.py` (evaluation only) | Downloaded by `asr/colab_setup.sh` |
| Held-out eval clips | `./evaldata/atco2.parquet`, `./evaldata/uwb_test.parquet` | `ltas_check.py`, `difficulty.py` (**measurement only**) | User-supplied (strictly excluded from training/cloning) |

---

## Quickstart

### 1. System Prerequisites & Installation

- **OS**: Linux, macOS, and Windows supported (`scripts/get_models.py` uses pure Python `urllib` + `tarfile`, and `TSA_CB_PYTHON` auto-detects `venv_cb/Scripts/python.exe` on Windows vs `venv_cb/bin/python` on POSIX).
- **Tools**: Python 3.10+ and `ffmpeg` on `PATH` (compiled with **`librubberband`** if using `fast != 1.0` prompt stretching in `run_lot.py`).

```bash
git clone https://github.com/PrivacyOnion/tetu-synth-atc.git
cd tetu-synth-atc
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[tts,eval,dev]"   # or: pip install -r requirements.txt
```

**Dedicated Chatterbox venv (for French TTS):**

Chatterbox Multilingual runs in its own virtual environment (default `./venv_cb`, configurable via `TSA_CB_PYTHON`) with `setuptools<81` to preserve Perth watermarking:

```bash
python3 -m venv venv_cb
./venv_cb/bin/pip install "setuptools<81" "torch==2.6.*" soundfile chatterbox-tts
```

### 2. Smoke Test & Phraseology Audit (Offline, No Weights Needed)

```bash
python3 tests/test_smoke.py
python3 scripts/audit_text_fr.py 5000 --strict
python3 scripts/audit_text_en.py 5000 --strict
pytest -v
```

### 3. Minimal Python Library Usage

You can call the phraseology generators and VHF AM radio channel directly from Python:

```python
import numpy as np
from tsa import atc_text as T, fr_gen as F, radio4 as R4

# 1. Sample bilingual ATC utterances
en_text, en_segs, en_meta = T.sample(T.Gen(42))
fr_sample = F.sample(42)

# 2. Pass any 16 kHz mono float32 speech waveform through ATCO2, UWB, or Wild OOD radio channels
clean_speech = np.zeros(16000 * 2, dtype=np.float32)  # replace with TTS audio
radio_wav, chan_info = R4.Channel(style="wild")(clean_speech, np.random.default_rng(7), role="pilot")
```

### 4. Production Dataset Generation (`scripts/generate_dataset.py`)

```bash
# Dry-run: verify speaker-disjoint train/val splits and style mix (40% ATCO2 / 40% UWB / 20% Wild)
python3 scripts/generate_dataset.py --out output/demo --num-en 100 --num-fr 100 --dry-run

# Full synthesis with resume, strict French PER <= 15%, and Parquet export
python3 scripts/generate_dataset.py --out output/tsa_v1 --num-en 2000 --num-fr 2000 --resume --export-parquet
```

### 5. Download Piper Models & Run Calibration

> **Prerequisites**: ensure the Hugging Face ASR models listed in [External Models & Data Requirements](#external-models--data-requirements) are cached locally before setting `HF_HUB_OFFLINE=1`, and place `atco2.parquet` / `uwb_test.parquet` in `./evaldata` (or `$TSA_EVAL_DIR`).

```bash
# Download Piper/VITS ONNX voice models into ./models
python3 scripts/get_models.py

# Build the 140-voice clean English calibration bank
python3 scripts/gen_en_bank.py iter/enbank 140

# Measure LTAS and neutral-listener difficulty against held-out real clips
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/ltas_check.py uwb
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/difficulty.py uwb '' 2
```

### 6. Generate a Bilingual Test Lot (`scripts/run_lot.py`)

> **Prerequisites**: extract the 8-second French prompts once via `python3 scripts/select_refs.py vox_refs2` (using `$TSA_VOX_PARQUET`), and ensure the frozen English reference lot (`iter/v4.8`, or another `EN_TAG`) is available if running Phase 3 (`final`).

```bash
RECIPE='{"exag":[0.3,0.4],"cfg":[0.45,0.55],"temp":0.7,"fast":1.2,"p_fast":0.3,"cfg_fast":[0.55,0.65],"p_female":0.35,"per_max":0.15}'

# Phase 1: Synthesize French candidates (Chatterbox) + PER quality gate (<= 3 tries)
python3 scripts/run_lot.py voices lot1 v4.8 26 "$RECIPE"

# Phase 2 (optional): Re-run post-processing without re-running TTS
python3 scripts/run_lot.py repost lot1 v4.8 26 "$RECIPE"

# Phase 3: Apply radio4 VHF channel to FR + EN voices and write report.json
python3 scripts/run_lot.py final lot1 v4.8 26 "$RECIPE"
```

---

## Environment Variables (`tsa/paths.py`)

All paths default relative to the repository root and can be overridden via `TSA_*` (or legacy `ATC_*`) environment variables. See [`tsa/paths.py`](tsa/paths.py) for the complete list.

| Variable | Default | Purpose |
|---|---|---|
| `TSA_MODELS_DIR` | `./models` | Piper/VITS ONNX voice models |
| `TSA_CB_PYTHON` | `./venv_cb/bin/python` | Dedicated Chatterbox Python interpreter |
| `TSA_EVAL_DIR` | `./evaldata` | Held-out `atco2.parquet` / `uwb_test.parquet` (measurement only) |
| `TSA_ITER_DIR` | `./iter` | Test lots and English calibration bank |
| `TSA_REF_DIR` | `./data/ref` | Reference LTAS statistics |
| `TSA_VOX_PARQUET` | `./dl_vox/fr_test0.parquet` | VoxPopuli FR (CC0) source parquet |
| `TSA_VOX_REFS2_DIR` | `./vox_refs2` | Extracted 8-second French voice prompts |
| `TSA_OUT_DIR` | `./output` | Production output directory |
| `CB_DEVICE` | auto (`cuda`/`cpu`) | Device override for `scripts/cb_batch.py` |
| `CB_THREADS` | `2` | CPU thread cap for Chatterbox |

> **Hardware tip**: `cb_batch.py` automatically uses CUDA when available and falls back to CPU. On limited CPU-only hardware, avoid running two heavy jobs concurrently (Chatterbox, ASR scoring, DNSMOS).

---

## Output Format

- **Audio**: `WAV`, `16 kHz`, `16-bit PCM`, mono.
- **Transcript**: lowercase words without punctuation, spoken numbers written out (`niveau cent vingt`, `one two zero`), acronyms as single tokens (`ils`, `rnp`, `qnh`).
- **Metadata**: JSON sidecar with speaker/accent details, speaking rate, PER, aircraft scene, ALC gain reduction, CNR, fading, and recorder profile.

---

## Known Limitations & Roadmap

### Completed (`v1.0.0 → v1.6.0`)
- [x] **Cross-platform portability & IO safety (`v1.0.1`)**: pure-Python `scripts/get_models.py`, explicit UTF-8 context managers, Windows/POSIX `TSA_CB_PYTHON`, French TTS comma cap (`0` violations across 5,000 utterances), strict CI exit code in `audit_text_fr.py --strict`.
- [x] **Packaging, tests & production CLI (`v1.1.0`)**: `pyproject.toml`, dual-mode `from tsa import ...`, 33-test `pytest` suite, `scripts/generate_dataset.py` with strictly speaker-disjoint `train/val` splits (`force_speaker` enforced for both EN & FR), resumable JSONL manifests, and Parquet export.
- [x] **Out-of-distribution generalization (`v1.1.0`)**: `wild` radio channel (`voip_stream`, `handheld_harsh`, physical RF `heterodyne` double-transmission beat tones, `clean_digital`) plus special-case ATC exchanges (*correction*, blocked calls, *pan pan*, minimum fuel).
- [x] **Expanded European geography & clean tooling (`v1.2.0`)**: 47 real airports (27 francophone + 20 European/UK hubs), 513 unique real waypoints + procedural 5-letter fixes in both EN and FR, 76 airlines, multi-shard `select_refs.py`, `scripts/audit_text_en.py`, and renamed `scripts/run_lot.py`.
- [x] **Quantitative Calibration Verification & 3× FR Speaker Pool (`v1.3.0`)**: verified ATCO2 (`0.45 dB LTAS`, `79.0% vs 79.5% WER`), UWB `bad=0.20` (`0.96 dB LTAS`, `79.6% vs 80.6% WER`, `62% vs 60% Very Hard`), `wild` OOD benchmark (`75.3% WER`, `SIG p10=1.25`), expanded VoxPopuli FR pool from **54 → 163 screened speakers** (315 unique, 51 F / 112 M), and added incremental `--merge-csv` support to `scripts/select_refs.py`.
- [x] **Deep Self-Audit & Independent Subagent Hardening (`v1.3.1`)**: strict `force_speaker` train/val leakage enforcement, EN retry loop & clean non-resume `_fr_cand` purge, `flap_t`/`r_tap` L2 accent ordering fix, local European ATCO accents across all 47 airports, `œ → oe` French WER fix, 100% ASCII EN transcripts, unit-aware VHF bands, DSP `inf`/`NaN`/short-audio guards, and atomic/symlink-safe `get_models.py`.
- [x] **100% VoxPopuli FR Coverage & Filter-Aware Merge (`v1.4.0`)**: screened all **15/15 VoxPopuli FR shards** (52,260 segments across `test`, `validation`, `train0..12`), upgrading `select_refs.merge_catalogs()` to prioritize quality-gate-passing segments and scaling the screened French voice pool to 320 unique speakers; lazy-imported ML backends in `voices.py`/`fr_quality.py` and expanded offline tests.
- [x] **Production Red-Team Hardening & Packaging (`v1.4.1`)**: fixed silent `l2:*` accent drop (`gen4.py` + `generate_dataset.py` routing `l2:*` → `l2arctic` and native → native EN), stratified train/val speaker splits by gender (FR) & model (EN) with gender-preserving retries, bounded `passes_radio_filter()` (`art_rate <= 9.0`, `t20 <= 85 ms`, `seg_dur >= 4.5 s` → **222 clean FR speakers, 72 F / 150 M**), chunked bounded-RAM FR synthesis (`--fr-chunk-size`, `--clean-cache`, `rejected_fr.jsonl`), distributed `--shard-index`/`--num-shards`, uniform HF Parquet schema (`--embed-audio`), separated `atempo`/`rb` prompt caches, bundled `data/` in non-editable wheel builds, removed dead `data/ref/` pickles, trimmed `get_models.py` default to the 21 active EN models, and switched `gen_en_bank.py` default gate to ATCOSIM-only ASR.
- [x] **End-to-End Downstream ASR Proof, Aviation Metrics & On-the-Fly Augmentation (`v1.5.0`)**: built `tsa/atc_metrics.py` (WER, CER, Digit WER, Callsign Exact/F1), `tsa/torch_augment.py` (`RadioAugment` + `ATCRadioCollator`), `scripts/eval_asr.py`, and `scripts/train_asr_benchmark.py`; proved on Kaggle Tesla T4 GPU (zero real ATCO2/UWB training data, 75.8 min synthetic TSA × 6 epochs) that TSA `full` cuts held-out real **ATCO2 WER `79.5% → 66.8%`** (`-12.7 pts`, Digit WER `-19.2 pts` / `-31.6%` rel, Very Hard `-26.2 pts`), **UWB WER `80.6% → 68.3%`** (`-12.3 pts`, Digit WER `-20.8 pts` / `-34.8%` rel), and verified live end-to-end `generate_dataset.py` + embedded-audio HF Parquet generation.
- [x] **Acoustic Realism, Richer Phraseology & GPU-Batched French Tooling (`v1.6.0`)**: upgraded `tsa/radio4.py` & `tsa/torch_augment.py` with lossy MP3/Opus streaming codecs (`voip_stream`), early PTT release cut-offs, weak-carrier `squelch_chatter` dropouts (`handheld_harsh`), real 2-voice AM co-channel crosstalk (`heterodyne` `interferer` + `ATCRadioCollator`), and `noise_only()` VHF noise/squelch negative clips (`--noise-only-ratio` in `generate_dataset.py`); enriched EN/FR phraseology with 8.33 kHz channel spacing, Mach speeds, EN wind gusts, vertical climb rates, light disfluencies, 1–3 word FR short turns, 101-entry `TTS_RESPELL`, accurate FR `code_switch` tagging, and paired `sample_exchange()` ATCO→Pilot turns; added GPU-batched `fr_quality.asr_batch()`, `scripts/gen_fr_bank.py` (with optional cross-lingual L2 French prompts), and `--lang fr` support in `scripts/ltas_check.py`.

- [x] **Corpus fixes from ASR error analysis (`v1.7.0`)**: split airline telephony (`speed bird`, `aero flot`, `sun express`…), `standby`, untranscribed hesitations (`Utt.hes`), local-language pronunciation of `praha` / `ruzyne` / `brno` / `stefanik`, new `LZIB` (Bratislava) and `YSSY` (Sydney) scenarios with home-base airline mixes.
- [x] **En-route phraseology & streaming ASR pipeline (`v1.8.0`)**: `LKAA` Praha ACC scenario (70 fixes, sector hand-offs, 49 new telephony designators), `Gen._enroute` (level constraints, requested levels, own navigation, ride reports, courtesy talk, contractions), `TSA_SCEN_BOOST`, OmniVoice voice engine, and the `asr/` Nemotron fine-tuning, evaluation and diagnostics toolkit (see *Streaming ASR* above).

### Remaining Limitations & Future Work
- **ASR still far from the ≤ 7 % WER target**: short clips (< 2 s) remain at ~50 % WER on dev; homophones such as `to/two`, `for/four` and `by/bye` persist. Planned next steps: more 1–3 word turns, contextual biasing of callsigns and fixes at decoding time, a phraseology LM for shallow fusion, and English-only non-speech/foreign-language rejection.
- **UWB-only DNSMOS SIG p10 (`2.69` synth vs `1.93` real)**: measured overdrive sweeps confirmed blanket TX clipping harms WER without lowering `SIG p10`; the mixed training pipeline (`40% ATCO2 / 40% UWB / 20% Wild`) compensates via `wild` (`SIG p10 = 1.25`), while isolating UWB-specific worst-10% distortion (e.g., localized RF dropouts) remains optional polish.
- **Additional French voice corpora**: 100% of VoxPopuli FR (15/15 shards → 225 screened / 320 unique speakers) is now cataloged; scaling beyond 225 FR speakers requires adding a second CC0/permissive French speech corpus (e.g., MLS French / Common Voice FR).
- **French intelligibility metric**: general-domain French ASR does not know ATC callsigns — continue tracking phoneme error rate (`per()`) rather than raw WER and enforce strict rejection (`PER > 0.15`) during production generation.
- **GitHub Actions CI activation**: copy `scripts/ci_workflow.yml` to `.github/workflows/ci.yml` after granting `workflow` OAuth scope (`gh auth refresh -s workflow`).
- **French L2 accents in Chatterbox**: currently L2 phonological transfer runs on Piper ONNX (21 EN / 4 FR profiles); extending multi-accent French delivery to neural prompt-based TTS remains future work.

---

## Data Policy & Credits

- **Zero evaluation leakage**: held-out ATCO2 and UWB-ATCC recordings are strictly reserved for objective calibration and never used for training or TTS prompt cloning.
- **ASR branch**: no real speech in training. The UWB-ATCC *train* split serves only for checkpoint selection and lexicon coverage analysis; test splits are evaluation-only.
- **Voices**: [OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0) cloned from [VoxPopuli](https://github.com/facebookresearch/voxpopuli) CC0 speakers; base ASR model [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) under its own licence.
- **Built with**: [Piper](https://github.com/rhasspy/piper) / [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (Perth watermarking preserved), [VoxPopuli](https://github.com/facebookresearch/voxpopuli) (CC0), [DNSMOS P.835](https://github.com/microsoft/DNS-Challenge), and calibrated against ATCO2, UWB-ATCC, and ATCOSIM.

## License

MIT — see [LICENSE](LICENSE).
