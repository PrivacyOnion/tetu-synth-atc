# Tetu Synth ATC (TSA)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Languages](https://img.shields.io/badge/Languages-EN%20%2F%20FR-0ea5e9)
![Version](https://img.shields.io/badge/Version-v1.9.0-16a34a)
![License](https://img.shields.io/badge/License-MIT-f59e0b)

**Tetu Synth ATC (TSA)** is a bilingual (**English / French**) synthetic Air Traffic Control (ATC) radio speech generator built for training and evaluating speech recognition (ASR) models. The `asr-nemotron` branch uses it to train a **streaming ASR on 100 % synthetic speech** (see [Streaming ASR](#streaming-asr-trained-on-100-synthetic-speech-asr-nemotron-branch-work-in-progress)).

### Why TSA?
- **Zero LLM hallucinations**: deterministic stochastic grammar grounded in real European airports, ICAO/SERA phraseology, and automated 10-invariant text auditing.
- **Physically coherent VHF AM channel**: single end-to-end radio chain (cockpit acoustics, ALC pumping, AM envelope, fading, RF noise, SDR/G.711 A-law) instead of ad-hoc augmentation cocktails.
- **Objectively calibrated, zero data leakage**: difficulty and spectral tilt are measured quantitatively against held-out real recordings (**ATCO2** 16 kHz & **UWB-ATCC** 8 kHz) that never enter training or voice cloning.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["1. Phraseology\natc_text.py / fr_gen.py"] --> B["2. Accents & TTS\nEN: Piper ONNX (21 L2) + OmniVoice\nFR: Chatterbox 24 kHz"]
    B --> C["3. FR Cleanup & Gate\nfr_post.py / fr_quality.py\nPER <= 15% (<= 3 tries)"]
    C --> D["4. VHF AM Channel\nradio4.py\nATCO2 16k / UWB 8k / Wild OOD"]
    D --> E["5. Calibration\ndifficulty.py / ltas_check.py\nNeutral ASR · LTAS · DNSMOS"]
    E -. Closed-loop tuning .-> D
```

### Core Components

1. **Deterministic Bilingual Phraseology (`tsa/atc_text.py`, `tsa/fr_gen.py`)**
   - **50 real scenarios** (French-speaking airports, European/UK hubs, Praha/Brno/Bratislava, Sydney and the Praha ACC en-route sector) with authentic runways, **591 real ICAO waypoints/VORs** plus procedural 5-letter fixes, authentic ATC units, en-route phraseology, local greetings, and realistic VHF frequency bands (`gnd 121–122 MHz`, `twr 118–120 MHz`, `ctl 124–136 MHz`, including **8.33 kHz** European channel spacing).
   - **176 airline telephony designators** (scenario-specific traffic mixes), General Aviation registrations across 18 country prefixes with realistic abbreviation (`F-GABC → F-BC`), helicopters, realistic callsign placement (controller first, pilot readback last), Mach speeds, EN wind gusts, vertical climb rates, light disfluencies, 1–3 word short turns, paired coherent exchanges (`sample_exchange()`), and minority special-case exchanges (self-corrections, blocked/stepped-on calls, *pan pan*, minimum fuel).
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

---

## Radio Channel Calibration (`v1.3.0`)

The simulated radio is checked against real recordings (**ATCO2**, **UWB-ATCC**) with numbers, not by ear. The aim is to **match how hard real radio is** (including the worst transmissions), not to make it clean.

Method: a 140-voice English bank (280 clips) vs 300 real clips per corpus.
- **LTAS error**: mean spectral difference (dB) between synthetic and real speech, 300–3700 Hz. Lower = closer tilt.
- **Neutral listener WER**: a wav2vec2 model trained on ATCOSIM only, which has never heard ATCO2 or UWB radio. Synthetic audio should be as hard for it as real audio.

| Channel profile | LTAS error | Neutral listener WER (synthetic / real) | Very hard clips, ≥ 80 % WER (synthetic / real) |
|---|---:|---:|---:|
| **ATCO2** (16 kHz SDR) | 0.45 dB | 79.0 % / 79.5 % | 61 % / 63 % |
| **UWB-ATCC** (8 kHz, `bad=0.20`) | 0.96 dB | 79.6 % / 80.6 % | 62 % / 60 % |
| **`wild`** (out-of-domain mix) | – | 75.3 % | 61 % |

DNSMOS P.835 distributions (speech clarity SIG, background BAK) also match closely, except the worst UWB speech distortion (SIG p10 2.69 synthetic vs 1.93 real), which the harsher `wild` profile covers (SIG p10 1.25). Scripts: `scripts/ltas_check.py`, `scripts/difficulty.py`.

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
| run5: run4 continued on more cloned voices | 30.4 % | 26.6 % | 43.5 % | 38.6 % | 13.1 % |
| run15: + Kokoro voices, VTLP/EQ/tempo, EMA, frozen predictor, FastEmit | 29.4 % | 25.5 % | 40.1 % | 34.7 % | 12.1 % |
| **run19**: + L1 accents, voice conversion, en-route phraseology, 3000 steps | **28.5 %** | **25.0 %** | **38.4 %** | **33.8 %** | 12.2 % |
| run19 + beam search with TSA phraseology LM (`asr/lm_decode.py`) | 26.4 % | 23.4 % | 34.4 % | 30.5 % | 11.5 % |
| run19 ⊕ base (85/15 weight interpolation) + beam 8, 6-gram LM | 25.0 % | **21.9 %** | 33.4 % | 29.1 % | **10.5 %** |
| **… + 0.5 s / 0.3 s low-level padding around each clip** | **23.9 %** | 22.1 % | **30.7 %** | **28.2 %** | **10.5 %** |
| per-layer interpolation (layers 0–7 50 %, 8–15 85 %, 16–23 100 % run19) + LM + padding | 24.0 % | 22.0 % | **29.6 %** | **27.1 %** | 11.0 % |

Latency = (lookahead + 1) × 80 ms; one checkpoint serves every latency. ATCO2 = public 1 h test set (`Jzuluaga/atco2_corpus_1h`, 871 clips); UWB = `Jzuluaga/uwb_atcc` test split (2,822 clips). Rows without "beam" are greedy decoding. The first LM row uses a 4-gram on SentencePiece tokens trained on TSA text only (lm_weight 0.1, length bonus 0.5, beam 4); the last row a 6-gram on 1 M TSA utterances (lm_weight 0.15, length bonus 0.8, beam 8), all tuned on the dev set. "⊕ base" is WiSE-FT-style weight interpolation, 0.85 × run19 + 0.15 × the pretrained base (`asr/avg_ckpt.py`): it is slightly worse with greedy decoding but better with the LM, because synthetic fine-tuning erodes real-speech robustness the base still has. "Padding" (`--pad-start 0.5 --pad-end 0.3 --pad-db -60`) puts −60 dBFS noise before and after each test clip: corpus clips start on the first syllable and stop on the last, whereas a live stream always has audio around the push-to-talk. The leading pad recovers initial words ("praha …" was the most deleted word on dev), and the trailing pad gives the last frames their full lookahead, which matters most at 80 ms.
Per-layer interpolation (`avg_ckpt.py --rules`): sweeping which encoder blocks go back toward the base showed that the damage of synthetic fine-tuning sits in the low layers. Putting layers 0–7 (and the subsampling front-end) halfway back to the base while keeping layers 16–23 fully fine-tuned lowers dev WER from 18.3 % to 17.5 % (second dev subset 19.0 → 18.4 %) and UWB test by 1 point, but ATCOSIM gets 0.4 points worse, so it is not a uniform win. Continuing from that blend with the low layers frozen (`--freeze-layers 8`, run25) and interpolating its upper layers 85/15 with the base gives the best dev so far (17.9 % / 19.3 % at 560 / 80 ms, both dev subsets pooled); its test run was cut short (ATCO2 560 ms: 21.7 %).
¹ ATCOSIM test (`Jzuluaga/atcosim_corpus`) is a generalisation check: different speakers and recording conditions, never used for training or checkpoint selection. The base → run5 gain there (42.4 → 13.1 %) shows the improvement is not specific to UWB/ATCO2.

### Recipe

- **Base model:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (cache-aware FastConformer + RNN-T, 600 M params), fine-tuned in plain PyTorch + 🤗 Transformers (no NeMo), with a pure-PyTorch RNN-T loss (`asr/rnnt_loss.py`, checked against torchaudio to 1e-6) and a time-sliced, checkpointed joint so memory does not scale with the 13 k vocabulary.
- **Voices:** Piper/VITS (rule-based L2 accents) + [OmniVoice](https://github.com/k2-fsa/OmniVoice) zero-shot TTS (`asr/omni_synth.py`): voice design (gender/age/pitch/English accent) and cross-lingual cloning from ~800 VoxPopuli CC0 speakers in 11 languages (cs, sk, pl, hu, ro, de, nl, fr, it, es, accented en), which carries the speaker's L1 accent into English. Each OmniVoice utterance is checked by an ASR round trip (`qc_wer`, ~75 % kept).
- **More voices (100 % synthetic):** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0, `asr/kokoro_synth.py`) with blended voice embeddings and L1 accents applied to its phonemes (`tsa/accent_kokoro.py` reuses the TSA accent rules: w→v, th-stopping, final devoicing, trilled r, stress shift …); OpenVoice V2 voice conversion of existing clean clips onto ~1.8 k VoxPopuli CC0 speakers in 16 languages (`asr/vc_convert.py`); kNN-VC (`asr/knnvc_convert.py`, [bshall/knn-vc](https://github.com/bshall/knn-vc), MIT) which rebuilds a synthetic clip from a real speaker's WavLM frames (reference sets of ~70 s per speaker from `asr/human_twins.py pool`), so timbre and micro-prosody come from real speech, not from the TTS; Chatterbox and CosyVoice2 cross-lingual cloning (`asr/chatterbox_synth.py`, `asr/cosyvoice_synth.py`, slow, small corpora). [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0, `asr/voxcpm_synth.py`, `pip install -e ".[voxcpm]"`): VoxPopuli CC0 cloning, cloning with a style instruction ("fast and clipped", "tense, hurried") and voice design from a text description with an L1 accent; written without GPU access, so smoke-test it first (`--dry-run` tests the pipeline without the model). `asr/parler_synth.py` (Parler-TTS) exists but is parked: unintelligible output in our setup and only ~1× real time.
- **Human-vs-TTS adversary (`--adv-human`):** `asr/human_twins.py pool` takes real English VoxPopuli clips (native and accented) with their transcripts; `twins` synthesises the *same sentences* with Kokoro. A gradient-reversal classifier sees only these pairs (same channel and augmentations, no ASR loss), so the only thing it can learn is human vs TTS, and the encoder is pushed to drop TTS-only cues instead of language or topic. `--p-human` sets the share of pairs in the stream.
- **Decoding:** `asr/lm_decode.py` is an exact frame-synchronous RNN-T beam search (blank-to-advance, prefix merging in log space, up to 10 symbols per 80 ms frame) with shallow fusion of a Kneser-Ney n-gram (4–6) over SentencePiece tokens trained on TSA text, and a length bonus. Dev WER (UWB train subset, 560 ms) for run19: greedy 23.3 → beam 4 + 4-gram 21.4 → beam 8 20.8 → 5-gram 20.0; with the 85/15 base interpolation 19.0 (5-gram) and 18.9 (6-gram). Averaging run19's own checkpoints (steps 1500–3000) did not help (20.9).
- **Text:** TSA v1.8 adds an en-route sector (Praha ACC, `LKAA`) with real fixes, neighbouring-sector hand-offs, a central-European/cargo/charter airline mix and en-route phraseology ("reach … by", requested level, own navigation, ride reports, courtesy talk). Scenario weights can be changed with `TSA_SCEN_BOOST`.
- **Text since v1.8:** spontaneous layer (fillers spoken but not labelled, restarts, self-corrections, `TSA_P_DISFL`); Czech courtesy words spoken but not labelled and English exonyms (warsaw, munich), as in UWB-ATCC transcripts; en-route phrase families found missing by a coverage audit against dev references (pilot frequency readbacks without "decimal" or the leading "one", bare sector names, "radar contact" + instruction, bare "level", abbreviated callsigns, paired controller/pilot turns, crossing restrictions, rate clauses).
- **Training (`asr/train_nemotron.py`):** multi-latency (lookahead sampled from {0, 3, 6, 13}), long-form concatenation up to 20 s, speed perturbation, SpecAugment, on-the-fly `radio4`, push-to-talk onset/offset clipping, random input level (−42…−12 dBFS), English only. Since run15 also: VTLP and spectral-tilt EQ in the mel domain, pitch-preserving tempo with within-utterance rate drift (`--p-tempo`, `--tempo-vary`), EMA of the weights (`--ema`), the LSTM predictor frozen (`--dec-freeze-frac`), FastEmit (`--fastemit`) against deletions at 80 ms, and an optional TTS-corpus adversarial loss with gradient reversal (`--adv-engine`; it stays near chance once the radio channel is applied, so its effect is small), and `--anchor` (decoupled L2-SP: after each step the weights are pulled toward the pretrained base by a fixed fraction; run22 = run19 ⊕ base continued with `--anchor 1e-4` keeps dev stable instead of drifting, as run21 without it did). `--freeze-layers N` keeps encoder layers 0…N−1 at their starting values (in eval mode), and `--p-voice` applies a Praat 'Change gender' speaker perturbation (formant shift, pitch median 85–270 Hz, pitch range) to the clean voice before the radio channel; each call runs in a forked child with a hard timeout because Praat can hang on rare clips. `--voice-corr` makes that share of draws pick a pitch that follows the formant shift, as in real speakers, and `--p-vq` adds voice-quality perturbations that neural TTS lacks: MNRU speech-correlated noise (ITU-T P.810, Q 12–26 dB) that roughens the harmonics, a 3–9 Hz pitch tremor, and a slow loudness drift (mic distance, head turns). `--p-art` adds receiver artifacts after the channel (impulsive crackle, squelch dropouts, an unlabelled background talker at −12…−25 dB, a whistle); `--style-w` sets the atco2/uwb/wild channel mix; `--llrd 0.9` gives encoder layer i the learning rate × 0.9^(23−i), a softer form of `--freeze-layers`; `--dev-seeds 11,12` selects checkpoints on two pooled dev subsets. `asr/blend_search.py` searches per-zone interpolation with the base (subsampling, layers 0–7, 8–15, 16–23, rest) in memory, scoring each candidate with the LM decoder on pooled dev, and saves the winner. `TSA_P_PILOT` sets the share of pilot turns in generated text (default 0.5). Robustness: a data worker that stops producing batches for `--loader-timeout` seconds (default 600) is killed and the workers restarted instead of stalling the run; `--keep-evals N` keeps only the N latest step checkpoints; `lm_decode.py` splits a batch in halves on CUDA out-of-memory, so it can share the GPU with a training job.
- **Optimiser (from a weight-space autopsy of run3, `asr/weight_autopsy.py`):** Muon (×3 lr) on the encoder matrices; AdamW for everything else with scale-aware groups: norms and biases ×0.2 with no weight decay; front-end and projectors ×0.2; the LSTM predictor at 5e-6 so it does not memorise the synthetic grammar; the joint head frozen. Also needed: HF's decoder embedding has no `padding_idx`, so the blank/SOS row is pinned to zero by hand, and HF's `layerdrop=0.1` must be disabled.

### Evaluation protocol

- `asr/eval_asr.py`: same ATC normaliser (`asr/atc_norm.py`) on references and hypotheses, aviation metrics from `tsa/atc_metrics.py`. `wer_pct` uses the official references untouched. `wer_fix_pct` additionally corrects 33 unambiguous typos (e.g. `squak`, `singapoore`) on **both** sides; the typos were mined from the UWB-ATCC *train* references only.
- Checkpoints are selected on a fixed subset of the UWB-ATCC **train** split, never on a test split. `asr/error_analysis.py` gives per-word deletions, insertions and substitutions plus WER by clip duration on that dev set.

### Reproduce (one GPU with ≥ 24 GB, e.g. A100)

```bash
pip install -e ".[tts,asr,omni]"
python scripts/get_models.py                              # Piper voices
# real evaluation sets (evaluation only) -> $TSA_EVAL_DIR as atco2.parquet / uwb_test.parquet / atcosim_test.parquet:
#   Jzuluaga/atco2_corpus_1h, Jzuluaga/uwb_atcc (test split), Jzuluaga/atcosim_corpus (test split)
python scripts/build_omni_prompts.py --per-lang 80 --out prompts
TSA_SCEN_BOOST=LKAA:2 python asr/omni_synth.py --out synth/omni --num 12000 --prompts prompts --fr-keep 0
python asr/make_synth.py --out synth/piper --num 20000 --renders 2 --keep-clean --fr-keep 0.05
TSA_EN_ONLY=1 python asr/train_nemotron.py \
  --train 'synth/piper/manifest.w*.jsonl:1.0,synth/omni/manifest.jsonl:2.5' \
  --out runs/r1 --steps 1200 --warmup 100 --lr 5e-5 --p-clip 0.25 --p-concat 0.15 --eval-every 200
TSA_EVAL_DIR=./evaldata python asr/eval_asr.py --model runs/r1/best --corpora atco2,uwb,atcosim --lookahead 6,0
```

### Data policy for this branch

- No real speech is used for training. Real audio (ATCO2, UWB-ATCC, ATCOSIM) is used for evaluation only.
- The UWB-ATCC **train** split is used for two things, and its audio is never trained on:
  - checkpoint selection (dev);
  - lexicon coverage analysis: which fixes, airline telephony and phrasings TSA was missing.
- Test splits are never used for any decision.
- The phraseology coverage audit compared phrase *families* (n-grams, utterance structures) of the generator with the dev references; no dev sentence was copied into the generator.
- Voice prompts for cloning and conversion are VoxPopuli (CC0) parliament speech, never ATC audio.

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
│   ├── eval_asr.py           # Legacy wav2vec2 evaluator (current one: asr/eval_asr.py)
│   ├── train_asr_benchmark.py# Legacy wav2vec2 fine-tuning harness (superseded by asr/)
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
│   └── weight_autopsy.py     # Fine-tuned vs base weight-space diagnostics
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
| Real evaluation sets | `Jzuluaga/atco2_corpus_1h`, `Jzuluaga/uwb_atcc`, `Jzuluaga/atcosim_corpus` | `asr/eval_asr.py` (evaluation only) | Hugging Face datasets (test splits) |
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
| `TSA_P_SHORT` | `0.06` | Probability of a minimal callsign-centred English turn |
| `TSA_SCEN_BOOST` | – | English scenario weight multipliers, e.g. `LKAA:2,LKPR:1.3` |
| `TSA_EN_ONLY` | `0` | `1` = drop non-English rows in `asr/train_nemotron.py` |
| `TSA_GAIN_DB` | `-42,-12` | Random active-speech RMS range (dBFS) during ASR training |
| `QC_MAX_WER` | `0.35` | Drop synthetic utterances whose TTS round-trip WER exceeds this |

> **Hardware tip**: `cb_batch.py` automatically uses CUDA when available and falls back to CPU. On limited CPU-only hardware, avoid running two heavy jobs concurrently (Chatterbox, ASR scoring, DNSMOS).

---

## Output Format

- **Audio**: `WAV`, `16 kHz`, `16-bit PCM`, mono.
- **Transcript**: lowercase words without punctuation, spoken numbers written out (`niveau cent vingt`, `one two zero`), acronyms as single tokens (`ils`, `rnp`, `qnh`).
- **Metadata**: JSON sidecar with speaker/accent details, speaking rate, PER, aircraft scene, ALC gain reduction, CNR, fading, and recorder profile.

---

## Known Limitations & Roadmap

### Changelog
- **v1.9.0** – 36 more telephony designators heard in European airspace (`contract`, `fraction`, `tom jet`, `cargolux`…), minimal callsign-centred turns (`TSA_P_SHORT`), English sector names in LKAA hand-offs, Czech greetings kept rare.
- **v1.8.0** – Praha ACC en-route sector (`LKAA`) and en-route phraseology, 49 new telephony designators, `TSA_SCEN_BOOST`, OmniVoice voice engine, `asr/` streaming-ASR toolkit.
- **v1.7.0** – fixes from ASR error analysis: split telephony (`speed bird`, `aero flot`…), `standby`, untranscribed hesitations, local pronunciation of `praha`/`ruzyne`/`brno`/`stefanik`, `LZIB` and `YSSY` scenarios.
- **v1.6.0** – lossy streaming codecs, early PTT cut-offs, squelch chatter, real 2-voice co-channel crosstalk, noise-only negative clips; Mach speeds, gusts, climb rates, disfluencies, paired ATCO→pilot exchanges; GPU-batched French QC.
- **v1.5.0** – aviation metrics (`tsa/atc_metrics.py`), on-the-fly `RadioAugment`, embedded-audio Parquet export.
- **v1.4.x** – full VoxPopuli FR screening (222 clean French voices), L2 accent routing fix, stratified speaker-disjoint splits, sharded generation.
- **v1.3.x** – quantitative channel calibration against ATCO2/UWB (table above), leakage and DSP hardening.
- **v1.0–v1.2** – packaging, tests, production CLI, `wild` OOD channel, European geography.

### Remaining Limitations & Future Work
- **ASR still far from the ≤ 7 % WER target**: short clips (< 2 s) remain at ~50 % WER on dev; homophones such as `to/two`, `for/four` and `by/bye` persist. Planned next steps: more 1–3 word turns, contextual biasing of callsigns and fixes at decoding time, a phraseology LM for shallow fusion, and English-only non-speech/foreign-language rejection.
- **UWB worst-case distortion**: synthetic UWB DNSMOS SIG p10 is `2.69` vs `1.93` real; the `wild` style (`SIG p10 = 1.25`) covers the harshest cases for now.
- **Additional French voice corpora**: 100% of VoxPopuli FR (15/15 shards → 225 screened / 320 unique speakers) is now cataloged; scaling beyond 225 FR speakers requires adding a second CC0/permissive French speech corpus (e.g., MLS French / Common Voice FR).
- **GitHub Actions CI activation**: copy `scripts/ci_workflow.yml` to `.github/workflows/ci.yml` after granting `workflow` OAuth scope (`gh auth refresh -s workflow`).
- **French L2 accents in Chatterbox**: currently L2 phonological transfer runs on Piper ONNX (21 EN / 4 FR profiles); extending multi-accent French delivery to neural prompt-based TTS remains future work.

---

## Data Policy & Credits

- **Zero evaluation leakage**: held-out ATCO2 and UWB-ATCC recordings are strictly reserved for objective calibration and never used for training or TTS prompt cloning.
- **ASR branch**: no transcribed real speech in training. Real VoxPopuli CC0 speech (parliament, no ATC) is used only unlabelled: as the human class of the `--adv-human` adversary and as kNN-VC reference sets. The UWB-ATCC *train* split serves only for checkpoint selection and lexicon coverage analysis; test splits are evaluation-only.
- **Voices**: [OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0) cloned from [VoxPopuli](https://github.com/facebookresearch/voxpopuli) CC0 speakers; base ASR model [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) under its own licence.
- **Built with**: [Piper](https://github.com/rhasspy/piper) / [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (Perth watermarking preserved), [VoxPopuli](https://github.com/facebookresearch/voxpopuli) (CC0), [DNSMOS P.835](https://github.com/microsoft/DNS-Challenge), and calibrated against ATCO2, UWB-ATCC, and ATCOSIM.

## License

MIT — see [LICENSE](LICENSE).
