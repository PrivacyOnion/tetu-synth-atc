# AGENT.md — Tetu Synth ATC (TSA) Engineering Guide

## Goal
- Generate realistic bilingual (**EN / FR**) synthetic ATC radio speech (controller & pilot) to train `wav2vec2` ASR models, matching the acoustic difficulty of two real reference corpora:
  - **ATCO2**: volunteer SDR VHF feeds, 16 kHz.
  - **UWB-ATCC**: ACC tower recorder, 8 kHz (G.711 A-law).
- Output format: `16 kHz`, `16-bit`, mono WAV + normalized lowercase transcript (spoken numbers written out, single-token acronyms such as `ils`, `rnp`, `qnh`).

## Validation Principles
- Realism is proven through quantitative measurement against held-out real recordings, never by ear alone. Target listening difficulty must match real data: neither easier nor harder.
- **Version Policy**: TSA uses a single SemVer version (`v1.x.y` in `pyproject.toml`, `tsa/__init__.py`, and GitHub Releases). Historical labels (`v4.8`, `v5.1`, `v5.2`) refer only to pre-1.0 internal development milestones.
- ASR models are used strictly as intelligibility measurement instruments.

## Hard Constraints
- Held-out evaluation clips (`$TSA_EVAL_DIR/*.parquet`: ATCO2 and UWB-ATCC) are reserved exclusively for measurement. They must **never** enter training data or be used as TTS voice prompts.
- Never execute unverified remote code (`torch.hub` with `trust_repo=True`).
- Preserve Chatterbox Perth watermarking (keep `setuptools<81` inside the dedicated Chatterbox venv).
- On limited CPU hardware (no GPU), do not run two heavy jobs concurrently (Chatterbox, ASR, DNSMOS).
- Run Hugging Face models offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`) unless explicitly downloading a new model.

## Architecture Map
1. **Phraseology**
   - `tsa/atc_text.py`: English ICAO grammar, callsigns, 47 real European/francophone airport scenarios (513 unique waypoints + procedural 5-letter fixes), 76 airlines, 8.33 kHz spacing, Mach speeds, gusts, climb rates, per-segment code-switching (`Utt.segments()`), paired `sample_exchange()`, and special-case exchanges.
   - `tsa/fr_gen.py`: French ATC (SERA.14035 numbers, Swiss *septante/nonante/huitante*, 101-entry `TTS_RESPELL`, `<= 2` TTS commas, 27 francophone airports, procedural 5-letter fixes, 8.33 kHz, Mach speeds, short 1–3 word turns, `code_switch` tagging, paired `sample_exchange()`, special cases).
   - `scripts/audit_text_fr.py` & `scripts/audit_text_en.py`: automated bilingual invariant checks (`--strict` exits 1 on violations).
2. **Voices & Phonological Transfer**
   - `tsa/voices.py` + `tsa/gen4.py`: Piper/VITS ONNX, `espeak-ng` IPA phonemization, 21 EN + 4 FR L2 accent profiles constrained to calibrated voice inventories, 412 screened English speakers (`data/speakers.json`).
   - `scripts/cb_batch.py`: Chatterbox Multilingual (24 kHz, GPU/CPU auto-detect, resumable JSONL) using 222 clean screened VoxPopuli FR (CC0) prompts (`data/vox_refs2.csv` / `scripts/select_refs.py`, 320 unique speakers across all 15/15 shards, 72 F / 150 M, bounded `art_rate <= 9.0`, `t20 <= 85 ms`).
   - `tsa/fr_post.py`: `pyworld` DIO + centroid trimming, truncation detection, unvoiced breath replacement (50–200 ms pauses at `-70 dBFS`), `ffmpeg atempo` syllable-rate pacing.
   - `tsa/fr_quality.py`: offline GPU/CPU-batched French ASR (`bofenghuang/asr-wav2vec2-ctc-french`, `asr_batch()`), `espeak` phoneme error rate (PER), alias-folded WER, DNSMOS P.835.
3. **Physical VHF AM Radio Channel**
   - `tsa/radio4.py` + `tsa/torch_augment.py`: `Channel(style)(y, rng, role, interferer=None) -> (z, info)` for `atco2`, `uwb`, and `wild` (incl. lossy VoIP codec, early PTT cut-offs, `squelch_chatter`, real 2-voice `heterodyne` crosstalk, and `noise_only()` VHF negatives), plus on-the-fly PyTorch/HF `RadioAugment` and `ATCRadioCollator`.
   - `tsa/atc_metrics.py`, `scripts/eval_asr.py`, `scripts/train_asr_benchmark.py`: aviation-domain ASR evaluation (WER, CER, Digit WER, Callsign Exact/F1) and end-to-end fine-tuning ablation harness.
   - `scripts/generate_dataset.py`: production bilingual CLI with strictly speaker-disjoint `train/val` splits, `--noise-only-ratio`, resumable JSONL, GPU-batched strict PER gate, and Parquet export.
   - Stages: PTT-gated cockpit/room scene → boom mic + LTAS-calibrated `voice_eq` + feed-forward ALC + asymmetric `tanh`/hard clip + TX filter → AM carrier modulation + key ramps + fading + RF AWGN (CNR) → SDR/narrow IF + envelope detector + carrier-driven AGC + coupling high-pass + squelch + 50 Hz hum → 16 kHz peak-normalized (ATCO2) or 511-tap Kaiser FIR 8 kHz + G.711 A-law (UWB).
4. **Calibration & Lots**
   - `scripts/difficulty.py STYLE [json_overrides] [draws]`: neutral listener (`wav2vec2` fine-tuned on ATCOSIM only) + DNSMOS on 140-voice English bank.
   - `scripts/ltas_check.py STYLE [json_overrides] [--lang en|fr]`: 200 Hz band speech LTAS (`300–3700 Hz`) real vs synthetic (supports EN `enbank` & FR `frbank` via `scripts/gen_fr_bank.py`).
   - `scripts/run_lot.py voices|repost|final TAG EN_TAG N_FR RECIPE_JSON`: decoupled 3-phase bilingual lot runner.

## Current State (`v1.6.0`)
- **Frozen EN voice baseline**: pre-1.0 `v4.8` English voices (`tsa/gen4.py`) remain untouched unless justified by measurement.
- **LTAS alignment (verified on Kaggle CPU)**: `0.45 dB` mean error (ATCO2) and `0.96 dB` (UWB) via `voice_eq`.
- **Neutral listener calibration (140 EN voices × 2 draws)**:
  - ATCO2: `79.0%` WER vs `79.5%` real; `61%` vs `63%` very hard; median BAK `2.21` vs `2.07`.
  - UWB (`bad=0.20` verified): `79.6%` WER vs `80.6%` real; `62%` vs `60%` very hard; BAK `[1.87, 2.85, 3.73]` vs `[1.83, 2.99, 3.73]`.
  - Wild (OOD generalization): `75.3%` WER (`p25=57%`), `61%` very hard, SIG `[1.25, 3.20, 3.53]`, BAK `[1.15, 2.10, 3.46]`.
- **Downstream ASR benchmark (Kaggle Tesla T4 GPU, 75.8 min synthetic EN TSA × 6 epochs `RadioAugment`, zero real ATCO2/UWB train data)**:
  - Held-out real **ATCO2** (`n=294`): WER `79.48% → 66.79%` (`-12.7 pts`), CER `55.12% → 39.79%`, Digit WER `60.90% → 41.67%` (`-31.6%` rel), Very Hard `63.27% → 37.07%`, Callsign F1 `4.15% → 13.34%` (`15.35%` in `no_wild`).
  - Held-out real **UWB-ATCC** (`n=277`): WER `80.64% → 68.34%` (`-12.3 pts`), CER `56.44% → 42.04%`, Digit WER `59.56% → 38.81%` (`-34.8%` rel), Very Hard `59.57% → 35.02%`, Callsign F1 `3.05% → 9.90%` (`11.35%` in `no_wild`).
  - Clean TTS ablation (`clean_only`, no `radio4`): only `76.46%` ATCO2 WER / `78.22%` UWB WER (and regressed UWB Digit WER to `62.91%`), empirically proving the value of `radio4` + `wild`.
- **Chatterbox recipe**:
  ```json
  {"exag":[0.3,0.4],"cfg":[0.45,0.55],"temp":0.7,"fast":1.2,"p_fast":0.3,"cfg_fast":[0.55,0.65],"p_female":0.35,"per_max":0.15}
  ```

## Known Limits & Next Steps
- **UWB-only DNSMOS SIG p10**: synthetic `2.69` vs real `1.93`; overdrive sweep showed blanket TX clipping increases WER (`83.6–86.9%`) without lowering `SIG p10`, so UWB defaults stay locked and `wild` (`SIG p10=1.25`) covers harsh distortion tails.
- **French voice pool**: 100% of VoxPopuli FR (all 15/15 shards, 52,260 segments) screened and merged with bounded filter-aware ranking (`art_rate <= 9.0`, `t20 <= 85 ms`, `seg_dur >= 4.5 s`) — **222 clean screened radio-like speakers (72 F / 150 M, 4.11× baseline)** out of 320 unique speakers.
- **French intelligibility metric**: general French ASR does not know ATC callsigns — track `per()` (phoneme error rate), not raw WER, and enforce strict rejection (`PER > 0.15`) during full-scale generation.
- **CI workflow**: `scripts/ci_workflow.yml` ready to move to `.github/workflows/ci.yml` once `gh auth refresh -s workflow` is authorized.
