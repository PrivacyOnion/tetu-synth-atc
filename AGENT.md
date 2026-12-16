# AGENT.md — Tetu Synth ATC (TSA) Engineering Guide

## Goal
- Generate realistic bilingual (**EN / FR**) synthetic ATC radio speech (controller and pilot) whose acoustic difficulty matches two real reference corpora:
  - **ATCO2**: volunteer SDR VHF feeds, 16 kHz.
  - **UWB-ATCC**: ACC recorder, 8 kHz (G.711 A-law).
- Use it to train a **streaming ASR on 100 % synthetic speech** (`asr/`, branch `asr-nemotron`) that performs well on real radio. Target: WER ≤ 7 % on ATCO2 / UWB-ATCC.
- Output format: `16 kHz`, `16-bit`, mono audio + normalized lowercase transcript (spoken numbers written out; single-token acronyms such as `ils`, `rnp`, `qnh`).

## Validation Principles
- Realism and ASR gains are proven by measurement on held-out real recordings, never by ear alone. Channel difficulty must match real data: neither easier nor harder.
- **Model selection never touches a test split.** ASR checkpoints are chosen on a fixed subset of the UWB-ATCC **train** split; `asr/error_analysis.py` works on that same dev set.
- **ATCOSIM test** is a generalisation check (other speakers and conditions). It is never used for training or selection; a gain on UWB/ATCO2 without a gain on ATCOSIM means overfitting.
- Report the official WER (`wer_pct`, references untouched). `wer_fix_pct` (`asr/atc_norm.SPELLFIX`, typos mined from UWB *train* refs, applied to refs and hyps alike) is secondary.
- **Version policy**: single SemVer (`v1.x.y` in `pyproject.toml`, `tsa/__init__.py`, GitHub Releases). Labels such as `v4.8`, `v5.x` are pre-1.0 internal milestones.

## Hard Constraints
- **No real speech in ASR training.** Real corpora (ATCO2, UWB-ATCC, ATCOSIM) are evaluation-only and are never used as TTS voice prompts. The UWB-ATCC *train* split may serve only for dev selection and lexicon coverage analysis (which fixes, telephony and phrasings TSA lacks), never as training audio or verbatim training text.
- Voice prompts come only from permissive corpora (VoxPopuli CC0).
- Never execute unverified remote code (`torch.hub` with `trust_repo=True`).
- Preserve Chatterbox Perth watermarking (`setuptools<81` inside the dedicated Chatterbox venv).
- Heavy jobs (multi-worker TTS, GPU training/eval) belong on a dedicated GPU machine; on a workstation run one moderate job at a time.

## Architecture Map
1. **Phraseology**
   - `tsa/atc_text.py`: English ICAO grammar, 50 scenarios (francophone airports, European/UK hubs, Praha/Brno/Bratislava, Sydney, Praha ACC en-route `LKAA`), 591 real waypoints + procedural fixes, 176 telephony designators with per-scenario traffic mixes, `Gen._enroute` (level constraints, requested levels, own navigation, hand-offs, ride reports, courtesy talk), `Utt.hes()` (spoken, untranscribed hesitations), `Gen._minimal` (1–4 word callsign-centred turns, `TSA_P_SHORT`), `LOCAL_TTS` (local pronunciation of `praha`, `ruzyne`…), `TSA_SCEN_BOOST`, `GREET_RATE`.
   - `tsa/fr_gen.py`: French ATC (SERA.14035 numbers, Swiss *septante/nonante/huitante*, `TTS_RESPELL`, short turns, `code_switch` tagging).
   - `scripts/audit_text_en.py`, `scripts/audit_text_fr.py`: invariant checks (`--strict` exits 1).
2. **Voices**
   - `tsa/voices.py` + `tsa/gen4.py`: Piper/VITS ONNX with `espeak-ng` IPA L1 transfer (21 EN + 4 FR accent profiles, 412 screened EN speakers).
   - `asr/omni_synth.py`: OmniVoice zero-shot TTS: voice design (gender/age/pitch/accent) and cross-lingual cloning from VoxPopuli prompts in 11 languages (`scripts/build_omni_prompts.py`), ARPAbet overrides for local names, inline ASR round-trip QC (`qc_wer`).
   - `asr/kokoro_synth.py` + `tsa/accent_kokoro.py`: Kokoro-82M with blended voice embeddings; `--p-accent` applies the `voices.ACCENTS_EN` L1 rules to misaki phonemes (L1 from the blended foreign voice, else callsign home / scenario country).
   - `asr/vc_convert.py`: OpenVoice V2 tone-colour conversion of clean synthetic clips onto VoxPopuli speakers (~4.5 clips/s on an A100); multiplies speakers, keeps words, prosody and accent.
   - `asr/knnvc_convert.py`: kNN-VC (WavLM-Large layer-6 frames matched to a real speaker's frames, prematched HiFi-GAN); `--prompts` takes `prompts.jsonl` dirs or `asr/human_twins.py pool` dirs (multi-clip reference sets). WavLM-Large weights: MIT code, pretraining data includes GigaSpeech; check before commercial use.
   - `asr/human_twins.py`: real VoxPopuli EN clips + Kokoro twins of the same sentences for `train_nemotron.py --adv-human`.
   - `asr/chatterbox_synth.py`, `asr/cosyvoice_synth.py`: zero-shot / cross-lingual cloning (good accents, but ~5 clips/min per process; CosyVoice2 runs in its own Python 3.11 venv). `asr/parler_synth.py` is parked (unintelligible output in our setup, ~1× real time).
   - `scripts/cb_batch.py`, `tsa/fr_post.py`, `tsa/fr_quality.py`: French Chatterbox voices, trimming/pacing, PER quality gate.
3. **VHF AM radio channel**
   - `tsa/radio4.py` + `tsa/torch_augment.py`: `Channel(style)(y, rng, role, interferer=None) -> (z, info)` for `atco2`, `uwb`, `wild` (lossy VoIP codecs, early PTT cut-offs, squelch chatter, co-channel crosstalk, noise-only negatives).
4. **Streaming ASR (`asr/`)**
   - `train_nemotron.py`: fine-tunes `nvidia/nemotron-3.5-asr-streaming-0.6b` with HF Transformers (no NeMo); `rnnt_loss.py` is a pure-PyTorch RNN-T loss with a checkpointed time-sliced joint.
   - `lm_decode.py`: exact RNN-T beam search with shallow fusion of a KN n-gram (`--order`, 6 is best) on SentencePiece tokens trained on TSA text (`build` / `dev` grid / `test`), batched (`BatchDecoder`).
   - `avg_ckpt.py`: uniform or weighted averaging of checkpoints; also WiSE-FT interpolation with the pretrained base (`--weights 85,15 runX/best <base snapshot>`).
   - `make_synth.py` (parallel Piper corpus), `eval_asr.py` (ATCO2 / UWB / ATCOSIM at every latency), `atc_norm.py` (normaliser, TSA label conventions `tsa_relabel`, `SPELLFIX`), `error_analysis.py`, `weight_autopsy.py`.
5. **Calibration**
   - `scripts/difficulty.py` (neutral listener: wav2vec2 trained on ATCOSIM only, + DNSMOS), `scripts/ltas_check.py` (200 Hz band LTAS, EN/FR).

## ASR Training Gotchas (each one cost a run)
- **Tokenizer**: use the SentencePiece `tokenizer.model` extracted from the original `.nemo`. The HF tokenizer segments differently, which makes teacher-forced targets near-uniform (~10 nats/token). Ids are identical, so HF decoding stays valid.
- **`layerdrop=0.1`** in the HF config makes ~10 % of batches explode in train mode: set it to 0 on every module.
- **Blank/SOS embedding**: HF's decoder embedding lacks NeMo's `padding_idx=blank`; pin row `blank_token_id` to zero (value and gradient).
- **Scale-aware learning rates**: `joint.head` is ~160× larger than ordinary layers and the tensors feeding it are tiny. With one flat lr, the LSTM predictor memorises the synthetic grammar (e.g. `by → bye`) while the encoder barely moves. Use Muon ×3 on encoder matrices, norms/biases ×0.2 without weight decay, front-end/projectors ×0.2, predictor 5e-6, and freeze the joint.
- **Lookaheads**: train only on the supported set {0, 3, 6, 13}; latency = (lookahead + 1) × 80 ms.
- **Data**: English only (`TSA_EN_ONLY=1`); drop rows with `qc_wer > QC_MAX_WER` (`QC_MAX_WER_ACCENT`, default 0.6, for L1-accented rows); `tsa_relabel` strips Czech courtesy words and maps warszawa/munchen to warsaw/munich, as UWB-ATCC transcripts do; push-to-talk onset clipping (`--p-clip`), random input level (`TSA_GAIN_DB`).
- **RNN-T decoding**: allow up to 10 symbols per 80 ms frame (HF default). The streaming encoder emits bursts at chunk ends; with 2 symbols, ATCO2 greedy WER went from 25.5 % to 39 %.
- **`lm_decode` beam=1 is not greedy**: the frame-synchronous search compares complete paths at each frame exit, so the no-emission path often beats a 2-3 token burst (each token costs probability) and short clips come out empty (48 vs 15 empty on 800 dev clips for HF greedy). That deletion bias is why the length bonus matters (beam 4: 23.8 % → 21.9 % dev WER with bonus 0.5). Compare decoders at their tuned settings, not at beam=1.
- **Many generators on one 40 GB GPU**: Kokoro with inline QC takes ~17 GB, training ~23 GB; CosyVoice processes OOM next to training. In job scripts, never wait with `pgrep -f <pattern>` written in the same command line: it matches itself.
- **Synthetic fine-tuning erodes real-speech robustness**: continuing from run19 on more synthetic data (run21) drifted dev upward; interpolating 0.85 × run19 + 0.15 × base helps with the LM (dev 20.8 → 19.1 %) though greedy gets worse. `--anchor 1e-4` (per-step pull to the base) keeps continued training stable (run22). Averaging a run's own checkpoints did not help.
- **Clip edges**: corpus clips start on the first syllable; without left context the first word ('praha') is often dropped, and without audio after the clip the last frames miss their lookahead. Decode with padding (dev 18.9 → 18.3 %, UWB 80 ms 33.4 → 30.7 %).
- **Where the damage is**: per-layer interpolation with the base (`avg_ckpt.py --rules`) locates the synthetic erosion in encoder layers 0–7: 50 % base there, 100 % fine-tuned in 16–23 is best on dev (17.5 %) and UWB test (−1 pt), slightly worse on ATCOSIM. Select on both dev subsets (`--dev-seed 11` and `12`), not one.
- **Praat can hang**: `Change gender` once spun forever in C code and froze a DataLoader worker (2.5 h at 0 % GPU, no error). `voice_perturb` now runs it through `run_guarded` (fork + timeout). Any new C-extension augmentation in workers needs the same guard.
- **Silent stalls and full disks**: the DataLoader has a timeout (`--loader-timeout`, workers restarted up to 5 times), so a hung worker is visible in the log within minutes. With `--save-evals`, pass `--keep-evals 2`: every step checkpoint is 2.4 GB, and the VM disk filled twice.
- **Decoding next to training**: `lm_decode` halves a batch on CUDA OOM (`oom_split`) instead of crashing; the training job skips its OOM steps on its own.
- **The VM is not storage**: the Colab VM was reclaimed when compute units ran out and `/content` (all synthetic corpora, checkpoints, n-gram LMs) was lost. Copy every best checkpoint and finished corpus off the VM (local download or a private HF repo) as soon as it exists.
- The Nemotron front-end has no feature normalisation, but measured WER is insensitive to input level on real UWB (raw vs peak-normalised: 35.5 % vs 35.6 %).

## Current State (`v1.9.0`)
- **Channel calibration (140 EN voices × 2 draws vs 300 real clips)**: LTAS error 0.45 dB (ATCO2) / 0.96 dB (UWB); neutral-listener WER 79.0 % vs 79.5 % real (ATCO2), 79.6 % vs 80.6 % (UWB); `wild` 75.3 %.
- **Streaming ASR, best checkpoint (run19), real test sets, WER at 560 ms / 80 ms**: greedy ATCO2 25.0 % / 28.5 %, UWB-ATCC 33.8 % / 38.4 %, ATCOSIM 12.2 % / 13.7 %; with beam + TSA LM ATCO2 23.4 % / 26.4 %, UWB-ATCC 30.5 % / 34.4 %, ATCOSIM 11.5 % / 12.4 %; run19 ⊕ base 85/15 + beam 8 + 6-gram (lm 0.15, bonus 0.8): ATCO2 21.9 % / 25.0 %, UWB-ATCC 29.1 % / 33.4 %, ATCOSIM 10.5 % / 11.5 %; plus 0.5 s / 0.3 s −60 dBFS padding (`lm_decode --pad-start/--pad-end`, a live stream has audio around the PTT): ATCO2 22.1 % / 23.9 %, UWB-ATCC 28.2 % / 30.7 %, ATCOSIM 10.5 % / 11.3 % (zero-shot base: 74.2 %, 81.7 %, 42.4 % at 560 ms).
- Per-layer blend run19/base (layers 0–7 50 %, 8–15 85 %, 16–23 100 %) + LM + padding: ATCO2 22.0 % / 24.0 %, UWB-ATCC 27.1 % / 29.6 %, ATCOSIM 11.0 % / 11.8 %. Best dev: run25 (from that blend, layers 0–7 frozen) upper layers 85/15 with the base, pooled dev 17.9 % / 19.3 %; test ATCO2 21.7 % at 560 ms, rest not measured. Synthetic held-out dev is ~3 %.
- **Checkpoints and synthetic corpora above were lost with the Colab VM (2026-12-16)**; everything is reproducible from the code but needs GPU time.
- Training data: Piper (v3/v4), OmniVoice (designed, L1-cloned, 1.8 k-speaker pool), Kokoro (plain and L1-accented), OpenVoice conversions, a little Chatterbox/CosyVoice; ~350 h, all through on-the-fly `radio4`.

## Known Limits & Next Steps
- **ASR gap to target**: the dev set plateaus near 23 % (560 ms) across runs while synthetic dev reaches ~3 %. Pilots carry ~64 % of dev errors (33 % WER vs 12 % for controllers). The synthetic channel is already noisier and wider-band than UWB (estimated SNR median 18 vs 26 dB), so the remaining gap is voice/speaking style, not the channel. Dev WER is ~50 % on clips < 2 s vs ~19 % on clips > 4 s. Homophones (`to/two`, `for/four`, `by/bye`) and some telephony (`aero flot`, `ryan air`, `klm`) remain error-prone; UWB test is ~12 pts harder than the UWB-train dev subset.
- **Next (prepared, not yet run on GPU)**: rebuild the corpora with more speakers (500 VoxPopuli prompts per language), pilot-heavy Kokoro/OmniVoice sets (`TSA_P_PILOT=0.75`), VoxCPM2 cloning and accented voice design; train from the base with the full augmentation stack (`--p-voice --voice-corr --p-vq --p-art --llrd 0.9 --p-fly 0.8 --dev-seeds 11,12`); then `blend_search.py`, the 6-gram LM, and dev + test.
- **Next**: more 1–3 word turns; more L1-cloned voices; contextual biasing of callsigns/fixes and a phraseology LM at decoding time; rejection of non-English speech.
- **UWB worst-case distortion**: synthetic DNSMOS SIG p10 2.69 vs 1.93 real; covered for now by the `wild` style (1.25).
- **French voice pool**: 222 clean VoxPopuli FR speakers (all 15 shards screened); more needs another permissive French corpus.
- **CI**: `scripts/ci_workflow.yml` is ready to move to `.github/workflows/ci.yml` once the `workflow` OAuth scope is granted.
