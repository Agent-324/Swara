# Voice transfer research: English ↔ Malayalam calls

Status: decision memo, research only. Sources were read on 2 January 2027 in one pass. No model was downloaded or run for this memo. Swara figures come from [tts/README.md](../tts/README.md) and [phase1.md](phase1.md). Other figures are as reported by the cited publisher. "Unknown" means this pass found no primary source.

## Decision

- Keep DhVaani-0.5 as the live renderer for now. No alternative has public evidence of better zero-shot similarity or better Malayalam intelligibility on Swara-like input.
- The measured backlog is probably caused by the duration policy before model speed. Swara never requests output shorter than the source phrase and requests up to 1.65× for Malayalam (see the renderer section). Confirm this with the decomposition below before changing models. A faster or streaming model cannot remove a backlog caused by output longer than its input.
- Run one offline A/B next: the current DhVaani path against Maya 2 Native cross-lingual cloning. Use matched references, fixed translations and blinded native listeners. Maya is the only candidate found that is open-weight, permissively licensed and streaming, and that lists English, Malayalam, Hindi and Tamil. Its cloning quality is unreported. Its documented memory use exceeds the 8 GB laptop GPU.
- Licensing: DhVaani and Dhee-Indic-F5 are CC BY-NC 4.0, so commercial use needs separate terms. IndicF5 metadata says MIT, but the Dhee card says the IndicF5 lineage carries non-commercial data terms. Get a legal reading before relying on either.

## Requirements used

- Zero-shot transfer from a few seconds of the current caller's phrase, with no enrolment.
- English and Malayalam in both directions, with Hindi and Tamil noted.
- Speaker identity, emotion and prosody carried across languages.
- Intelligible speech, especially negations, numbers and names.
- First audio and sustained throughput on one GPU shared with ASR and translation.
- Self-hosting, so caller audio stays on infrastructure Swara controls.

## Candidates: languages, access and runtime

| Model | en | ml | hi | ta | Cloning input | License and access | Output mode | Reported hardware |
|---|---|---|---|---|---|---|---|---|
| DhVaani-0.5, current [1] | Yes | Yes, listed in the "mid" resource tier | Yes | Yes | Clean single-speaker 3–10 s clip plus transcript | CC BY-NC 4.0, gated: accept terms | Whole utterance, flow matching, `num_step` 16 for quality or 8 for speed | None on card. 123M-parameter ZipVoice base, 491 MB weights |
| Dhee-Indic-F5 [3] | Indian English | Yes | Yes | Yes | 3–10 s clip plus exact transcript | CC BY-NC 4.0, not gated. Commercial terms by contact | Whole utterance | None on card |
| IndicF5 [4] | Not listed | Yes | Yes | Yes | Clip plus transcript | MIT in metadata, gated. Lineage disputed by [3]. The card now recommends Indic-Speak instead | Whole utterance | None on card. 0.4B parameters |
| Maya 2 Native [6] | Yes | Yes | Yes | Yes | 3–10 s clip, exact transcript and its language. Reference and output languages may differ | Apache-2.0 weights and code. Mimi codec CC BY 4.0. Not gated | Streaming in 80 ms frames. WebSocket with cancellation | One seat: 7.7 GB steady, 9.2 GB loading peak, plus about 0.5 GB CUDA context. Linux, CUDA 12.8 |
| svara-tts-voiceclone-beta [8] | Indian English | Yes | Yes | Yes | About 10 s of reference audio tokens | Apache-2.0, not gated, beta | Autoregressive audio tokens. Card claims low latency with GGUF and vLLM | None on card |

Hosted services were screened only. They are paid, need credentials and send caller audio to a third party.

- ElevenLabs [9]: the Eleven v4 family lists more than 90 languages, including Hindi, Malayalam and Tamil. v4 Turbo supports voice cloning with a "median latency of ~100ms", excluding application and network latency. Flash v2.5 (32 languages) and Multilingual v2 (29) include Hindi and Tamil but not Malayalam.
- Cartesia Sonic 3.6 [10]: the language list includes Hindi, Tamil and Malayalam, and instant voice cloning is documented. Latency, clone requirements and Malayalam quality were not verified in this pass.

Indic-Speak [11] is not a voice-transfer candidate. It covers 22 Indian languages and English under the gated Indic Open Model License, with professionally recorded built-in voices. Its card documents no reference-audio cloning. It reports about 200 ms response time.

## Evidence on quality and speed

| Model | Speaker similarity | Emotion and prosody | Intelligibility | First audio and throughput |
|---|---|---|---|---|
| DhVaani-0.5 | Card: none. Swara synthetic panel: WeSpeaker cosine .571 at 8 steps, a proxy | Card: none. Swara has pitch and energy correlations only, no human ratings | Card: none. Swara, six clips per target, Whisper CER: en 8.7%, ml 40.6%, ta 5.4%, hi 2.9%. Shruti Malayalam CER about 10–11% in later synthetic panels | Whole phrase, so first audio equals completion. RTX 5060 laptop, warm: 425 / 514 ms median / p95 at 8 steps. Later CUDA-graph worker: 200.8 / 324.3 ms. About 646 MiB peak PyTorch allocation |
| Dhee-Indic-F5 | Card claims steadier cloning with no numbers. Swara cosine .568 | Card: none | Swara Whisper CER: en 0.9%, ml 32.3%, ta 13.8%, hi 4.0% | Whole phrase. Swara: 640 / 691 ms at 8 steps TF32. About 1,390 MiB peak |
| IndicF5 | Swara cosine .613 | Unknown | Swara Whisper CER 112.3% en and 112.9% ml, indicating badly failed output | Swara: 624 / 672 ms at 8 steps |
| Maya 2 Native | No cloning benchmark: "Dedicated zero-shot cloning scores are not reported". Its 98.6% closed-set identity and 0.778 ECAPA similarity apply to the 20 built-in voices | Emotion tags are "best effort" and "not the focus". No human naturalness study | Vendor benchmark with built-in voices and three ASR judges, CER: ml 3.75–4.20%, ta 4.33–4.55%, hi 1.52–2.05%, en 1.43–9.69%. Prompts of one or two words are less stable | H100 NVL with 224 streams: first audio p50 / p90 / p99 111 / 134 / 242 ms, per-stream real-time factor 0.68. Single stream on H100: about 14 ms, real-time factor 0.13. No consumer-GPU or clone-mode timing |
| svara beta | Unknown. Card warns similarity "may degrade over long utterances" | Emotion tags, no evaluation | Unknown | Unknown |
| ElevenLabs v4 Turbo, Cartesia | Unknown for Malayalam clones | Unknown | Unknown | ElevenLabs about 100 ms median model latency. Cartesia unknown |

Context: ZipVoice, DhVaani's base, reports quality matching state-of-the-art models at a third of the size and up to 30× the speed of a DiT flow-matching baseline on its own 100k-hour benchmark [2]. F5-TTS reports a real-time factor of 0.15 [5]. Neither covers Malayalam or cross-lingual cloning. Swara's CER figures come from small synthetic panels, and Whisper itself struggles on Malayalam, so they are proxies rather than listener results. Maya's figures are the vendor's release measurements with its own ASR judges. The VoiceArena Hindi real-time ranking cited on its card (#2, checked 3 November 2026) [7] also concerns built-in voices, not cloning.

## What Swara's renderer does

Read-only inspection of [tts/live.py](../tts/live.py), [tts/engines.py](../tts/engines.py) and [demo/turn_audio.py](../demo/turn_audio.py):

- Each committed section conditions DhVaani on its own trimmed source audio and source transcript. The worker runs eight steps and returns one complete 24 kHz WAV. Nothing streams, so first audio for a section equals its full synthesis time.
- The output length is imposed, not predicted. `target_seconds` requests `max(0.45, S, min(k·S, chars/r, 10))` seconds. S is the trimmed source length. For Malayalam k = 1.65 and r = 13 characters per second. Other targets use k = 1.6 and r = 21 for English and Tamil or 18 for Hindi. `engines.speak` passes the result as a fixed frame count. So the output is never shorter than the source phrase, and dense Malayalam can be up to 1.65× longer.
- Other additions: a leading "... " on the first Malayalam part, 40 ms joins between parts of long sections, up to 180 ms of lengthened pauses in expressive mode and up to 320 ms restored between phrases at playback. `trim_lead` removes at most 250 ms of leading silence.
- Long sections are split into parts of about 8 s of source or 380 characters. The parts are synthesized in sequence and sent only after every part succeeds.
- Phase 1 reports that Malayalam speech "regularly ran longer than the English source". For 91–93 s inputs, it estimates playback finishing about 58 s after the English speaker and 28 s after the Malayalam speaker. With every ratio at or above 1, the queue can drain only during source silences. This is a hypothesis to confirm, not a measured attribution.

## Separating synthesis delay from excessive duration

For section i, take source start and end a_i and b_i from its inclusive packet range of 80 ms packets, the receipt time R_i at the listener and the output duration D_i. `demo/score_interpret.py` already reads `received`, `last` and `duration`.

1. Pipeline delay: P_i = R_i − b_i. Use per-section timestamps to split it into commit wait, translation, GPU lock wait and TTS compute T_i. Only the lock wait plus T_i counts as synthesis delay.
2. Duration ratio: ρ_i = D_i / (b_i − a_i). Also log the requested seconds, which term of `target_seconds` set them, and the active-speech duration above an energy threshold. This separates padding from slow speech.
3. Queue wait: playback starts at Q_i = max(R_i, Q_{i−1} + D_{i−1} + gap_i) and waits W_i = Q_i − R_i.
4. Replay two counterfactuals on the same captures. First set R_i = b_i (an instant pipeline) and recompute the finish. The remaining lag comes from output duration and gaps. Then keep the real R_i but set D_i = b_i − a_i (ρ = 1). The remaining lag comes from pipeline delay. Compare both with the observed lag.
5. Diagnose. If W_i grows while P_i stays flat, duration is the cause. If P_i grows during the call, compute or GPU serialization is the cause, since re-recognition shares the GPU. Report first audio and sustained behaviour separately. A streaming model shortens first audio, but sustained real time still needs (lock wait + compute) / D below 1 and a mean ρ over speaking time no greater than 1.

This uses existing captures plus a few new log fields. Codex owns any instrumentation.

## Recommended next A/B

Question: on the same GPU, does Maya 2 Native cloning beat Swara's current DhVaani path on listener-rated intelligibility and identity for English ↔ Malayalam, while producing output no longer than the source?

- Arms. A is the current `tts/live.synthesize` path: DhVaani-0.5, eight steps, expressive delivery and the current duration rule. B is Maya 2 Native `register_voice` in its default `icl_spk` mode with the same reference, reference transcript and source language, the target text in the target language, natural stopping and no post-processing. Apply one constant loudness gain per clip in both arms. A's pitch and energy post-processing remains a known confound.
- Matched references. Use consented human speakers, at least six per source language with balanced gender, none from Swara's development panels. Both arms get the same 3–10 s source phrase and its human-verified transcript as reference, as in live calls. Each speaker records neutral, happy, sad, angry and question deliveries, plus phrases containing a negation, a number and a name.
- Fixed text. A bilingual reviewer checks each translation, and both arms get the same text, which excludes ASR and translation. English → Malayalam and Malayalam → English are primary. A small Hindi and Tamil set is optional and does not decide the outcome.
- Per-clip logs: time to first audio (Maya's first PCM chunk, DhVaani's full render), total compute, real-time factor, D, ρ against the source, peak GPU memory and failures such as silence, loops or truncation. Keep the model warm with one seat on the same GPU. Add a second pass with ASR loaded alongside if memory allows. WeSpeaker cosine and Shruti or Whisper CER are secondary proxies only.
- Human evaluation. Trials are blinded and randomized. Native Malayalam listeners rate Malayalam outputs and fluent English listeners rate English outputs, at least eight per target language, excluding the recorded speakers. Listeners first transcribe what they heard, which gives listener CER and critical errors in negations, numbers, names and omissions. They then rate similarity to the reference (1–5), pick the emotion and rate how well it matches (1–5), rate naturalness (1–5) and pace (too slow, natural or too fast), and state an overall preference for use on a call. Include repeated-clip and reference-against-reference attention checks.
- Decision rule, fixed before listening. Adopt B for a live prototype only if all of these hold: Malayalam listener intelligibility and similarity are not worse than A within bootstrap confidence intervals, critical errors are not more frequent, median ρ is no higher than A's, and compute and memory fit the target GPU. Otherwise keep DhVaani and fix the duration policy first.
- Constraints. Maya's documented 9.2 GB loading peak exceeds the RTX 5060 laptop's 8 GB. The test therefore needs a larger GPU and separate user approval for Modal credits or hardware. Under AGENTS.md, model benchmarks run in the main checkout. Download only after reviewing the terms, and keep audio, transcripts and ratings out of Git.

## Unknowns and risks

- No candidate publishes zero-shot similarity, emotion or human listening scores for cross-lingual Malayalam cloning.
- Maya's timings come from H100 servers. First audio and clone-mode latency on consumer or Modal GPUs are unknown. Its card says very short prompts are less stable, and Swara commits phrases of about 4 s.
- For svara beta and Cartesia, latency, memory and Malayalam quality are unknown.
- The licence lineage of IndicF5 and of DhVaani's training data (IndicTTS, Rasa, SYSPIN) needs legal review for any use beyond research.
- Vendor and Swara automatic metrics share weaknesses: Whisper hallucinates on Malayalam, references are synthetic, and the Phase 1 Malayalam source was itself generated by DhVaani.
- Consent and disclosure: every card requires permission to clone a voice. Maya adds no watermark.

## Sources

1. DhVaani-0.5 model card: https://huggingface.co/ARTPARK-IISc/DhVaani-0.5
2. ZipVoice paper: https://arxiv.org/abs/2506.13053
3. Dhee-Indic-F5 model card: https://huggingface.co/dheeyantra/dhee-indic-f5
4. IndicF5 model card: https://huggingface.co/ai4bharat/IndicF5 and repository: https://github.com/AI4Bharat/IndicF5
5. F5-TTS paper: https://arxiv.org/abs/2410.06885
6. Maya 2 Native model card: https://huggingface.co/maya-research/maya2-native and inference code: https://github.com/MayaResearch/maya2-native
7. VoiceArena Hindi leaderboard as cited by [6], not checked directly: https://voicearena.com/tts-leaderboard/hindi
8. svara-tts-voiceclone-beta model card: https://huggingface.co/kenpath/svara-tts-voiceclone-beta and inference code: https://github.com/Kenpath/svara-tts-inference
9. ElevenLabs models: https://elevenlabs.io/docs/overview/models
10. Cartesia Sonic 3.6: https://docs.cartesia.ai/build-with-cartesia/tts-models/latest
11. Indic-Speak model card: https://huggingface.co/bodhan-ai/indic-speak
