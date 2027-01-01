# Zero-shot voice cloning for Swara

## Expressive delivery in Modal calls

The caller’s current phrase conditions DhVaani. The expressive setting
follows pitch changes over 110 ms of voiced speech and adjusts emphasis.
Malayalam keeps the more conservative RMS loudness envelope. Pitch shifts
are bounded to three semitones and level corrections to four decibels.
Only the spoken version can receive an extra hesitation when the transcript
contains a recognized filler at the start or near a translated clause break.

The processor can lengthen a nearby quiet interval by up to 180 ms total
per phrase. It skips the change if the translation lacks a matching break.
For some soft, unvoiced events inside breaks it generates filtered noise
following the source envelope. Breath detection is heuristic. Real breaths
can be missed, and other soft noises can trigger it. No input audio is
inserted into the synthesized waveform. The separate original-audio channel
still carries the live microphone when enabled. Playback can restore up to
320 ms between consecutive phrases, accounting for the time already elapsed.
These controls approximate delivery. They cannot reconstruct every hesitation,
emotion, laugh or word-level stress across different languages.

To compare delivery offline, first prepare the bilingual renders below.
Then run the following in the configured Windows project directory.

```powershell
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;."
$env:CUDA_VISIBLE_DEVICES = "-1"
& .gama-env/Scripts/python.exe -X utf8 tts/evaluate_delivery.py --check-ml
```

Open `.asr-panel/tts/bilingual/performance.html`. Both alternatives use the
same underlying DhVaani waveform. This isolates pitch, loudness and spacing.
The panel excludes text changes, live segmentation and network playback.
The 14 examples served as a development set. Correlations and ASR character
edits cannot establish a listener’s impression of emotion or identity.

## Live translated voice

Swara can play an incoming caller’s translation locally using DhVaani 0.5. Get the speaker’s permission and use headphones. Choose **Translate into**, enable **Play translation in the speaker’s voice**, wait for **Ready**, then start captions. Muting the original call player is optional. The other endpoint hears its normal WebRTC stream. No voice enrolment or fine-tuning is required.

On the configured Windows setup, the worker uses the same torch installation as Gama, with the extra dependencies in `.asr-panel/tts/deps`. If installing from scratch, follow the environment notes under Reproduce below. Run `.venv/Scripts/python.exe -X utf8 tts/download.py --live` after accepting the DhVaani repository terms. This fetches just DhVaani and Vocos. Start Swara normally. The worker loads on first use and stays warm until the server exits. Cold loading took about 34 seconds in one run. The laptop had little GPU memory left with all services running.

- Every final caption pairs its own 16 kHz mono reference with Bodhan’s confirmed translation. Live requests stay in memory. Later corrections do not replay the phrase. The default local ASR path uses detected phrase boundaries. Gemini Live uses approximate activity boundaries and was not included in this test.
- The output is a complete 24 kHz phrase. Eight TF32 sampling steps run on CUDA. Masked CUDA graphs cover the text encoder up to 160 tokens including the pad and the decoder at 512 or 768 combined feature frames. Both workspaces warm up before the first turn. Longer inputs and CPU use normal execution. Pass `--eager-voice` to disable graph replay. Padding may alter the waveform. In an earlier isolated speed check on three short inputs at three durations, warm graph calls took 439–472 ms versus 2,886–4,291 ms with normal execution. These timings vary with machine load.
- Duration follows the reference with up to 65% extra time for dense Malayalam translations and 60% for other targets. Malayalam assigns separate frame ranges to reference and translated tokens so the translated text starts at the acoustic boundary. The other languages keep ZipVoice’s original token allocation. Praat adjusts voiced pitch trends by up to 3 semitones when both pitch tracks are reliable enough. Emphasis follows the original energy envelope, including attack and release, with adjustments limited to 4 dB. Unvoiced speech can bypass pitch adjustment.
- A separate playback queue accepts up to two pending turns. Captions continue on synthesis errors, missing audio, overloaded playback or references outside 0.2–10 seconds. Changing targets, disabling voice or hanging up stops queued playback. This is a single-listener prototype.

### English ↔ Malayalam listening room

Open `.asr-panel/tts/bilingual/listen.html` after rendering. All audio is local. Four English-speaking actors each read a line with two intended emotions. Six other speakers supply conversational Malayalam. Each input has a fixed translation. Both engines receive the same transcript, target, audio prompt and requested duration at eight steps. The optional pitch and emphasis control compares each raw render with its postprocessed version. The test excludes the ASR and translation services. It cannot measure live latency.

The page holds the A/B order constant for an actor's two takes and across delivery settings. Rate intelligibility, identity, emotion and rhythm independently. Mark missing words, fast speech, noise or emotional mismatch per output. Save ratings exports a local JSON file with the order. Browser storage on local files is browser dependent. Durations are measured between the first and last active 10 ms energy windows and include internal pauses. Short speech can reflect missing words. Noise can distort these boundaries.

The English samples are volume-matched excerpts of acted recordings from [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) by Cao et al. The Malayalam prompts are the six held-out [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) controls below. Keep original recordings, generated clips, transcripts and judgments out of version control.

To repeat with authorized recordings, prepare the local file `.asr-panel/tts/bilingual/plan.json` as an array of five-element arrays. Each contains a relative WAV path, source words, fixed target words, target language and a performance label. Start with pairs of English takes from the same actor with identical words and translation, target `ml` and CREMA-D emotion codes. End with individual Malayalam clips targeting `en`, labeled `conversation`. Run from the project root with the local TTS and ASR dependencies installed.

```powershell
$env:PYTHONPATH = ".asr-panel/tts/deps;."
$env:HF_HUB_OFFLINE = "1"
& .gama-env/Scripts/python.exe -X utf8 tts/bilingual.py render
& .venv/Scripts/python.exe -X utf8 tts/bilingual.py build
& .gama-env/Scripts/python.exe -X utf8 tts/bilingual_score.py
& .venv/Scripts/python.exe -X utf8 tts/bilingual_score.py --asr
```

In the initial guided run, Shruti counted 30 vs 50 edits in 214 Malayalam characters for DhVaani vs Dhee. Whisper counted 30 vs 108 edits in 207 English characters. Whisper repeatedly hallucinated long sequences on Malayalam, making its Malayalam totals unreliable. Mean speaker cosine was .205 vs .195 into Malayalam and .393 vs .435 into English. Pitch correlation was .308 vs .431 into Malayalam and .408 vs .567 into English. These small, mixed results need human listening. Acoustic measures do not establish emotional fidelity.

### Human-reference listening test

The listening page opens on human Malayalam speech when local controls are available. The source comes from held-out [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) recordings ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). DhVaani and Dhee-Indic-F5 both resynthesize the original words at eight steps with the same reference and requested duration. One constant gain per clip reduces loudness differences. This checks how each model reproduces the recorded utterance. It cannot establish cross-language quality, translation accuracy or live latency. The offline comparison leaves the live engine unchanged.

To prepare local controls, run `tts/human_listen.py` with the voice interpreter and the zero-based indices of distinct authorized Malayalam test speakers in the local second acoustic manifest, then rebuild with `tts/decoder_listen.py` as below. The audio and transcripts stay under the ignored local TTS directory. The synthetic translation panel remains available from the selector. Order is randomized once per trial. Preferences, including “No audible difference”, stay in page memory until reload or close.

### Decoder and speaker conditioning experiment

The current default remains unchanged. Two optional server flags enable decoder adaptation. Use `--decoder-voice` for the lighter version or `--decoder-voice=strong` for the stronger version. Add `--expressive-voice` to test the shorter pitch and loudness filters in either mode. The previous token experiment stays separate. The live worker falls back to the stock decoder when checkpoints are missing or fail validation.

The trainer uses 384 pairs, 427 unique Malayalam recordings and 122 speakers from the local [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) training subset ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Each prompt and target have the same speaker but different audio hashes and words. The loss excludes the prompt and padding. It fits flow velocity and penalizes changes to the target's spectral balance, energy and adjacent mel frames. These are indirect style signals. The corpus has no emotion labels in this experiment.

The optimizer updates the acoustic decoder's text and reference-speech input columns and mel output projection. The noise columns, token embeddings, text encoder, remaining decoder blocks and vocoder stay frozen. The light profile mixes 35% of the step 24 update. The strong profile mixes 35% of the step 128 update for Malayalam and 100% of the step 24 speaker update elsewhere. Both profiles limit text and output changes to Malayalam. The worker prepares weights at startup and copies them in place on language switches so captured CUDA graphs retain their pointers. It still uses eight steps and one generation per turn.

#### Paired results

Tests used 48 synthetic cases per mode with two timing rounds. Twelve new English prompts had Malayalam, Tamil and Hindi translations. Four Indian-language prompts had English targets. Two deliveries of a repeated phrase were rendered into all four languages, including English-to-English controls. Timing starts at the warmed TTS worker input and ends at the complete WAV. It excludes ASR, translation, loading, audio devices and network. The two profiles ran separately so each has its own baseline.

| Profile | Speaker cosine | Pitch correlation | Energy correlation | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Original in light run | .385 | .654 | .368 | 193.3 | 312.6 |
| Light | .384 | .640 | .370 | 193.0 | 312.0 |
| Light with expressive delivery | .383 | .689 | .409 | 193.8 | 316.4 |
| Original in strong run | .385 | .654 | .368 | 194.2 | 310.4 |
| Strong | .387 | .622 | .367 | 193.6 | 312.4 |
| Strong with expressive delivery | .379 | .642 | .408 | 192.8 | 308.8 |

Light with expressive delivery improved mean pitch and energy correlations in each language. Timing tails varied. Light alone increased Tamil p95 from 272.5 to 288.6 ms. The Malayalam duration rule still reduced a 1.60 s difference between slow and fast references to 0.04 s in one paired control. Speaker identity and emotion have no validated perceptual improvement.

| Output | Whisper CER % original / light / strong | Shruti CER % original / light / strong |
|---|---:|---:|
| Malayalam | 84.6 / 75.9 / 59.9 | 10.6 / 13.0 / 12.2 |
| Tamil | 8.7 / 9.0 / 9.2 | 9.5 / 9.7 / 10.0 |
| Hindi | 4.7 / 4.4 / 5.0 | 11.9 / 13.5 / 16.0 |
| English | 12.3 / 12.3 / 11.8 | — |

The table compares decoding alone with stock delivery. Whisper sometimes repeated syllables, which inflated the aggregate character error rate. Median per-phrase Malayalam Whisper CER went from 48.8% to 42.4% with strong adaptation. Shruti counted six more Malayalam edits overall. No profile consistently improved intelligibility, identity, delivery and latency together. The development settings and synthetic references were reused when comparing variants. These tests do not predict reliability on new human callers.

#### Reproduce locally

Use the existing environments, IndicVoices panels and synthetic sources described below. The light profile only needs 24 steps. The following commands produce both profiles and a randomized local listening comparison. The page shows a source and two outputs, with an option to reveal the model names. It collects no ratings.

```powershell
$py = ".gama-env/Scripts/python.exe"
$dev = ".venv/Scripts/python.exe"
$env:PYTHONPATH = ".asr-panel/tts/deps;."
$env:HF_HUB_OFFLINE = "1"
& $py -X utf8 -m tts.train_decoder
pwsh -NoProfile -File tts/pronunciation-clips.ps1 -Decoder
pwsh -NoProfile -File tts/style-clips.ps1
foreach ($mode in "strong","light") {
    & $py -X utf8 tts/paired.py render --decoder $mode --repeats 2
    & $dev -X utf8 tts/paired.py judge --decoder $mode
    & $dev -X utf8 tts/paired.py shruti --decoder $mode
    & $py -X utf8 tts/paired.py report --decoder $mode
}
& $dev -X utf8 tts/decoder_listen.py
```

Open `.asr-panel/tts/compare-decoder.html`. The comparison, audio and checkpoints are local. The server check replayed Malayalam, Tamil, Hindi, English and then Malayalam again. Both the light and the strong-with-expressive workers returned 24 kHz WAVs matching the benchmark byte for byte.

### Malayalam adaptation and delivery

The live worker caches its resampling filter and the eight-step solver schedule. It reuses the guidance inputs within each phrase and avoids inspecting CUDA scalars on each step. The original step count and guidance weights stay fixed. In the optional expressive mode, voiced pitch follows a 110 ms window on the voiced track, with the previous three-semitone limit. A short filter smooths loudness in decibels, with the existing four-decibel gain limit. Use `--base-voice` on the server to compare with the previous worker.

The offline trainer learns additive Malayalam character embeddings using flow matching. It freezes the decoder, encoder, original embeddings and vocoder. The optional worker path appends the learned rows once and maps only Malayalam target tokens to them. Reference tokens, English inside a Malayalam sentence and other target languages keep the original rows. A missing or invalid adapter falls back to the stock embeddings. Neither path adds a second synthesis pass.

The full experiment used 1,152 short recordings from 275 speakers, about 76 minutes from [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It excludes non-training speakers and recording hashes in the two local manifests. The trainer normalizes text, resamples audio and filters by duration and text density. Use the first and second panel preparation commands in [the acoustic experiment](../docs/acoustic-encoder.md). No caller recordings are required. Audio, manifests and learned weights stay local.

For the paired evaluation, prepare the six synthetic Indian-language references and English clips used by the existing TTS panel, the local speaker model, Whisper turbo and stock Shruti language packs. From the project root, after setting up the two Python environments described below, run

```powershell
$dev = ".venv/Scripts/python.exe"
$py = ".gama-env/Scripts/python.exe"
$env:PYTHONPATH = ".asr-panel/tts/deps;."
$env:HF_HUB_OFFLINE = "1"
& $py -X utf8 -m tts.adapt --steps 384
pwsh -NoProfile -File tts/pronunciation-clips.ps1
& $py -X utf8 tts/paired.py render --repeats 2 --adapter .asr-panel/tts/adaptation/full-ml-8.safetensors --strength 0.5
& $dev -X utf8 tts/paired.py shruti
& $dev -X utf8 tts/paired.py judge
& $py -X utf8 tts/paired.py report
```

Omit the adapter and strength arguments for a two-way comparison without training. The local outputs in `.asr-panel/tts/delivery-eval` pair reference, base and updated WAVs. With an adapter the renderer adds a third Malayalam sample per sentence. Each round reverses the order on the same speaker, input and translation. The audio checks use the first render. Timings cover all warm renders from input packet to complete WAV, excluding ASR, translation, network and playback.

#### Results on synthetic voices

The default enables only the cached sampler and resampler. In two alternating rounds, all 38 saved default WAVs matched the original byte for byte. Across 76 timed turns per setting, median TTS time went from 209.0 to 200.8 ms and p95 from 332.0 to 324.3 ms. Median time fell for every language. English p95 rose from 335.2 to 341.9 ms on 12 measurements. This small sample cannot establish a latency bound. To check equivalence, run `tts/paired.py render --speed-only --repeats 2` then `tts/paired.py report --speed-only` with the voice interpreter.

Use `--expressive-voice` for the delivery experiment. Use `--experimental-ml-voice` to add the Malayalam adapter to that mode. The latter uses the step 8 checkpoint at half strength, with 31 learned rows from the first 24 recordings by 22 speakers. Larger changes were unreliable. For example, Shruti error rose from 15.2% to 30.0% on 12 development sentences with the step 256 checkpoint at full strength in an earlier configuration. The adapter remains experimental. Reproducing just the early checkpoint requires only `--steps 8`.

The table compares the original with the combined experimental mode in a separate paired run. Each cell shows the original followed by the experiment. The 20 English-to-Malayalam sentences included 12 used during development and eight additional phrases. Other languages reused synthetic panel speakers. These samples cannot establish generalization to human callers.

| Target | Phrases | Speaker cosine | Pitch correlation | Energy correlation | Whisper CER % | Shruti CER % | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Malayalam | 20 | .357 → .350 | .738 → .753 | .311 → .336 | 104.9 → 67.3 | 10.2 → 11.5 | 199.5 → 192.6 |
| Tamil | 6 | .472 → .461 | .690 → .700 | .493 → .511 | 15.6 → 13.4 | 20.1 → 17.9 | 260.1 → 256.1 |
| Hindi | 6 | .490 → .503 | .825 → .837 | .376 → .404 | 6.3 → 6.9 | 15.5 → 19.5 | 208.0 → 199.3 |
| English | 6 | .612 → .599 | .639 → .660 | .396 → .418 | 12.8 → 12.3 | — | 310.8 → 307.1 |

On Malayalam, delivery changes alone produced 86.3% Whisper CER and 14.1% Shruti CER. The small adapter improved both relative to that setting. Compared with the original, Shruti counted seven additional character edits overall. Whisper repeated characters on several clips, so its insertion errors can push CER above 100%. Median per-phrase Whisper CER moved only from 47.1% to 45.2%. These are transcription proxies. A listening study is needed for pronunciation, identity and emotion. Pitch and energy measure delivery, and do not establish emotional fidelity.

The combined experiment had median / p95 of 197.1 / 313.5 ms versus 202.1 / 326.1 ms for the paired baseline. Tamil p95 increased from 326.2 to 332.2 ms. Compare only within runs. A separate worker check returned valid 24 kHz audio in every language matching the experimental renders.

### Previous WebRTC call check

With voice enabled, the local full-phrase pipeline can start Shruti review during a fading 80 ms packet. A confirmed pause is required before requesting translation. Swara reuses identical translation requests within the same turn and context. Final recognition checks the audio boundaries and language again before accepting a review. Synthesis always uses the final reference and text. The four-packet endpoint stays unchanged.

#### Timing on the RTX 5060 laptop

The final two local WebRTC panels used four languages in six directions. An analyser on the listener’s browser checked for non-silent audio every 10 ms. The clock starts at the last detected speech frame on the receiving side. It includes ASR, endpointing, translation, full-phrase synthesis, decoding and the playback queue. Network travel to the listener, speaker hardware and initial model loading are excluded.

| Direction | Original phrase (ms) | Additional phrase (ms) |
|---|---:|---:|
| Malayalam → English | 904 | 922 |
| Tamil → English | 1055 | 896 |
| Hindi → English | 915 | 667 |
| English → Malayalam | 860 | 917 |
| English → Tamil | 836 | 861 |
| English → Hindi | 766 | 814 |

The median was **878.5 ms**, with 11 of 12 below one second. The browser’s device-inclusive estimates ranged from 721 to 1097 ms. On the six original prompts the median changed from 1,588 ms to 882 ms compared with the earlier run below. Machine load, WebRTC boundaries and recognized words vary. A separate run before adding the full audio warm-up had a median of 869 ms, peaking at 1,058 ms. These small, single-listener tests do not establish a guaranteed latency.

#### Matched quality check

We rendered the same 12 synthetic WebRTC references and the same ASR and Bodhan text with the previous renderer at `8ccd803` and the updated one. The two panels each contain one Malayalam target. Whisper large-v3-turbo was given the target language. The table counts character edits against the translated text. This tests synthesis and the independent recognizer together. Errors upstream of DhVaani are outside that score.

| Output | Reference characters | Previous edits | Updated edits |
|---|---:|---:|---:|
| Malayalam | 73 | 30 | 26 |
| English | 228 | 20 | 17 |
| Tamil | 89 | 3 | 4 |
| Hindi | 55 | 6 | 6 |

Malayalam improved from 20 to 11 edits on one phrase and worsened from 10 to 15 on the other. The first was part of tuning. Repetition, missing words and pronunciation errors remain. The earlier seven-phrase Malayalam development comparison also contained a repetition outlier that inflated the baseline error. No accuracy guarantee follows from these samples.

Across the 12 paired renders, mean pitch correlation increased from .615 to .656, mean pitch error fell from 1.37 to 1.23 semitones and energy correlation increased from .316 to .334. Mean speaker embedding cosine dipped from .479 to .472. These are acoustic proxies. The recordings do not establish emotional fidelity or speaker equivalence. Automatic ASR also missed part of a Hindi correction and changed the meaning of a Tamil request. Keep the original call available.

#### Reproduction

Run `node tts/call-smoke.cjs` then `node tts/call-smoke.cjs --extra` for two six-phrase panels. The second panel uses three other Indian-language clips and three different English phrases. The two runs write to separate ignored folders. Add `--extra` to either scoring command below to use the second panel. To compare an older renderer, synthesize the saved 16 kHz float32 reference with the same final text, translation and target from timing.json and save the result as `<id>.old.wav` alongside the new WAV. Pass `--baseline` to either scoring command. Recreate the baseline after each recording run.

### Earlier WebRTC call check at 8ccd803

Two Chrome tabs exchanged synthetic microphone audio over local WebRTC. Gama used Auto-detect with quiet speech detection and full Shruti review. Bodhan and DhVaani ran locally. A browser analyser sampled the translated output every 10 ms. The last column measures from the last detected speech frame at the receiver to the first detected non-silent Web Audio sample. It includes endpointing, ASR, translation, synthesis and browser decoding. It excludes network time before reception and physical speaker delay. The UI estimates output delay including the browser’s device latency when reported.

| Direction | Translation ready | Voice request through decode | First rendered speech |
|---|---:|---:|---:|
| Malayalam → English | 1,097 ms | 610 ms | 1,768 ms |
| Tamil → English | 1,119 ms | 605 ms | 1,776 ms |
| Hindi → English | 1,433 ms | 662 ms | 2,157 ms |
| English → Malayalam | 687 ms | 606 ms | 1,364 ms |
| English → Tamil | 696 ms | 651 ms | 1,407 ms |
| English → Hindi | 630 ms | 515 ms | 1,168 ms |
| **Median** | **897 ms** | **608 ms** | **1,588 ms** |

On this repeat, the UI estimated 1.63 s median. The preceding run with the same settings estimated 1.93 s median and reached 3.44 s on the first turn. Each direction has only one test phrase. This does not establish sustained throughput or production latency.

Compared with the first call using fixed duration and no pitch adjustment, mean pitch error fell from 2.70 to 1.22 semitones and pitch correlation rose from .528 to .685. Mean speaker cosine moved from .501 to .508. Energy correlation fell from .392 to .298. Whisper round-trip character error fell from 108/237 (45.6%) to 28/234 (12.0%). The translation text and WebRTC boundaries varied between runs. These prompts informed tuning. No independent human emotion or identity ratings are available. Malayalam output still garbled key words, and some openings were omitted. Keep the original audio and text accessible.

Run `node tts/call-smoke.cjs` with Swara running, Chrome, playwright-core and the synthetic fixtures described below. Only this test saves synthetic request samples, timing data and generated clips under the ignored `.asr-panel/tts/call` folder. Stop Swara for GPU headroom, set PYTHONPATH as below, then run `& $py -X utf8 tts/score_call.py` for acoustic metrics and `& $dev -X utf8 tts/score_call.py --listen` for the Whisper check. The speaker score requires the pinned spk download from the full benchmark.

## Results on the RTX 5060 laptop

Each setting generated 24 translated clips and eight delivery checks. The table uses the 24 translations only. Timings are single warm requests with the other Swara services stopped. All adapters here return a complete 24 kHz phrase. First available audio and completion therefore coincide. Models were warm, and the reference was already in memory. Timing includes feature extraction, sampling, vocoding and copying samples back to the CPU. It excludes model loading, source file loading, audio output and disk writes.

| Model | Steps | Precision | Median ms | p95 ms | Voice cosine ↑ | Pitch error ↓ | Pitch r ↑ | Energy r ↑ | Round-trip CER ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| DhVaani | 4 | TF32 | 227 | 277 | .528 | 1.56 | .450 | .471 | 23.5% |
| DhVaani | 6 | TF32 | 360 | 458 | .559 | 2.13 | .431 | .477 | 24.6% |
| **DhVaani** | **8** | TF32 | **425** | **514** | .571 | 2.17 | .431 | .474 | 14.9% |
| DhVaani | 16 | TF32 | 903 | 1,421 | .566 | 2.04 | .416 | .483 | 13.2% |
| Dhee-Indic-F5 | 4 | BF16 | 295 | 356 | .480 | 1.59 | .430 | .654 | 65.1% |
| Dhee-Indic-F5 | 8 | BF16 | 582 | 685 | .566 | 1.75 | .438 | .595 | 24.6% |
| **Dhee-Indic-F5** | **8** | TF32 | **640** | **691** | .568 | 1.76 | .446 | .595 | **13.2%** |
| Dhee-Indic-F5 | 16 | TF32 | 1,294 | 1,368 | .578 | 1.55 | .452 | .562 | 24.7% |
| IndicF5 | 8 | TF32 | 624 | 672 | .613 | 2.19 | .469 | .565 | 66.5% |
| IndicF5 | 16 | TF32 | 1,319 | 2,139 | .624 | 1.79 | .478 | .579 | 45.4% |

TF32 means FP32 weights with TF32 matrix operations enabled. BF16 uses autocast. DhVaani used the PyTorch fallback without k2. Peak allocated PyTorch memory was about 646 MiB for DhVaani and 1,390 MiB for F5, excluding the CUDA context and other processes. IndicF5 at 16 steps required another seed after invalid audio on two translated cases and two delivery checks. Retry times are included for the affected translations. A failed partial run was resumed.

### What was spoken

| Target | DhVaani 8 | Dhee 8 | IndicF5 8 |
|---|---:|---:|---:|
| English | 8.7% | 0.9% | 112.3% |
| Malayalam | 40.6% | 32.3% | 112.9% |
| Tamil | 5.4% | 13.8% | 19.6% |
| Hindi | 2.9% | 4.0% | 11.5% |

These are character error rates after transcription by local Whisper large-v3-turbo with the target language supplied. We compared case-folded NFC letters, combining marks and numbers. Spelling, ASR errors and hallucinated insertions can all affect this measure. Insertions can raise it above 100%. There were just six clips per target. IndicF5 does not list English as a supported target. Its higher voice similarity came with severe intelligibility problems in this test.

Whisper read the Tamil-to-English meeting example as cancelled on all four DhVaani settings, even though the input negated cancellation. It kept the negation with Dhee at eight steps. Listen to the two clips before attributing the error to either model. A missed negation can have a very low character cost and reverse the meaning.

Selecting Dhee for English and Malayalam and DhVaani for Tamil and Hindi retrospectively gave **10.7% CER** and **512 ms median**. These settings were selected on the evaluation prompts themselves. That estimate excludes loading or switching costs. The two-model route has not been validated on unseen calls.

### Voice, emotion and speaking style

- Each of eight short synthetic reference utterances was rendered in the other three languages, covering all 12 directions twice. The panel used the existing six synthetic Gemini clips and two English Windows voices. Source transcripts were the original prompts, with spoken numbers expanded. Mismatches between those prompts and the synthesized speech are possible. No speaker was fine-tuned. We used no private calls.
- Voice cosine is the mean similarity of [WeSpeaker ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) embeddings. It is a proxy for identity. A value of .57 does not mean 57% of a voice was retained.
- Pitch error is the mean absolute difference in median voiced pitch, in semitones. Pitch and energy correlations use 100 time-normalized positions per phrase, comparing voiced log pitch and short-window energy in dB. Different languages place emphasis in different positions. An acoustic match alone cannot prove the same emotion.
- We requested the source duration for every target. This controls tempo and can force unnatural compression. The two synthetic rate variants check behavior at different durations. They cannot establish spontaneous pace transfer.
- In a separate pitch test, we used Praat overlap-add resynthesis to raise and lower the **same** synthetic voice reading the same sentence. The input difference was 5.21 semitones. All three eight-step TF32 models shifted in the intended direction. Transfer strength varied substantially by language.

| Generated pitch difference, semitones | English | Malayalam | Tamil | Hindi |
|---|---:|---:|---:|---:|
| DhVaani | 3.07 | 2.55 | 3.03 | 6.04 |
| Dhee-Indic-F5 | 3.73 | 4.15 | 1.92 | 4.46 |
| IndicF5 | 5.34 | 0.79 | 1.36 | 1.90 |

No labelled human emotion panel or blinded listening scores were available. The next evaluation should use consented recordings from the same speakers reading matched content in neutral, excited, sad, angry and whispered deliveries. Ask bilingual listeners to rate meaning, identity, emotion and naturalness independently. Check unforced durations and interruptions as well.

### Sharing the GPU with live ASR and translation

The replay bridge used Gama plus full Shruti review, known language pairs, local Bodhan and a warmed eight-step DhVaani worker. Six synthetic recordings covered three Indian languages into English and English into each of them. The worker received actual final captions and translations and used the matching source file as reference. Each output was generated once, then saved locally. The full-file reference is available in this replay, which avoids any live speaker separation or reference collection delay.

| Direction | Speech end to translated text | TTS | Speech end to audio ready |
|---|---:|---:|---:|
| Malayalam → English | 648 ms | 520 ms | 1,176 ms |
| Tamil → English | 663 ms | 765 ms | 1,432 ms |
| Hindi → English | 571 ms | 523 ms | 1,097 ms |
| English → Malayalam | 586 ms | 663 ms | 1,251 ms |
| English → Tamil | 622 ms | 568 ms | 1,192 ms |
| English → Hindi | 523 ms | 481 ms | 1,006 ms |

Median audio readiness was **1,184 ms** including the browser bridge, excluding network call transport, disk writes and speaker playback. The median synthesizer time in this run was **546 ms**. Very little GPU memory remained. This was a one-listener test. It does not prove sustained two-way performance. The first attempt stopped before the sixth clip because of a missing fixture mapping. The table reports the complete rerun.

## Candidates and scope

[DhVaani](https://huggingface.co/ARTPARK-IISc/DhVaani-0.5), [IndicF5](https://huggingface.co/ai4bharat/IndicF5) and [Dhee-Indic-F5](https://huggingface.co/dheeyantra/dhee-indic-f5) were run with the local adapters here. Dhee uses the IndicF5 architecture and vocabulary. The DhVaani and Dhee model cards specify noncommercial terms. Check the applicable terms before deployment.

Other options were screened only. [Maya 2 Native](https://huggingface.co/maya-research/maya2-native) supports streaming and all four languages, but its documented single-seat startup peak exceeds the 8 GB laptop GPU. [Kenpath's voice-cloning beta](https://huggingface.co/kenpath/svara-tts-voiceclone-beta) has about 6.6 GB of weights before its runtime, leaving little space alongside Swara. The [VoxCPM2-Indic](https://github.com/tieincred/VoxCPM2-Indic) model download was inaccessible. [Cartesia Sonic](https://docs.cartesia.ai/build-with-cartesia/tts-models/latest) and [ElevenLabs](https://elevenlabs.io/docs/overview/models) would be useful hosted comparisons with separate credentials. They were not measured.

## Reproduce

Run from the project root on Windows. Use Python 3.12, torch and torchaudio 2.11 CUDA 12.8, numpy and onnxruntime. Install [the additional dependencies](requirements.txt) into a dedicated environment with those packages. The original laptop run used the existing .gama-env interpreter plus isolated packages under .asr-panel/tts/deps. The local Whisper check used .venv with faster-whisper, soundfile and scipy. The scripts load model implementations from the pinned snapshots. Sign in to Hugging Face and accept the two gated repositories' terms before downloading.

The six synthetic Indian-language WAVs come from [the earlier synthetic benchmark](../docs/cloud-benchmark.md#reproduce). Generating new copies with Google is optional and consumes API quota. Reusing the local fixtures requires no online API. Repeat syntheses may differ by hardware and random seed. Stop Swara for isolated measurements.

~~~powershell
$py = ".gama-env/Scripts/python.exe"
$dev = ".venv/Scripts/python.exe"
& $dev -X utf8 tts/download.py
$env:PYTHONPATH = ".asr-panel/tts/deps;."
$env:HF_HUB_OFFLINE = "1"
pwsh -NoProfile -File translation/english-clips.ps1
pwsh -NoProfile -File tts/style-clips.ps1
& $py -X utf8 tts/bench.py dh --steps 4 6 8 16
& $py -X utf8 tts/bench.py dhee
& $py -X utf8 tts/bench.py dhee --steps 4 8 --precision bf16
& $py -X utf8 tts/bench.py f5
$names = Get-ChildItem .asr-panel/tts -Directory -Filter "*-cuda-*" -Name
& $dev -X utf8 tts/listen.py @names
& $py -X utf8 tts/score.py @names --route
foreach ($name in "dh","dhee","f5") { & $py -X utf8 tts/pitch.py $name 8 }
& $dev -X utf8 tts/audition.py
~~~

Open .asr-panel/tts/listen.html in a browser. It plays the reference plus any two settings. Outputs, transcripts, reference audio and weights stay under the ignored .asr-panel folder. To rerun the final bridge check, start Swara normally and run `node tts/live-smoke.cjs` with Chrome and playwright-core installed and the same PYTHONPATH. Use TTS_PYTHON to override the worker interpreter.
