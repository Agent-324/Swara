# Zero-shot voice cloning for Swara

**Use DhVaani 0.5 at eight steps for a local live prototype. Compare Dhee-Indic-F5 at eight steps for English and Malayalam output.** Neither preserved the complete delivery reliably enough to replace the original voice on a call. Keep original captions accessible. The TTS code is an offline benchmark with a synthetic browser replay bridge. It does not clone live callers or change the call defaults.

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
