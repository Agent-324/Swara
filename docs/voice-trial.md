# Malayalam duration and voice comparison

## Decision

Keep the default timing in live calls. A separate timing option shortens some dense Malayalam sentences without changing the prompt, reference, eight-step sampler, pitch transfer, pause handling or playback rate. Results vary enough between sentences that shortening every eligible sentence would be a quality risk.

The first local test allowed a 12% reduction in requested duration. It reduced the 19-section replay from 141.61 s to 126.21 s. Shruti character error increased from 6.93% to 7.06% and pitch correlation fell from .577 to .557. That version was rejected.

The implementation under test discounts the artificial prompt cue and a fraction of dependent signs for duration estimation only. It never requests less than the trimmed source duration and limits the reduction to 6%. It leaves short references under 3.5 seconds, numbers, non-Malayalam words, recognised filler words, questions and exclamations alone. This conservative option remains off by default.

## Local DhVaani results

Same reference and fixed translation per pair, eight steps on an RTX 5060 laptop GPU with expressive delivery. Durations are sums of actual output WAV files. A lower character error rate (CER) is better. Higher speaker cosine and pitch and energy correlations are better.

| English to Malayalam | Audio seconds | Shruti CER | Speaker cosine | Pitch | Energy |
|---|---:|---:|---:|---:|---:|
| 19 pilot sections, original | 141.61 | 6.93% | .472 | .577 | .310 |
| 19 pilot sections, adjusted | 134.46 | 6.48% | .484 | .594 | .330 |
| 8 synthetic pairs, original | 51.33 | 3.89% | .500 | .556 | .449 |
| 8 synthetic pairs, adjusted | 48.73 | 4.42% | .509 | .597 | .490 |
| 8 short human readings, both | 20.87 | 16.36% | .164 | .355 | .399 |

The 91.42 s pilot input still generated about 43 s of excess speech. The paired synthetic phrases use lines from the same script as the pilot, so these are related tests. The short human readings did not change. They check fallback behaviour and provide no evidence about shortening longer human speech. The reverse direction stayed at 52.66 s on eight synthetic cases. All measurements exclude ASR and translation latency.

Averages conceal large differences. In one pilot section the error count increased by 24 characters, while another improved by 24. The offline shortlist flags only shorter candidates with no measured regression in any of the four checks. Two pilot and two additional synthetic candidates passed this screen. This is a listening priority, not an automatic production selector. Acoustic similarity and recognition do not establish natural pronunciation, emotion or human preference.

## Reproduce offline

Use the main checkout after review and integration, with prepared Phase 1 fixtures and the installed TTS and scoring dependencies. Keep recordings and generated files under the ignored local data directory. To regenerate a comparison, use a fresh results directory if anyone has already rated the old panel.

```powershell
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;demo;."
foreach ($panel in "pilot","synthetic","human") {
    .gama-env/Scripts/python.exe -X utf8 demo/voice_trial.py $panel --device cuda
    .gama-env/Scripts/python.exe -X utf8 demo/voice_results.py ".asr-panel/voice-trial/$panel"
    .gama-env/Scripts/python.exe -X utf8 tts/blind_voice.py ".asr-panel/voice-trial/$panel"
}
```

Open the local blind.html for each panel. Play the reference and randomized alternatives. Write down what you hear before revealing the target text. Rate identity, emotion, pacing, naturalness and intelligibility. Check negation, names, numbers and word endings. Export the ratings before unblinding with key.json.

## Maya 2 Native

The comparison runner uses separate temporary Modal images to avoid the two projects' conflicting Python package names. It fixes the GPU type to L40S and requests one seat, one container at a time, no retries and a 300 s timeout per inference function. Build and startup time are separate. The only references sent to Modal are the paired synthetic fixtures. The DhVaani image also needs the verified private model pack. No live endpoint is deployed.

Verify the workspace's zero out-of-pocket limit, free Starter credits and idle room before running. The switch records manual verification. The public billing summary alone cannot verify the cap.

```powershell
$env:PYTHONPATH = "demo;.asr-panel/modal-client;.asr-panel/demo-deps;.asr-panel/mt/deps;.asr-panel/deps;.asr-panel/tts/deps;."
.venv/Scripts/python.exe -X utf8 demo/maya_trial.py --zero-spend-verified
$env:PYTHONPATH = "tts;demo;.;.asr-panel/tts/deps"
.venv/Scripts/python.exe -X utf8 demo/voice_english.py .asr-panel/voice-trial/cloud --device cuda
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;demo;."
.gama-env/Scripts/python.exe -X utf8 demo/voice_results.py .asr-panel/voice-trial/cloud
.gama-env/Scripts/python.exe -X utf8 tts/blind_voice.py .asr-panel/voice-trial/cloud
```

The cloud directory is separate from the laptop results. A completed backend is skipped on retry. Inspect stop reasons and missing outputs. Maya's first PCM chunk includes reference conditioning. DhVaani returns a complete phrase. Compare first audio, total generation time, generated seconds, peak PyTorch memory and intelligibility separately. Timings exclude network and image startup. The reference engine and model card are at [MayaResearch](https://github.com/MayaResearch/maya2-native) and [Hugging Face](https://huggingface.co/maya-research/maya2-native).

## Measured comparison on Modal

One L40S at a time, eight English-to-Malayalam and eight Malayalam-to-English pairs. Synthetic English input totalled 34.01 s. Synthetic Malayalam input totalled 52.40 s and was itself made with DhVaani, which may favour DhVaani on identity. Maya used the reference clip, transcript and source language in icl_spk mode. DhVaani used Swara's expressive pipeline. This compares complete renderers with different post-processing. The same first case also served as warmup. The first recorded Maya case may have benefited from caching.

| Target | Renderer | First audio p50 / p95 ms | Completion p50 ms | Audio seconds | CER | Speaker cosine | Pitch | Energy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Malayalam | DhVaani | 289 / 315 | 289 | 51.11 | 4.42% | .490 | .570 | .395 |
| Malayalam | DhVaani adjusted | 287 / 340 | 287 | 48.72 | 4.07% | .484 | .506 | .461 |
| Malayalam | Maya | 95 / 98 | 985 | 42.64 | 8.67% | .511 | .291 | .467 |
| English | DhVaani | 326 / 355 | 326 | 52.39 | 0.66% | .855 | .462 | .365 |
| English | DhVaani adjusted | 331 / 361 | 331 | 52.39 | 0.66% | .855 | .462 | .365 |
| English | Maya | 98 / 116 | 835 | 35.68 | 0.00% | .677 | .200 | .327 |

CER uses Shruti for Malayalam and local Whisper Turbo (CUDA int8/float16, beam 3) for English. Compare within one language. These are transcription proxies. Pitch and energy are time-normalized correlations. None of these metrics establishes human-perceived emotion, fluency or identity. All 48 renders produced audio. Peak PyTorch allocation across each worker was 9.21 GB for Maya and 0.87 GB for DhVaani, excluding other Swara models. The p95 estimates are unstable with eight examples per direction.

**Recommendation.** Keep the original DhVaani timing for live calls. Maya delivered its first chunk faster but had worse Malayalam CER and pitch correlation. Current Swara clients receive entire phrases, so benefiting from the early chunk would require streaming playback. The 6% adjustment saved 2.39 s across the eight Malayalam outputs but reduced pitch correlation. Listen blind before promoting either alternative. Collect longer, consented human references from varied speakers for a new test. No production settings changed.
