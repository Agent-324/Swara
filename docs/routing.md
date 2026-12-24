# Choosing a language pack and final transcript

On 40 new speakers, the combined system routed more turns correctly and reduced mean word error for both languages. The strongest evidence favors the language router. The confidence checks sometimes retained a worse Gama caption, so the mode remains optional.

| Measure | Previous | With routing and confidence |
|---|---:|---:|
| Correct specialist pair | 32/40 | 35/40 |
| Wrong specialist pair | 1/40 | 0/40 |
| No specialist selected | 7/40 | 5/40 |
| Shruti supplied final | 12/40 | 13/40 |
| Malayalam word error | 50.34% | 46.56% |
| Tamil word error | 43.29% | 40.11% |
| Malayalam English matches | 27/38 | 30/38 |
| Tamil English matches | 28/42 | 28/42 |
| First text, median / p95 ms | 574.5 / 892.1 | 572.5 / 891.1 |
| Stable opening, median / p95 ms | 814 / 5,559.2 | 814 / 5,537.1 |
| Final delay, median / p95 ms | 383 / 447.2 | 385 / 425.1 |

A single replay per build cannot establish a latency guarantee. There was no new pause or blocking timeout. Median final delay rose 2 ms. The high tail for stable openings remains a limitation. Malayalam spanned eight district labels, Tamil twenty. One corrected Tamil routing decision accounted for the Tamil word error improvement. Two previously skipped Malayalam turns gained the right pair. These results are sensitive to a few recordings and specialist scheduling.

Of the 35 routed turns, Shruti was unavailable at the deadline on 18. Its transcript was accepted on 13. On four turns the confidence check kept Gama. An offline comparison on those four turns against direct Shruti with spelling normalization found lower word error for Gama once, a tie once, and higher error twice. The direct alternative lacks the live draft-based refinements. This diagnostic cannot isolate an exact causal effect. The two earlier Tamil routing failures were also replayed separately. One selected Tamil. The other still selected Malayalam, but Gama provided the final after the confidence check. Neither clip counts toward the independent test.

## Running locally

Use `start.cmd --hybrid --ml-encoder --route-confidence` with the locally trained classifier. Choose **Shruti · Gama drafts · local** and **Auto-detect**. When the worker is ready, [the status endpoint](http://127.0.0.1:8765/engines) shows `routeConfidence` as true. Omit the last flag for the previous behavior. A manual language choice bypasses the new routing and selection logic. This experiment uses the regular decoder, with the earlier optional speed optimization disabled.

## Decisions during a call

Gama already retains encoder states for each phrase. Starting with frame 16, an asynchronous job computes the mean and standard deviation of those states, excluding the initial six frames. It refreshes the score every eight frames through frame 80. A linear model scores the 2,048 features. Its margin is a direction and strength of preference between Tamil and Malayalam. It is not a probability or an English or Hindi classifier.

A strong margin (absolute value at least 0.50) can correct a single conflicting Tamil or Malayalam script in the draft. A margin of at least 0.30 can support the visible script when the existing acoustic hint disagrees. Ambiguous multi-script drafts, Hindi, Latin-only drafts, short turns and missing scores retain the previous routing path. The worker never waits for a pending score. Each new phrase starts with no previous score.

The transcript selector uses separate thresholds for Gama's mean token log probability and Shruti's mean greedy token log probability. The two tokenizers have different scales. Shruti's language tag and end token are excluded. The checks favor Gama when Shruti is especially uncertain, or when a less certain Shruti would remove repeated English words or change a well-supported opening. When a strong language correction is needed, confidence in the wrong script cannot veto the correction. Existing checks still protect verified English, saved corrections, digits, repetition and implausible length. These selection rules are heuristics. There is no extra transcription pass or extension to the pause.

## Evaluation design

The local linear model used 2,871 speech windows from 1,050 earlier Swara speakers, using the [prior manifests](generalization.md) from [Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0) and [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). Those speakers now count as training data for this classifier. On 128 separate [development speakers](shruti-speed.md), the classifier chose the expected language for 121, including 96 of 96 with an absolute margin of at least 0.50. We chose the override threshold using this set. The offline calculation uses ten-frame blocks. The live worker uses individual packets and whatever evidence is ready.

The independent comparison uses 40 new IndicVoices speakers, 20 per language, with tagged English in every clip. The sampler checks speaker IDs and decoded audio hashes against previous experiments. Pretraining overlap is unknown. We sent identical recordings to each build one at a time in 80 ms packets at call speed, baseline first. Only the audio reaches the recognizer. Both runs used the [Malayalam acoustic encoder](acoustic-encoder.md) and the stock Tamil pack. First text and stable opening are timed from clip start. Final delay starts at clip end and includes four quiet packets. Microphone capture, network conditions and browser rendering are excluded.

## Reproduce

Use the previous local speech panels, the same CUDA environment and approved dataset snapshot as the [speed comparison](shruti-speed.md). The new panel uses training shards 24 and 25 of both languages. Keep the data and model artifacts local. Use a new experiment directory for future tests.

~~~powershell
$dev = ".venv/Scripts/python.exe"
$py = ".gama-env/Scripts/python.exe"
$indic = "$HOME/.cache/huggingface/hub/datasets--ai4bharat--IndicVoices/snapshots/c96f9088f138cf89d419da7e8e643e1f05c00a87"
$env:PYTHONPATH = ".asr-panel/benchdeps;."
& $dev -X utf8 speed_panel.py panel $indic --routing
# Stop Swara to release GPU memory before training.
& $py -X utf8 train_routing.py
# Start Swara with --hybrid --ml-encoder and wait for readiness.
& $py -X utf8 speed_panel.py before --routing
# Restart with --hybrid --ml-encoder --route-confidence.
& $py -X utf8 speed_panel.py after --routing
& $dev -X utf8 speed_panel.py report --routing
& $py -X utf8 speed_panel.py regression --routing
& $py -X utf8 speed_panel.py audit --routing
~~~
