# Malayalam–English decoder adaptation

The original Malayalam pack remains the default. The adapted pack recognized two additional tagged English words in 40 held-out mixed clips. It also emitted 16 additional Latin tokens in total and slightly increased word error. Tamil transcripts were identical in the direct comparison.

## How to try the local model

With the trained pack installed in `shruti/ml-adapted`, start Swara with `start.cmd --hybrid --ml-adapted`. Select **Shruti · Gama drafts · local** and **Auto-detect**. Check `mlAdapted` in [/engines](http://127.0.0.1:8765/engines) after startup. Restart without `--ml-adapted` to use the original pack. The flag affects the Malayalam specialist for all local Shruti modes. Tamil, Hindi, Gama and the language router retain their original weights.

## Training

We used [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and [Udgam Labs Shruti ONNX](https://huggingface.co/udgamlabs/Shruti-ONNX/tree/a15d53d46583a36213432797e4f5318d9f552437). The local training set comprises 469 tagged Malayalam–English and 120 untagged Malayalam recordings from 143 speakers, about 51 minutes across five district labels. A separate 55 speakers supplied development audio. The test set contains 100 more speakers across 17 district labels. Each development and test speaker contributes one clip. No speaker IDs or decoded audio hashes overlap splits or earlier Swara panels. All recordings are from the dataset's training partition. Prior exposure during the original models' pretraining is unknown.

The trainer runs a frozen speech encoder on real audio, substitutes annotated English spellings in the references and feeds the labelled prefix to the decoder. It estimates the probability that the next subword starts an English word. A regularized logistic regression learns a 512-dimensional correction and intercept relative to the decoder's own log odds. The fit used 13,980 decoder positions including 861 positive targets. This approach targets English switches after spaces. It does not retrain acoustic features, pronunciation or first-word recognition.

We compared two regularization strengths and two relative costs of missing an English switch. On development audio the chosen pack (strength 5, cost 3) recovered 65 of 82 tagged words, up from 59. Word error fell from 42.00% to 41.67%. Neither decoder emitted Latin words on the 15 untagged development clips. We froze the choice before the test.

The exporter folds the correction into the existing quantized output projection and bias. Verification checks the original graph, the unchanged frontend, encoder, vocabulary, and all projection columns outside the English word-start set. There is no second inference pass, change to beam width or additional buffering. Changed token counts can still affect runtime.

## Independent test with the language supplied

| Clips | Decoder | English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---|---:|---:|---:|---:|---:|
| 40 Malayalam mixed | Original | 55/70 | 66 | 34/40 | 45.13% | 16.09% |
| 40 Malayalam mixed | Adapted | 57/70 | 82 | 35/40 | 45.78% | 17.30% |
| 20 Malayalam controls | Original | — | 3 | — | 50.16% | 19.95% |
| 20 Malayalam controls | Adapted | — | 5 | — | 50.16% | 20.41% |
| 40 Tamil mixed | Either | 59/95 | 68 | 31/40 | 41.63% | 16.64% |

Twelve mixed Malayalam captions changed. Four improved in word error, four worsened and four tied. No previously matched English word was lost. The controls lack tagged English terms, which cannot rule out unannotated borrowings. Latin-token counts include unmatched spellings, names and repetitions. See [scoring conventions](generalization.md). These short clips do not measure overlapping callers, noisy microphones or network loss.

## Live replay and latency

One serial loopback pass per build used ten mixed test clips per language in the same order, original first. Swara used its automatic router, Gama drafts and Shruti primary mode with CUDA on the laptop. Audio arrived in 80 ms packets followed by four quiet packets. First text and stable opening are measured from clip start. Final delay starts at clip end. These timings exclude microphone capture, WebRTC and rendering.

| Metric in ms | Original median | Adapted median | Original p95 | Adapted p95 |
|---|---:|---:|---:|---:|
| First text | 574.5 | 572.5 | 904.0 | 901.9 |
| Stable first word | 970.5 | 971.5 | 7000.3 | 7030.3 |
| Final delay | 389.0 | 374.5 | 451.2 | 456.4 |

Malayalam English matches went from 13/24 to 14/24 and word error from 50.81% to 49.63%. Tamil matches went from 24/30 to 25/30 and word error from 38.82% to 37.39%. Shruti finalized two Malayalam and four Tamil clips before, then three and five respectively. Both added matches came from clips where the final source changed from Gama to Shruti. No additional English word was recovered on clips with the same final source. Scheduling and availability can affect these results.

The isolated CPU test alternated decoder order across the 40 mixed Malayalam clips. Median compute time rose from 224.8 to 241.7 ms, p95 fell from 348.3 to 328.4 ms and the mean changed from 224.5 to 225.1 ms. The adapted decoder was slower on 19 clips and faster on 21. These small tests cannot establish zero latency cost. Keep the original model for normal use.

## Reproduce locally

Start with the original Malayalam and Tamil packs in both environments, Shruti ONNX 0.2.0, ONNX Runtime 1.32.0, the [prior panels](generalization.md) through the 80-speaker stability test, and approved local dataset files. Use the first five Malayalam training shards and first Tamil training shard of the same snapshot. The sampler excludes prior IDs and checks audio hashes. Keep the benchmark directory private. Only the code and aggregate results belong in Git.

Use a clean adaptation directory for a new experiment. The builder, exporter, selection and installation steps refuse to replace existing artifacts. If the trained pack is already installed, skip straight to the local startup instructions. These PowerShell commands run from the project root.

~~~powershell
$dev = ".venv/Scripts/python.exe"
$py = ".gama-env/Scripts/python.exe"
$indic = "$HOME/.cache/huggingface/hub/datasets--ai4bharat--IndicVoices/snapshots/c96f9088f138cf89d419da7e8e643e1f05c00a87"
uv pip install --python .venv --target .asr-panel/adaptdeps --no-deps onnx==1.24.0 protobuf==7.37.1 ml_dtypes==0.7.0 typing_extensions==4.16.0
$env:PYTHONPATH = ".asr-panel/adaptdeps;.asr-panel/benchdeps;."
$env:OPENBLAS_NUM_THREADS = 2
& $dev -X utf8 adapt_panel.py $indic 0 1 2 3 4
& $dev -X utf8 adapt_ml.py
& $dev -X utf8 adapt_eval.py select
& $dev -X utf8 adapt_eval.py direct
& $dev -X utf8 adapt_eval.py install
# Run start.cmd --hybrid in another terminal and wait until ready.
& $py -X utf8 adapt_eval.py before
# Stop that instance, run start.cmd --hybrid --ml-adapted and wait until ready.
& $py -X utf8 adapt_eval.py after
& $dev -X utf8 adapt_eval.py report
& $py -X utf8 adapt_eval.py compute
~~~

The direct test supplies the pair to both decoders. In the real-time test only audio reaches the worker. For future model selection, use a new panel that excludes this experiment's speakers. The existing holdout has now been scored.
