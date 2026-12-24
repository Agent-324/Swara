# Malayalam acoustic encoder experiment

The tuned pack recovered seven additional tagged English words on 40 held-out Malayalam–English speakers, with no previously correct English matches lost. All 40 Tamil–English transcripts were identical when the language was supplied. The development results were mixed and the independent sample is small. Keep the original pack as the default.

## Local use

After local installation, run `start.cmd --hybrid --ml-encoder` and choose **Shruti · Gama drafts · local** with **Auto-detect**. Check `mlEncoder` at [the local status endpoint](http://127.0.0.1:8765/engines) after startup. Restart without `--ml-encoder` to restore the original. The [decoder experiment](ml-adaptation.md) uses a different pack and flag. Swara rejects attempts to combine both flags.

## Independent direct test

| Speech | Model | Tagged English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---|---:|---:|---:|---:|---:|
| Malayalam mixed | Original | 49/82 | 70 | 32/40 | 51.71% | 24.54% |
| Malayalam mixed | Encoder | 56/82 | 76 | 32/40 | 51.09% | 24.35% |
| Malayalam controls | Original | — | 1 | — | 47.83% | 18.69% |
| Malayalam controls | Encoder | — | 1 | — | 47.16% | 18.44% |
| Tamil mixed | Both | 56/93 | 79 | 31/40 | 46.39% | 21.43% |

The direct comparison supplies the language to Shruti. English recall rose from 59.76% to 68.29%. Resampling the 40 mixed Malayalam speakers in pairs 10,000 times gave 95% intervals of 0 to +21.59 percentage points for English recall and −2.43 to +1.10 points for word error change. Both include zero. The controls lack English tags and can still include loanwords. See [scoring details](generalization.md).

## Data and training

We used real [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) recordings ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and the [Udgam Labs Shruti ONNX](https://huggingface.co/udgamlabs/Shruti-ONNX/tree/a15d53d46583a36213432797e4f5318d9f552437) Malayalam pack. The original multilingual scripts and tagged English words provided training targets. The dataset contains conversations and extempore speech. The new training pool comprises 3,800 mixed clips and 500 untagged controls, 8.28 hours from 295 speakers across 11 district labels. The earlier decoder study used 589 clips from 143 speakers across five labels. Training speakers may recur across studies.

The same 55 Malayalam development speakers were used for selection. Test clips come from 95 separate speakers, one clip per ID, including 40 Malayalam–English speakers across 14 district labels, 15 Malayalam controls and 40 Tamil–English speakers. The scripts check speaker IDs and decoded audio hashes against Swara's prior panels and within the experiment. All recordings come from IndicVoices training shards. We cannot rule out exposure during the original model's pretraining or multiple IDs for one person.

We tuned 262,144 weights of the encoder's acoustic value projection feeding the last decoder attention block. All other encoder layers and the decoder stayed frozen. With labelled prefixes we cached fixed attention probabilities, acoustic features, and residuals. Gradients flowed through a PyTorch version of the frozen final block into the projection update. At zero update the relative RMS difference against the ONNX hidden state was 1.5e−7 on 512 positions. The training path approximates tokenization and quantization. The final evaluation used exported int8 models directly. Export verification checks that graph structure, untouched projection columns, frontend, vocabulary and decoder remain unchanged.

A pilot on the first 2,600 clips worsened development word error. For the full run we reduced the learning rate, penalized departure from original predictions and downweighted uncertain alignments. Training covered 55,569 word starts including 7,761 English targets. Epochs 1, 2 and 4 were evaluated on development speech. None passed all selection criteria. The fourth epoch had the lowest combined word error among the three. It recovered 60/82 versus 59/82 English words but mixed word error rose from 42.00% to 42.38%. We froze that experimental checkpoint before independent testing.

## Live replay

We replayed ten mixed test clips per language one at a time through the local WebSocket, original first, then the adapted build. Gama supplied streaming drafts and automatic language detection. Shruti finalized four Malayalam and five Tamil clips in each run. Gama covered the others. The source was identical for every clip across runs. Two Malayalam captions changed. English matches rose from 13/26 to 14/26 and word error fell from 60.57% to 58.90%. All ten Tamil captions stayed identical at 12/19 matches and 50.55% word error.

| Milliseconds | Original median | Tuned median | Original p95 | Tuned p95 |
|---|---:|---:|---:|---:|
| First text | 758.5 | 760.0 | 2091.1 | 2093.9 |
| Stable first word | 2056.0 | 2056.5 | 6427.5 | 6429.3 |
| Final delay | 371.0 | 370.5 | 448.6 | 458.9 |
| Isolated encoder with frontend | 47.8 | 50.2 | 69.9 | 71.0 |

The first two metrics start at clip onset. Final delay starts at clip end and includes four 80 ms quiet packets. Timing excludes microphone capture, rendering and network transport. The separate encoder measurement alternated order for four trials on each of 40 Malayalam mixed clips with two CPU threads. There are no new inference operations or extra audio windows. Median final delay barely changed, but the isolated median and live p95 increased. A single replay per build cannot establish zero overhead.

## Reproduce

Use the existing [dataset snapshot and local environment](ml-adaptation.md) with the previous speaker manifests, original model files and both Python environments. Keep recordings, weights, caches and predictions local. The recorded run used Malayalam training shards 0–16 and Tamil shards 0–1. Start in the repository root with a fresh experiment directory. The panel and export steps refuse to replace previous results.

~~~powershell
$dev = ".venv/Scripts/python.exe"
$py = ".gama-env/Scripts/python.exe"
$indic = "$HOME/.cache/huggingface/hub/datasets--ai4bharat--IndicVoices/snapshots/c96f9088f138cf89d419da7e8e643e1f05c00a87"
$env:PYTHONPATH = ".asr-panel/adaptdeps;.asr-panel/benchdeps;."
$env:OPENBLAS_NUM_THREADS = 1
& $dev -X utf8 acoustic_panel.py $indic first (0..8)
& $dev -X utf8 acoustic_panel.py $indic second (9..16)
& $dev -X utf8 acoustic_panel.py $indic tamil 0 1
& $dev -X utf8 acoustic_ml.py cache first
& $dev -X utf8 acoustic_ml.py cache second
& $py -X utf8 acoustic_ml.py fit tune first second
& $dev -X utf8 acoustic_eval.py select
& $dev -X utf8 acoustic_eval.py install
& $dev -X utf8 acoustic_eval.py stock
& $dev -X utf8 acoustic_eval.py adapted
& $py -X utf8 acoustic_eval.py compute
# In another terminal start Swara with start.cmd --hybrid and wait for readiness.
& $py -X utf8 acoustic_eval.py before
# Restart with start.cmd --hybrid --ml-encoder and wait for readiness.
& $py -X utf8 acoustic_eval.py after
& $dev -X utf8 acoustic_eval.py report
~~~

The training script targets the specific graph and tensor names in this Shruti release. Inference requires the original runtime and the locally installed pack. A new model evaluation needs fresh speakers after these test results are known.
