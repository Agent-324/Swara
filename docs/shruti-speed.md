# Faster local Shruti review

## How it works

Shruti's decoder repeats a 4×4 matrix normalization 40 times in each of eight blocks. The optional Windows build combines those steps in a CPU operation and specializes the decoder for one token and one caller at a time. It retains all 40 iterations. Floating-point rounding can change a close token choice. No weights are trained or replaced. The original ONNX file remains available.

For Shruti primary mode, Swara can start decoding when the last 15 ms of a speech packet are quiet compared with recent audio. It includes the entire packet and waits for confirmation of a pause and the same language route before using the result. If another speech packet arrives, the old result is discarded and decoding stops at the next token boundary. A busy reviewer can be retried on subsequent quiet packets without adding silence to its input. The existing endpoint, conflict checks, number checks and Gama fallback remain in effect. The new mode can spend extra CPU time on false pauses.

## Direct comparison

We used 80 previously unused [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) speakers with English tags, one clip per speaker. Malayalam included ten district labels and Tamil eleven. We excluded previous speaker IDs and decoded audio hashes, including the acoustic adaptation panels. Exposure in foundation model pretraining is unknown. We used the [tuned Malayalam encoder](acoustic-encoder.md) and stock Tamil pack throughout.

The decoder test supplied the language, alternated run order and included the whole two-thread CPU transcription after warmup. Median duration fell from 230.1 to 215.6 ms and p95 from 362.5 to 354.3 ms. Each language had 31 of 40 clips finish faster.

| Language | Original median | Fast median | Word error for both | English hits for both |
|---|---:|---:|---:|---:|
| Malayalam | 225.9 ms | 215.6 ms | 53.55% | 46/71 |
| Tamil | 234.2 ms | 207.8 ms | 41.15% | 64/103 |

All Malayalam transcripts and 39 of 40 Tamil transcripts matched exactly. Tamil mean character error fell from 20.69% to 20.55%. See [scoring conventions](generalization.md).

## Live replays

Gama streamed drafts and selected the language. Shruti had the same deadline in both runs. We replayed each clip at call speed over a local WebSocket in 80 ms packets followed by four quiet packets. Runs used one active stream and the original configuration went first. The timing excludes microphone capture, browser rendering and real network transport.

The first optimization used 32 clips from the direct panel. Shruti finalized 24 instead of 15. Median final delay fell from 393 to 371.5 ms, but stable first-word time rose from 932.5 to 1,252 ms. Malayalam English matches fell from 21/28 to 18/28. We used those results for development and added a check that protects a repeated Gama first word and repeated English terms. On another 24 speakers the broad check reduced Shruti finals from 12 to 7 and increased Tamil word error from 46.60% to 47.64%. We treated that panel as development data too.

The final version restricts the additional check to English words present in both recent drafts and the Gama reading on Malayalam turns. It retains the existing opening checks from the earlier encoder build. The two earlier trials describe discarded configurations. The final replay uses another 24 new speakers chosen before scoring, 12 per language. These short clips do not reproduce overlapping speech or realistic call noise. The file replay can include padding at the end of a partial packet, so a preview may launch earlier than on a microphone.

### Final independent comparison

The fast configuration increased coverage relative to the baseline in this run but failed the accuracy requirement. Keep it experimental. These 24 previously unused speakers cover nine Malayalam and three Tamil district labels. We used the same 12 clips per language for each build. Each build ran once.

| Metric | Original | Fast |
|---|---:|---:|
| Shruti finals | 5/24 | 11/24 |
| Malayalam word error | 61.37% | 63.32% |
| Malayalam tagged English | 21/27 | 21/27 |
| Tamil word error | 51.03% | 52.25% |
| Tamil tagged English | 17/25 | 15/25 |
| First text, median / p95 ms | 693 / 1,212 | 694 / 1,211.7 |
| Stable first word, median / p95 ms | 973 / 6,195.9 | 973.5 / 7,052.3 |
| Final delay, median / p95 ms | 384.5 / 475.7 | 374 / 451 |

The original used Shruti on one Malayalam and four Tamil clips. Fast used it on three Malayalam and eight Tamil clips. Both builds routed two Tamil clips to the Malayalam pack. Shruti finalized one such clip originally and both in fast mode. Excluding wrong-pack finals, correctly routed Shruti coverage went from 4/24 to 9/24. Four utterances lacked a pair in both runs. A faster review can displace a more accurate Gama result. The direct timing test alone cannot establish live quality.

## Build and reproduce

This optional path targets 64-bit Windows, MinGW-w64 GCC, ONNX Runtime 1.32.0 and Shruti ONNX 0.2.0. Use the project environments and training dependencies from the [encoder setup](acoustic-encoder.md). Stop Swara before building. Run `pwsh -NoProfile -File ./build-shruti.ps1` from the repository. The script obtains three version-pinned Microsoft headers with SHA-256 checks, compiles the local library and exports a single-step graph beside each installed pack. Rebuild after changing decoder files. The local DLL and model files stay out of Git.

Run `start.cmd --hybrid --ml-encoder --fast-shruti`, select **Shruti · Gama drafts · local** and **Auto-detect**. Check `fastShruti` on [the status page](http://127.0.0.1:8765/engines). Omit `--fast-shruti` for the previous implementation. The speed option can also run with stock Malayalam by omitting `--ml-encoder`.

For benchmarking, use the same IndicVoices snapshot and prior manifests, Malayalam training shards 24 and 25 and Tamil shards 0 and 1. Keep predictions and data private. From the environment in the encoder instructions, use a clean speed panel and run the following commands.

~~~powershell
& $dev -X utf8 speed_panel.py panel $indic
& $py -X utf8 speed_panel.py paired
# With start.cmd --hybrid --ml-encoder running
& $py -X utf8 speed_panel.py before
# Restart with the additional --fast-shruti flag
& $py -X utf8 speed_panel.py after
& $dev -X utf8 speed_panel.py report

# The --confirm panel was used for development and the --final panel for evaluation.
& $dev -X utf8 speed_panel.py panel $indic --confirm
# Run the original and fast servers in turn, as above.
& $py -X utf8 speed_panel.py before --confirm
& $py -X utf8 speed_panel.py after --confirm
& $dev -X utf8 speed_panel.py report --confirm
& $dev -X utf8 speed_panel.py panel $indic --final
# Switch servers as above, then run each command on its corresponding server.
& $py -X utf8 speed_panel.py before --final
& $py -X utf8 speed_panel.py after --final
& $dev -X utf8 speed_panel.py report --final
~~~
