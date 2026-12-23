# Combining Gama and Shruti in Swara

The panel contains 100 new speaker IDs across 15 district labels. It includes 60 Vaani and 40 IndicVoices clips. Districts describe recording coverage and do not establish accents. All 30 Malayalam clips from Vaani in this panel are from Kollam. The remaining Malayalam clips come from IndicVoices.

## Previous automatic review → combined captions

| Group | Clips | Word error | Character error | English matches | Both scripts |
|---|---:|---:|---:|---:|---:|
| All | 100 | 44.97% → 42.15% | 23.72% → 22.83% | 112 → 112 / 194 | 75 → 75 / 88 |
| Tamil | 50 | 54.13% → 49.57% | 29.48% → 28.45% | 56 → 56 / 90 | 38 → 38 / 44 |
| Malayalam | 50 | 35.80% → 34.73% | 17.97% → 17.22% | 56 → 56 / 104 | 37 → 37 / 44 |
| With English annotations | 88 | 47.42% → 44.37% | 25.50% → 24.52% | 112 → 112 / 194 | 75 → 75 / 88 |
| Vaani | 60 | 44.25% → 41.36% | 22.79% → 21.98% | 71 → 71 / 104 | 44 → 44 / 48 |
| IndicVoices | 40 | 46.04% → 43.34% | 25.11% → 24.11% | 41 → 41 / 90 | 31 → 31 / 40 |

WER changed by -2.82 percentage points. The paired 95% bootstrap interval was -4.45 to -1.35 points. WER fell on 21 clips, rose on 6 and was unchanged on 73.

Of 78 ready suggestions, 25 passed the original whole-caption test and 34 more contributed parts of the caption.

The quality replay ran four concurrent local streams. Each comparison uses the same recognizer outputs and the same deadline. Where a partial merge ran, the previous policy would have kept the original Gama line. Everywhere else both policies used the same result. This isolates the merge decision from CPU availability. English annotations include loanwords and names. Matching both scripts does not imply the correct words. See [scoring and data sources](generalization.md).

## English words still missing

Of 82 missed English tokens, 39 appeared in a separate full-audio Shruti replay supplied with the correct pair. Of those, 27 occurred on clips where the matching live reviewer was ready. These are potential candidates, not guaranteed recoveries. The offline replay can differ from the live hypothesis. Exact matches also penalize spelling variants, inflections and words written in the local script.

## Single-stream timing

| Automatic review | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 651.5 | 1238.1 | 853.5 | 6616.0 | 378.0 | 409.4 |
| Combined | 651.0 | 1235.1 | 851.5 | 6613.1 | 376.5 | 416.1 |

All times are milliseconds. Both runs used the same 20 earlier recordings in the same order with live packet pacing. The previous build ran first. Each mode ran once. First and stable are measured from clip start. Final delay includes four 80 ms quiet frames after the audio. The replay excludes browser rendering, WebRTC and the optional early drafts and speech filter.

## CPU text processing alone

The comparison used 76 pairs of text from the live Gama captions and offline Shruti check, 50 repetitions per pair. It excludes speech recognition, scheduling of the GPU work and network transport.

- Whole-caption check took 0.028 ms at the median and 0.188 ms at p95.
- Check including partial merge took 0.142 ms at the median and 0.415 ms at p95.
