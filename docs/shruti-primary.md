# Shruti finals with Gama drafts

Choose **Shruti · Gama drafts · local** for the specialist-first policy. For mixed calls we kept Gama with automatic fusion as the default. In this run, Shruti lowered word error in both languages but lost English matches in Malayalam. First text arrived at the same median time. A final could change the opening, which delayed first-word stability even though median completion improved.

The independent test used 100 previously unused [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) validation speaker IDs across 34 district labels. 81 clips were conversation and 19 were extempore speech. No speaker IDs or decoded audio hashes overlap prior panels. Pretraining exposure is unknown. We sampled clips with English annotations, including names and loanwords. District metadata is a proxy for regional diversity.

## Previous automatic fusion → Shruti primary

| Group | Clips | English matches | Spelling adjusted | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|---:|
| All | 100 | 172 → 170 / 224 | 179 → 175 / 224 | 87 → 83 / 100 | 52.89% → 50.43% | 31.79% → 28.58% |
| Tamil | 50 | 95 → 100 / 127 | 98 → 101 / 127 | 41 → 42 / 50 | 48.94% → 45.92% | 30.08% → 26.49% |
| Malayalam | 50 | 77 → 70 / 97 | 81 → 74 / 97 | 46 → 41 / 50 | 56.84% → 54.94% | 33.49% → 30.67% |
| Conversation | 81 | 143 → 140 / 186 | 150 → 145 / 186 | 70 → 67 / 81 | 54.70% → 52.43% | 34.63% → 31.65% |
| Extempore | 19 | 29 → 30 / 38 | 29 → 30 / 38 | 17 → 16 / 19 | 45.16% → 41.89% | 19.66% → 15.49% |

We gained 13 English matches and lost 15. Word error fell on 22 clips, rose on 12 and was unchanged on 66. The paired mean change was -2.46 percentage points (95% paired bootstrap interval -4.54 to -0.42).

Shruti supplied 53 finals, with 40 bypassing Gama's final decoding step. Fallback counts were no-pair 20, numbers 1, unavailable 26.

Two separate replays used identical ordered audio and four concurrent streams. The shared CPU worker returned a candidate in time on 56 previous and 54 new clips. Availability can vary between runs. The primary route used no reference labels. English matches count repeated words and ignore case and order. Spelling adjustment equates colour/color, OK/okay and mam/ma’am. Both scripts counts clips containing both Latin letters and the expected Indian script. [Error scoring and setup](generalization.md).

## Previous misses

On the earlier 80 clips, Shruti primary recovered 26 of the 37 original missed tokens identified by the correct-pair offline replay. It also gained 0 other matches and lost 11 existing matches. The previous replay used four concurrent streams and this diagnostic used three. This is development data, excluded from the fresh comparison.

## Single live stream in milliseconds

| Mode | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Fusion | 651.5 | 1236.0 | 851.5 | 6624.8 | 383.0 | 415.2 |
| Shruti primary | 651.5 | 1237.1 | 1292.5 | 7653.2 | 366.5 | 424.2 |

Shruti supplied 13 of the 20 new finals. The two builds replayed the same earlier clips once each at speech speed with 80 ms packets. First text and first stable word are measured from clip start. Stability refers to the time when the first normalized word stops changing, regardless of correctness. Final delay is measured after clip end and includes the 320 ms quiet window. Network transport and browser rendering are excluded.
