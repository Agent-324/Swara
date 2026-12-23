# Malayalam switches and first-word stability

The revision made a small improvement in Malayalam English-word recall and left Tamil word error unchanged. Gama fusion had the lowest overall word error on these speakers. The new Shruti mode remains selectable. The results do not establish a broad advantage for either model across accents.

The new panel contains 80 previously unused speaker IDs across 19 district labels in [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). It includes 21 conversation clips and 59 extempore clips. The first training shard per language provided new speakers after the available validation pool ran low. No IDs or audio hashes overlap prior Swara panels. Model training overlap is unknown. No models were trained or fine-tuned in this experiment.

Both engines received the same audio in separate four-stream replays. For the paired Shruti comparison the worker also recorded what the unmodified primary decoder would have displayed with the identical drafts, language decision and deadline. No reference text entered inference. English hits count tagged words in Latin script, including repeated words and names. Both scripts means that the expected native script and Latin text both appear. [Scoring and setup](generalization.md).

## All 80 clips

| Reading | English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|
| Gama fusion | 112/181 | 153 | 66/80 | 45.91% | 23.10% |
| Shruti primary | 105/181 | 133 | 60/80 | 47.53% | 22.86% |
| With stability checks | 106/181 | 135 | 61/80 | 47.44% | 22.99% |

The checks changed 4 of 80 captions. For tagged English words, they gained 1 and lost 0. The number of extra Latin tokens without a matching reference tag was 1.

## Malayalam with English

| Reading | English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|
| Gama fusion | 45/86 | 64 | 32/40 | 49.23% | 27.00% |
| Shruti primary | 41/86 | 54 | 28/40 | 52.08% | 27.14% |
| With stability checks | 42/86 | 56 | 29/40 | 51.91% | 27.41% |

The checks changed 3 of 40 captions. For tagged English words, they gained 1 and lost 0. The number of extra Latin tokens without a matching reference tag was 1.

## Tamil with English

| Reading | English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|
| Gama fusion | 67/95 | 89 | 34/40 | 42.59% | 19.20% |
| Shruti primary | 64/95 | 79 | 32/40 | 42.98% | 18.57% |
| With stability checks | 64/95 | 79 | 32/40 | 42.98% | 18.57% |

The checks changed 1 of 40 captions. For tagged English words, they gained 0 and lost 0. The number of extra Latin tokens without a matching reference tag was 0.

## First-word stability on the new clips

Among 80 nonempty pairs, the first word stopped changing at a median of 931 ms before the checks and 931 ms after. It stabilized earlier on 2 clips and later on 0. The first word matched the reference on 50 of 80 clips before and 50 after. These comparisons use the same timestamped drafts and final arrival for both readings.

Shruti finalized 51 clips and Gama covered 29. Network transport, browser rendering and overlapping callers were excluded.

## Single-call latency in milliseconds

| Build | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Before | 650.5 | 1235.0 | 1292.0 | 7653.0 | 368.0 | 396.3 |
| After | 652.0 | 1237.1 | 1172.5 | 6665.5 | 361.0 | 396.8 |

One serial replay per build on the same 20 earlier Vaani clips, previous build first. First text and stability are timed from clip start, final delay from clip end including four 80 ms quiet packets. P95 is sensitive to individual outliers.

Using the updated run's timestamps and swapping only the final text, the median time to a stable first word fell from 1292.5 to 1172.5 ms. It improved on 2 clips and worsened on 0. This paired check isolates the wording change. Only the separate runs measure processing time.

## First iteration

On a separate 100-speaker panel the first attempt held six opening words earlier but reduced correct openings from 67 to 64. English matches were unchanged. We used those clips to narrow the opening rule and to improve Malayalam suffix handling, then froze the changes before the 80-speaker check above.

## Earlier Malayalam development clips

| Reading | English hits | Latin tokens | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|
| Gama fusion | 77/97 | 118 | 46/50 | 56.84% | 33.49% |
| Shruti primary | 69/97 | 103 | 42/50 | 56.69% | 31.08% |
| With stability checks | 73/97 | 107 | 45/50 | 56.41% | 30.91% |

The checks changed 4 of 50 captions. For tagged English words, they gained 4 and lost 0. The number of extra Latin tokens without a matching reference tag was 0.

These 50 clips informed the design and are excluded from the independent evaluation. The paired baseline can differ from the earlier published score because CPU availability varies.
