# Swara · English word selection

We held out 80 speaker IDs from the second Tamil and Malayalam validation shards of [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). There were 27 district labels, 51 conversation clips and 29 extempore clips. No speaker ID or decoded audio hash overlapped the earlier panel. Pretraining exposure is unknown. District is an imperfect proxy for accent.

## Previous fusion → word selection and streaming spellings

| Group | Clips | Exact English | Spelling adjusted | Both scripts | Word error | Character error |
|---|---:|---:|---:|---:|---:|---:|
| All | 80 | 84 → 88 / 158 | 97 → 102 / 158 | 64 → 64 / 80 | 55.93% → 55.35% | 32.09% → 31.23% |
| Tamil | 40 | 55 → 58 / 89 | 66 → 69 / 89 | 35 → 35 / 40 | 51.30% → 50.56% | 31.22% → 30.56% |
| Malayalam | 40 | 29 → 30 / 69 | 31 → 33 / 69 | 29 → 29 / 40 | 60.56% → 60.14% | 32.96% → 31.90% |

The candidate was ready on 53 clips. The new selector changed 5 captions. English hits rose on 4 and fell on 0. Total Latin-script tokens changed from 161 to 166. An untagged Latin token might be a proper name, a spelling variant, or a false switch.

Exact streaming spelling substitutions explain 5 of the 5 changed captions. The panel is small and the observed difference is insufficient to claim broader vocabulary recognition.

Four concurrent streams supplied the same paced audio and reviewer result to each decision. The previous reading was captured immediately before word selection. English hits count case-insensitive matches to annotated words, with repetitions. The spelling-adjusted column treats colour/color, OK/okay and mam/ma’am as equivalent for scoring only. Both scripts means that the expected Indian script and Latin letters appeared. [Error scoring](generalization.md) uses the same per-recording rules as the earlier panel.

## Initial experiment

The first selector used the two transcripts and repeated Gama drafts. It changed no captions on 100 separate speakers. These clips subsequently informed the streaming spelling changes, so the comparison above excludes them. The spelling changes use exact full words in live drafts and finals and can work even if the Shruti result is unavailable.

## Original misses

The 39 missed English tokens were spread over 23 development clips. We replayed those clips with three concurrent streams. With the same ready results, the previous selector would have recovered 0 of those tokens. The new selector added 7 and lost 0 of these for a total of 7 recovered tokens. The matching specialist was ready on 14 clips. These clips informed development and are excluded from the independent test.

## Remaining gaps on the independent test

Of 70 exact misses, 37 appeared in a separate Shruti run with the full clip and correct language pair supplied. 25 of those tokens occurred on clips where the matching pack finished in time. These counts estimate where selection could help. A full recording can produce a different hypothesis than the audio available during a pause.

## Latency in milliseconds

| Build | First p50 | First p95 | Stable p50 | Stable p95 | Final p50 | Final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Previous fusion | 650.5 | 1237.9 | 851.5 | 6613.1 | 378.0 | 409.4 |
| Selector only | 652.0 | 1237.9 | 854.0 | 6627.2 | 385.0 | 429.8 |
| With streaming spelling | 651.5 | 1235.2 | 852.0 | 6625.8 | 378.5 | 416.2 |

A single local WebSocket replayed the same 20 earlier clips in each build, previous build first. One run per mode is sensitive to scheduling. Final delay includes 320 ms of endpoint silence and packet alignment. The measurements exclude the microphone, browser rendering and WebRTC.
