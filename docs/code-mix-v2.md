# Tamil and Malayalam with English in Swara

## Decision

Keep Gama Auto as the default for live calls on this laptop. The optional Gemini service is useful for comparison. In this replay the local recognizer showed text earlier and more often retained both scripts. Neither service handled all speakers or every language switch correctly.

## What changed

- Gama can consult a second, local Indic audio decoder near the start of a phrase and during an existing pause. A name must sound alike in both readings before its script can change. A damaged suffix needs agreement on English words around it. The server never waits for these new checks. A late result is ignored.
- Local captions show estimated languages from the text and an audio hint when an independent Tamil or Malayalam reading agrees with the script. These are partial signals. The script estimate can mistake Latin transliteration for English and Devanagari for Hindi. It is not word-level language identification.
- A small set of common loanword spellings converts complete Tamil and Malayalam tokens to Latin script in context. This can help with familiar vocabulary such as meeting, echo and cinema. It cannot restore unheard words. The original is available under each changed caption. Gama keeps user corrections, and the Gemini Live relay offers the alternate spelling through the existing mixed-script option.
- The original ten excerpts informed this work, including vocabulary choices. The ten additional excerpts showed no change in aggregate accuracy. Do not extrapolate these results to new accents or estimate general recognition accuracy from this set.

## Results on 20 excerpts

One replay per condition on the same RTX 5060 laptop. Timing columns show medians in milliseconds. "Both" means the final contains at least one Latin word and the reference Indian script. "Kept" counts exact English word matches with repetitions and names, ignoring order and case. An English word written in a local script counts as a miss. CER and WER are character and word error rates.

| Mode | First text | First stable word | Final delay | Both | Kept | CER | WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous Gama Auto | 652.5 | 814 | 386.5 | 15/20 | 19/36 | 42.9% | 63.4% |
| Updated Gama Auto | 651.5 | 814 | 385.5 | 17/20 | 22/36 | 39.6% | 60.6% |
| Gemini Transcribe Live 1 | 1109 | 1845 | 416 | 4/20 | 8/36 | 54.6% | 57.7% |
| Gemini 3.5 Transcribe Live | 1430 | 2538 | 674 | 1/20 | 15/36 | 62.7% | 69.7% |

Gama’s 95th percentile went from 1,951 to 1,953 ms for first text, 2,054 to 2,056 ms for the first stable word and 433 to 428 ms for final delay. Small timing differences are within normal run variation. The first word can still be incorrect. The first visible fragment can appear long before that word stabilizes.

| Language | English kept before → after | Both before → after | Character error before → after |
|---|---:|---:|---:|
| Tamil | 8/21 → 10/21 | 5/10 → 7/10 | 45.7% → 39.3% |
| Malayalam | 11/15 → 12/15 | 10/10 → 10/10 | 40.8% → 39.8% |

The target script appeared in all 20 updated captions. Three baseline captions included an unexpected Indian script and one updated caption did. The remaining case includes Tamil in a Malayalam phrase. A separate acoustic hint was reported on seven captions, five Tamil and two Malayalam. All seven agreed with the expected language. This is limited coverage. The other labels are based on text. Seeing the expected script does not mean every spoken language was recognized correctly.

On the original ten excerpts character error fell from 33.3% to 27.6%. It stayed at 57.1% on the additional ten. The Turkish coffee clip now continues in Tamil. The opening name in a second Tamil clip appears in Tamil rather than Devanagari. Some words are still missing. The Malayalam question about positive impact still repeats a word.

## Evaluation details

Raw captions and measurements (kept locally in `code-mix-v2.csv`) include SHA-256 hashes of the PCM converted to float32. The [original source and preparation notes](code-mix-live.md) apply to both sets. The extra ten annotated turns come from the same public [Sarvam AI Indic DiarBench](https://huggingface.co/datasets/sarvamai/indic-diarbench) revision under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Speakers can overlap across sets and other voices may be audible. Local manifests and audio live in the ignored `.asr-panel` directory.

Gama used the running Swara WebSocket, 80 ms packets, and 320 ms of trailing silence. The optional SraVaani preview was off. Google received only the public test excerpts, in paced 40 ms packets with the four language hints, 320 ms trailing silence and an end-of-stream signal. Timings exclude model loading, connection setup, microphone capture and call transport. Local and cloud endpointing differ. The Gemini model can finalize before an annotated clip ends. Negative offsets are kept in the CSV and treated as zero for timing summaries.

The Live 1 run lacked a complete final on three clips at the end of the three-second flush. These count as deletions for accuracy and are excluded from timing. An initial two-clip attempt was replaced by the complete Live 1 run. All 20 Live 3.5 clips returned finals. The CSV also shows a separate offline simulation of applying only the spelling list to joined cloud captions (rows ending in +forms). With that conversion, Live 1 kept 19/36 English tokens and reached 51.4% word error, and 3.5 kept 21/36 and reached 66.9%. Those rows reuse raw API times and are not additional recognition runs. The app handles each cloud final separately.

## Repeat

Start the app, wait for Gama, and run the first command locally. The second command sends audio to Google and may incur charges. Use it only with audio approved for external processing. The cloud runner prompts for a key if needed.

```powershell
.\.gama-env\Scripts\python.exe -X utf8 compare_streams.py .asr-panel\mix20.tsv --engine gama-auto
.\.venv\Scripts\python.exe -X utf8 compare_cloud.py .asr-panel\mix20.tsv --models gemini-transcribe-live-1 gemini-3.5-transcribe-live
```
