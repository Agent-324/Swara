# Live local translation in Swara

Run `start.cmd` and wait for **Gama · streaming** and **Bodhan · on this device**. Pick **Translate into** for the listener. English is the default. Malayalam, Tamil and Hindi are available as direct targets. Pick **Off** for captions alone. The source stays visible. If the speaker uses one Indian language with English, select that pair in **Spoken language**. Leave Auto on for conversations that switch between different Indian languages.

## What runs

The Swara server starts the installed [Bodhan runtime and model](../translation/README.md#reproduction) in the background. It reuses a compatible llama.cpp server on loopback port 8794 and only stops a process it started. The GPU runtime fits the model to available memory. On this RTX 5060 laptop ASR and translation together left little spare GPU memory. To avoid loading Bodhan, launch with `start.cmd --no-translation`. CPU mode requests CPU inference for a newly launched model. Pre-existing services retain their own settings.

Each page keeps one prior source and translation in memory. A new capture, a change of target or 30 seconds without a completed translation resets context. The current phrase is sent to the local server with the prior pair when available. The decoder receives the previous answer as a prefix, so it generates just the new turn. If the answer appears to repeat the previous turn or the separator, Swara retries without history. Context longer than 400 characters is skipped. The translator restores missing sentence endings and expands the colloquial Tamil negative ஆகல to ஆகவில்லை on the translation input only. Punctuation can still change meaning, especially in questions.

Final captions never wait for translation. During a pause, an early Shruti result may start a translation. Swara reuses it only when text, target, session and previous turn still match. New turns can proceed without waiting for context. Corrections to editable words request a fresh translation of that line. A slow or failed request leaves the original visible. Two translation requests can be outstanding on the server, with a single decoding slot. The tests used a single listener.

A completed caption emits `speech-final`. A successful translation emits `translation-final` with `detail.text`, `translation`, `target`, `context`, `early`, `ms`, `tail`, `latest` and `correction`. Results attach to their original caption even if requests finish out of order. There is no voice synthesis here.

## Measurements on the RTX 5060 laptop

Chrome replayed the recordings through the live capture path at normal speed. Measurements run from the last detected voice frame to translated text in the page, including endpointing, ASR review and translation. They exclude call transport, model startup, physical display refresh and speech synthesis. The last column measures the extra time after the final ASR caption for the last turn in each file. Individual medians need not add up.

| Replay | Translated turns | Median after speech | p95 after speech | Median added after ASR |
|---|---:|---:|---:|---:|
| 20 recorded Tamil-English and Malayalam-English excerpts, Auto | 20/20 | 492 ms | 965 ms | 142 ms |
| 18 synthetic clips including six two-turn conversations, Auto | 24/24 | 561 ms | 624 ms | 179 ms |
| Six Indian-language clips from that set, Auto | 6/6 | 526 ms | 611 ms | 170 ms |
| Same six with known language pairs | 6/6 | 464 ms | 572 ms | 108 ms |

With Bodhan loaded but translation switched off, the same 20 recordings produced a median first caption at 648 ms and a median ASR final at 344 ms after speech ended. With translation on, these were 648 ms and 352 ms. Final ASR p95 increased from 599 to 627 ms. Nineteen transcripts matched exactly. One pass in each mode cannot establish whether the small timing differences or the changed transcript were caused by translation.

The 20 excerpts were the existing [mixed-language evaluation panel](code-mix-v2.md). Thirteen translations reused early Shruti output. Coverage counts completed requests, not correct meanings. A manual check found lost English words, invented names and a question rendered as a statement. There are no independent target-language references for this panel. Small samples and GPU load limit conclusions about latency. A development run that also translated unconfirmed English drafts generated redundant requests, so that optimization was removed.

The six Indian-language clips are the [same synthetic inputs as the cloud comparison](cloud-benchmark.md). The English source clips use Windows speech synthesis. On the Tamil meeting example, the initial pipeline reversed the negation. The updated version kept the meeting online and uncancelled. The Hindi amount kept rupees instead of dollars, but the recognizer dropped the correction about 500. One Malayalam cab instruction was routed to Tamil in Auto, introducing a spurious location in the translation. Choosing Malayalam + English recovered the main instruction. The Tamil file command was still rendered as a statement about file availability. These are development examples, not a held-out accuracy estimate.

### Context checks

With ASR loaded, the local HTTP endpoint scored **67.7 chrF++** across the 24 written cases covering all 12 directions. Median translation time was **233 ms** and p95 was **333 ms**. chrF++ measures wording overlap with one reference. Indian-to-Indian translation is experimental.

Across six ambiguous written prompts, the expected meaning appeared in **3/6** without history and **5/6** with history. Median times were 174.5 and 173.5 ms respectively, excluding the already translated prior turn. The spoken two-turn replays also got 5/6. The model used the boat and cash contexts for bank, and the cave and cricket contexts for bat. It still interpreted a dried date as a calendar date. These are narrow keyword checks.

## Reproduce locally

Install [the local models](../translation/README.md#reproduction), Chrome and playwright-core. Start Swara. From the repository root run the desired commands. The English generator uses Windows speech voices. The six Indian-language fixtures are the existing synthetic WAVs under .asr-panel/cloud. Generating them from scratch is a separate [optional hosted test](cloud-benchmark.md#reproduce). The private speaker panel requires .asr-panel/mix20.tsv and corresponding local WAVs. The live test never uploads them.

~~~powershell
pwsh -NoProfile -File translation/english-clips.ps1
node replay-translation.cjs
node replay-translation.cjs --mixed --pair
node replay-translation.cjs --speakers
node replay-translation.cjs --speakers --off
.venv/Scripts/python.exe -X utf8 translation/live_bench.py --written
~~~

Replay results stay in the ignored .asr-panel/live-mt folder. Missing WAVs are reported and skipped. Verify the clip counts before comparing runs. The written and timing report needs sacrebleu and numpy. Omit `--written` to summarize existing replay files without running inference.
