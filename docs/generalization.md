# Swara · testing Tamil and Malayalam with English

This page records the first whole-caption policy. The [partial caption comparison](fusion.md) evaluates the subsequent change.

The [result tables](speaker-results.md) separate the fresh test from the initial analysis. Lower word and character error rates are better.

## Findings

Automatic review reduced average word error on the 150 fresh clips from 53.26% to 52.24%. The gain was larger in Malayalam. Tamil character error rose slightly. For the 120 clips with English annotations, word error fell from 51.22% to 50.22%. English matches stayed at 208 of 312. Neither language showed a gain in the number of captions containing both scripts on the fresh test.

First text took 651 ms at the median in both modes. Median final delay changed from 382.5 to 378 ms. This is consistent with similar latency on this hardware. First-word stability remains a problem on difficult clips, with a 95th percentile of 6.6 seconds. One connection also handled four consecutive phrases alternating between Tamil and Malayalam, choosing the correct pack each time.

With the correct pair supplied, Shruti scored 42.96% WER. Tamil English-word matches rose to 130 of 162, while Malayalam matches fell to 92 of 150. The next experiment should compare the two readings on aligned stretches of text and preserve English switches that only one model heard. A better router alone cannot reproduce the supplied-pair result. The router picked the expected pack 124 times in 129 attempts, yet the final review used just 25 of 113 ready suggestions.

## What the test covers

We used one short recording per speaker ID in each dataset, with 225 Tamil and 225 Malayalam recordings in evaluation. Another 40 Vaani speakers were reserved for development. No weights were trained. We excluded development IDs and checked for duplicate decoded audio. Different datasets can assign different IDs to the same person. We cannot verify who appeared in model pretraining.

- [ARTPARK–IISc Vaani Benchmark 1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0) supplied an initial 200 test clips and another 150 after the acceptance rules were fixed. Sampling balanced districts where feasible. Four in five clips were selected for English annotations shared by at least two of three annotators. The rest are controls without consensus on an English term.
- [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) supplied 100 extempore recordings from the first validation shard for each language combined. Sampling favored district diversity and bracketed English terms. After excluding the event tags for "ugh" and "tsk", 98 clips had English annotations.

District labels approximate regional diversity. The data include names and loanwords as well as switches. This test does not establish recognition of every accent or frequent three-language switches. The recordings do not reproduce overlapping calls, handset noise or packet loss.

## How the comparison works

Gama streams a draft every time its text changes. At the start of a pause, one local Shruti pack may inspect the phrase. If the pack is busy or late, the app keeps Gama. A change must preserve the normalized first word, existing English words in order and numeric strings. A draft with both Tamil and Malayalam scripts causes the automatic router to abstain. The display retains a link to the original.

The accuracy runs used five simultaneous paced streams on one laptop. That makes the shared CPU reviewer busy more often than a single call. The Gama column uses the original caption from the same turn, before the Shruti decision. For the initial 300 we replayed the stricter acceptance check on previously applied suggestions. That reanalysis cannot recover candidates previously discarded. We used that data to refine the rules, so the additional 150 live replays are the independent check. Standalone Shruti received the complete recording and the correct language pair from the reference. Its result indicates the potential of a specialist with reliable routing. It does not measure live automatic performance.

Character error rate (CER) and word error rate (WER) are averages across recordings. We normalize Unicode, strip punctuation and fold case. For each annotation the scorer takes the lower error of two spellings, retaining the local spelling or substituting the annotated Latin words, then averages over annotators. This approximation can misalign multiword names or suffixes. These are internal comparisons, not official leaderboard scores. English matches count exact case-insensitive Latin words with repetitions, ignoring order. Both scripts means the expected Indian script and Latin text occurred in a clip with tagged English. Other Indian script counts clips containing an unexpected Tamil, Malayalam or Devanagari character. Script presence cannot prove language understanding.

The paired interval resamples utterances with replacement 10,000 times. It describes variation in this sample and excludes between-run scheduling differences. An interval spanning zero is inconclusive.

## Timing

We replayed 20 initial Vaani clips, ten per language, through the loopback WebSocket on the laptop GPU. Modes alternated order for successive clips, one active stream at a time. Audio arrived in 80 ms frames followed by four silent frames. First measures time from clip start to any text. Stable measures time until the first normalized word stops changing. Final measures time after clip end including the 320 ms endpoint and packet alignment. The optional SraVaani draft and microphone filter were disabled. The test excludes WebRTC, microphone capture and browser rendering. The 95th percentile is sensitive to individual outliers in a 20-clip run.

## Repeat locally

Keep the gated recordings, hypotheses and speaker metadata inside the ignored folder. Use approved local snapshots. Build the panel in a clean benchmark folder or back up existing private results first. The seed and file revisions below reproduce the sampling procedure. Scheduling can change review availability.

~~~powershell
uv pip install --python .venv --target .asr-panel/benchdeps duckdb==2.0.1 soundfile cffi
$env:PYTHONPATH = ".asr-panel/benchdeps"
$hub = "$HOME/.cache/huggingface/hub"
$vaani = "$hub/datasets--ARTPARK-IISc--Vaani-Benchmark-V1.0/snapshots/716314fa00dd92574290e050b6f0d1c5d5434f3c"
$indic = "$hub/datasets--ai4bharat--IndicVoices/snapshots/c96f9088f138cf89d419da7e8e643e1f05c00a87"
.venv/Scripts/python.exe speaker_panel.py $vaani
.venv/Scripts/python.exe indic_panel.py $indic
.venv/Scripts/python.exe speaker_panel.py $vaani --confirm
~~~

Start Swara in another terminal with both review packs. The following commands replay the current version on all splits. The historical initial run used the earlier decision rule, so its numbers can differ.

~~~powershell
$py = ".gama-env/Scripts/python.exe"
& $py run_speakers.py compare --timing --label=-repeat
foreach ($split in "--eval","--extra","--confirm") {
    & $py run_speakers.py smart $split --jobs 5 --label=-repeat
    & $py run_speakers.py shruti $split
}
.venv/Scripts/python.exe speaker_report.py --label=-repeat --timing-label=-repeat
~~~

### Repeat the partial caption comparison

After preparing the previous splits, the following commands append new speakers and run the quality comparison. Keep the previous 20-clip timing log under `smart-premerge-timing.jsonl` from the whole-caption build. The new run uses the same automatic setting, Gama drafts and 80 ms playback. The script resumes from saved predictions, so use a clean results directory for each build.

~~~powershell
.venv/Scripts/python.exe speaker_panel.py $vaani --fusion
.venv/Scripts/python.exe indic_panel.py $indic --fusion
& $py run_speakers.py smart --fusion --jobs 4
& $py run_speakers.py smart --timing --label=-postmerge
& $py run_speakers.py shruti --fusion
.venv/Scripts/python.exe -X utf8 fusion_report.py
~~~

### English word selection

The [word selection report](word-selection.md) separates the development replay of 39 misses from the final independent test. Build the two panels in order with the second validation shard for each language from the same IndicVoices revision. Each panel excludes the IDs in the earlier manifest. The second panel also excludes the first panel's speakers.

~~~powershell
.venv/Scripts/python.exe indic_panel.py $indic --words
.venv/Scripts/python.exe indic_panel.py $indic --calls
& $py run_speakers.py smart --calls --jobs 4
& $py run_speakers.py smart --timing --label=-callwords
& $py word_report.py --replay-calls
& $py run_speakers.py shruti --calls
.venv/Scripts/python.exe -X utf8 word_report.py
~~~

The diagnostic needs the original private fusion recordings and predictions. The timing table also uses prior measurements from the whole build before word selection (`smart-beforewords-timing.jsonl`) and the intermediate selector without spelling changes (`smart-afterwords-timing.jsonl`). On a clean computer, use the following command after the 80 new replays to produce the accuracy comparison without those historical logs.

~~~powershell
.venv/Scripts/python.exe -X utf8 -c "from word_report import accuracy; accuracy()"
~~~

### Shruti as the primary recognizer

The [primary ASR test](shruti-primary.md) uses both validation shards after all preceding panels. It reserves another 50 speakers per language. Run the timing tests without other calls or background inference. Use a separate results folder for a new run to avoid resuming previously saved predictions.

~~~powershell
.venv/Scripts/python.exe indic_panel.py $indic --primary
& $py run_speakers.py smart --timing --label=-beforeprimary
& $py run_speakers.py smart --fresh --jobs 4
& $py run_speakers.py primary --fresh --jobs 4
& $py run_speakers.py primary --timing
& $py run_speakers.py primary --calls --jobs 3
.venv/Scripts/python.exe -X utf8 primary_report.py
~~~

The earlier 37-token diagnostic needs the original private predictions for the `calls` panel. Run `.venv/Scripts/python.exe -X utf8 -c "from primary_report import quality; quality()"` to evaluate just the 100 fresh speakers.

### Stable openings and Malayalam switches

For the [next comparison](stable-captions.md), append two panels from the first training shard of each language in the same approved IndicVoices snapshot. Run after the validation panels to exclude all previous IDs. The first 100 speakers informed the design. The final check used another 80. The historical timing baseline used the preceding primary build. A new run of that baseline requires that earlier worker. The paired quality comparison uses one updated worker, which saves the previous final reading if it changed. Keep other calls idle for the serial timing steps.

~~~powershell
.venv/Scripts/python.exe indic_panel.py $indic --stable
.venv/Scripts/python.exe indic_panel.py $indic --verify
& $py run_speakers.py primary --timing --label=-beforestable
& $py run_speakers.py smart --verify --jobs 4
# Start the updated worker for the remaining steps.
& $py run_speakers.py primary --verify --jobs 4
& $py run_speakers.py primary --timing --label=-finalstable
& $py run_speakers.py primary --ml-check --jobs 4
.venv/Scripts/python.exe -X utf8 stability_report.py
~~~
