# Where the listener waits

The two saved [Phase 1 pilot](phase1.md) calls have different problems. At normal playback speed, the time left after the source ends equals the wait for the first clip plus later idle time plus the difference between generated and source duration. A faster GPU alone cannot erase excess speech duration.

| Previous synthetic replay | Source | First receipt | Later idle | Generated speech | Excess duration | Estimated finish | Time left |
|---|---:|---:|---:|---:|---:|---:|---:|
| English to Malayalam | 91.42 s | 5.64 s | 1.98 s | 141.39 s | 49.96 s | 149.01 s | 57.58 s |
| Malayalam to English | 92.53 s | 5.34 s | 21.41 s | 94.08 s | 1.55 s | 120.83 s | 28.31 s |

These are measurements from the previous pilot and a 1x playback simulation based on clip receipt times. They exclude device decoding, actual speaker output and any user skips. Each direction had 19 sections. The longest idle period in the second row was about 18.4 s before section 17. The first row accumulated up to 45.5 s of queued voice ahead of a new clip. Only about 2 ms of exact silence was present at the outer edges of all clips in either direction.

## Changes to evaluate

- Compare equivalent Malayalam chillu encodings during prefix checks. Accept a small set of completed verbs followed by a recognized transition or pronoun after a pause of at least 100 ms. Keep reported speech pending. Recognition must still agree on the prefix. The original caption and synthesis text retain their spelling.
- Recheck held short phrases when the estimated queue drops to 1.8 s or the listener skips. This removes the dependency on another microphone packet. It cannot ensure a usable earlier boundary in section 17.
- Show the listener the remaining scheduled voice time, including the current clip, using the browser audio clock. Log queue wait and clip duration locally in the existing bounded timing history. Playback stays at 1x.

## Malayalam duration experiment

The renderer adds a leading ellipsis and a space to the first Malayalam prompt. The duration heuristic counts those four characters. A paired CPU calculation on the saved English replay reduced requested duration from 140.783 to 136.086 s when ignoring just this added cue. The model still receives the cue, spoken hesitations and the same voice reference. The 4.697 s difference is an estimate. We have no measured playback or perceptual improvement from this change yet.

To repeat offline in a checkout containing the synthetic pilot files and scoring dependencies, run the following in PowerShell.

```powershell
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;demo;."
.gama-env/Scripts/python.exe -X utf8 demo/score_interpret.py --pilot --cue-estimate
```

For a separately authorized paired rendering, compare the same worker's `say` with `exclude_ml_cue=False` and `True` on identical sections and references. Calls use the original timing by default. Compare actual duration, listener wait, omissions, pronunciation, identity, timing and emotion with blinded bilingual listeners. Also replay both full inputs with the new boundaries and check for lost or duplicated meaning. Keep interpretation opt-in until human calls pass. If speech still runs long, evaluate shorter natural Malayalam translations while preserving names, numbers, negation and intent.
