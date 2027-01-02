# English to Malayalam listening trial

Keep Swara's current DhVaani voice and wording in live calls. Shortening the text saved too little playback time to justify the higher transcription error rate. These experiments are offline only.

## What changed

The same 19 sections from the 91.42-second synthetic English pilot were rendered twice with fixed Bodhan translations. The second version used a small set of shorter Malayalam phrases where the English source supported them. Both versions used standard DhVaani timing. Seven sections changed. The listening panel shows those seven, while the totals include all 19.

| Measure | Original | Shorter wording |
| --- | ---: | ---: |
| Total generated audio | 141.61 s | 139.55 s |
| Audio in the seven changed sections | 58.37 s | 56.31 s |
| Shruti character error rate, all sections | 6.93% | 7.50% |
| Shruti character error rate, changed sections | 6.94% | 8.40% |

The shorter version still produced about 48 seconds more audio than the input. These durations measure playback length. First audio and network delay were outside this test. Five edited sections had more character errors, one had fewer and one tied. Shruti compares each recording with its own intended text. Recognition and spelling differences affect this score. A bilingual listener must judge meaning, pronunciation and voice quality. These synthetic results cannot establish how well Swara preserves a real speaker's identity or emotion.

## Listen locally

Open `.asr-panel/voice-trial/spoken/blind.html` in the release checkout. Keep the adjacent folders in place. Listen to the reference and both versions before revealing the text. Check whether each version preserves the message, including names, numbers and negation. Score the voice, emotion and pacing separately. Export ratings before closing. Leave `key.json` unopened until review is complete.

## Test with human speech

Use only speakers who agree to this local voice cloning and listening test. Place anonymous clips and a UTF-8 `clips.json` file in `.asr-panel/voice-inputs/`. Use one mono WAV per entry, 3.5 to 8 seconds long at 16 to 48 kHz. Each filename must match its ID, for example `clip-a.wav`. Use complete English phrases from different speakers and speaking styles, including pauses and hesitations. Have a Malayalam speaker review the scripts.

```json
[
  {
    "id": "clip-a",
    "consent": true,
    "english": "We need the first bus tomorrow.",
    "malayalam": "നാളെ ഞങ്ങൾക്ക് ആദ്യത്തെ ബസ് വേണം.",
    "spoken": "നാളെ ഞങ്ങൾക്ക് ആദ്യ ബസ് വേണം."
  }
]
```

Include a shorter, reviewed `spoken` script for every clip to compare wording at fixed timing. Preserve all digit sequences. Omit that field everywhere to compare standard and experimental timing on identical words. The tool checks the consent flag and file format. The operator is responsible for obtaining consent and checking the translations.

Run these commands from the release checkout with the local models installed. To repeat the synthetic test, set `$panel` to `"spoken"` with the saved English pilot available. Archive any previous output folder privately before rerendering. Keep recordings, transcripts, generated voices and ratings out of Git.

```powershell
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;demo;."
$panel = "speakers"
$folder = ".asr-panel/voice-trial/$panel"
.gama-env/Scripts/python.exe -X utf8 demo/voice_trial.py $panel --device cuda
.gama-env/Scripts/python.exe -X utf8 demo/voice_results.py $folder
.venv/Scripts/python.exe -X utf8 tts/blind_voice.py $folder
```

Open `blind.html` in that output folder. The human trial runs locally and is excluded from the Modal benchmark. Keep this evaluation separate from live calls until unseen speakers pass listening review and a timed call replay shows less backlog.
