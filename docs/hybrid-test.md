# Swara · Early drafts and English review

**Use Gama by default.** On the ten [Tamil–English and Malayalam–English excerpts](code-mix-live.md), adding SraVaani made a fragment visible sooner. The first stable word and the final captions showed no benefit. We kept the 80 ms preview as an experiment and enabled the mixed-language review fix for Auto with either setting.

## Results

All times are medians in milliseconds. Per-clip results (kept locally in `hybrid-test.csv`) include the first visible draft, its source, final text, timings, script counts and audio hash for every replay. The same ten recordings were used in every pass. We checked the hashes against the local audio and rescored the final captions.

| Auto mode | Replays | First text | First stable word | Final delay | Opening prefix matched | Both scripts | Character error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Gama | 20 | 653 | 1,012 | 383.5 | 10/20 | 14/20 | 37.5% |
| Original Gama with 0 ms preview | 20 | 308.5 | 1,014 | 392.5 | 4/20 | 14/20 | 37.5% |
| Updated Gama | 10 | 654 | 932 | 386.5 | 5/10 | 8/10 | 33.3% |
| Updated Gama with 80 ms preview | 10 | 578.5 | 932 | 395 | 5/10 | 8/10 | 33.3% |

Compare rows within each pair. The English review rule changed between pairs. The 0 ms setting initially showed “off” for “Yes Ma’am”. With 80 ms of context the same clip still opened in the wrong script. SraVaani supplied the first draft in seven of the ten updated hybrid replays. In each pair the final caption matched with previews on and off for every clip.

An opening prefix matches if the first normalized token shown is a prefix of the first reference token. Even a single letter can count. The first stable word is the first word that stays the same through finalization, even when it is wrong. Both scripts means the target script and Latin letters both occurred. Updated Gama with or without previews preserved 13 of 21 reference English tokens in Latin letters. The two modes had the same 56.6% word error rate.

## What improved

The local English check had replaced a Malayalam sentence containing “positive impact” with an entirely English sentence. Auto now rejects this replacement when two distinct words each contain at least two characters in the same supported Indian script. Explicit English mode keeps its previous behavior. Only one of the ten final captions changed. The revised caption kept Malayalam around the English phrase, though the recognizer still repeated “impact”. The reduction in character errors comes from this one example and needs validation on new speakers.

## Procedure and limits

The laptop ran both engines locally on its RTX 5060. Both arms used the same running server, with preview work switched on or off per connection. Total GPU memory in use during testing was about 5.2 GiB, including other desktop applications. The measurements exclude cold startup, live microphones, network and phone performance. Separate filtered WebSocket checks used one Tamil and one Malayalam recording at 1% and 50% amplitude. Both produced matching finals at the two levels. Lowering volume does not reproduce a real whisper or independent background noise.

For the current comparison, start the configured laptop with `start.cmd --hybrid` and wait for the early draft checkbox. Use a second PowerShell terminal in the project folder.

```powershell
$py = ".\.gama-env\Scripts\python.exe"
& $py -X utf8 compare_streams.py .asr-panel\clips.tsv --engine hybrid-auto
& $py -X utf8 compare_streams.py .asr-panel\clips.tsv --engine gama-auto
```

Use `hybrid-pair` and `gama-pair` for language-specific replay. The initial 0 ms tests predate the new review guard. The shipping preview uses 80 ms. No external recognition service is required.
