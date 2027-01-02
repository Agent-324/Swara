# Swara simultaneous interpretation pilot

The host checks **Simultaneous interpretation** before **Join call** in the Android 0.3 test build or the Modal web client. Choose English on one side and Malayalam on the other. Both callers should see **Interpreting as you speak**. The switch is off by default. Other pairs continue to use whole turns.

## How the call works

- Each direction has a separate open turn. The microphone and original audio continue while the GPU handles recognition, translation and synthesis. GPU access is serialized because recognition and synthesis share weights in memory.
- Swara looks for an energy dip and waits for at least 480 ms beyond the quiet interval. It compares recognition through the pause with recognition including subsequent speech. Both must agree on every normalized prefix word and the longer view must contain another word. Language-specific rules reject some unfinished clauses, quantities and negations. These rules cannot guarantee semantic completeness.
- A rejected draft stays silent. A longer pause can be reconsidered once with more speech. Only a committed section goes to Bodhan with the preceding section as context, then to the same expressive DhVaani renderer using the corresponding original samples. The runtime uses bounded re-recognition of pending audio, which costs extra GPU work.
- Each section has a turn ID, sequence and inclusive packet range. The page groups captions in speaking order and retains per-section replay. **Skip queued voice** interrupts local playback, including audio still decoding. Replays remain available within the history limits.
- A real speech endpoint releases all remaining words. If no phrase passes the checks within the 30 s model limit, the gateway uses a late quiet interval if available and otherwise falls back to a whole 30 s window. This path can still split a word. A failed review retries just the pending span at an endpoint. A voice failure keeps the caption and offers original replay.

## Paired measurements

| Direction and mode | Sections | First clip | Last clip received | Estimated playback finish | Source WER | Source CER | Voice cosine | Pitch error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English → Malayalam, whole | 4 | 37.58 s | 95.33 s | 158.50 s | 1.01% | 0.39% | 0.522 | 0.282 |
| English → Malayalam, pilot | 19 | 5.64 s | 100.56 s | 149.01 s | 1.34% | 0.16% | 0.524 | 0.523 |
| Malayalam → English, whole | 4 | 35.83 s | 96.56 s | 130.36 s | 18.01% | 7.54% | 0.934 | 0.046 |
| Malayalam → English, pilot | 19 | 5.34 s | 96.16 s | 120.83 s | 18.01% | 7.38% | 0.930 | 0.056 |

English word error rose slightly even as character error fell. Malayalam word error held steady. Speaker cosine changed little, while median pitch error increased in both directions. The English pilot delivered the last clip about 5 s later than the baseline even though it began playing earlier. These results do not establish quality parity.

The English input lasted 91.42 s and the Malayalam input 92.53 s. The baseline reached the model limit three times in each direction. Each pilot used one detected turn and assigned every detected packet exactly once. The closing captions mentioned the noise outside and buying two train tickets respectively. Decoding and speech rendering succeeded for every returned section. This does not establish that listeners could understand every word.

**Decision.** Keep the pilot optional. A long wait can still occur between useful commitments, including a gap of about 26 s between English clips in the Malayalam input test. In one phrase Swara rendered “call” as “coat”. In the opposite direction, Malayalam speech regularly ran longer than the English source. The output queue still grows. With continuous playback the listener would finish about 58 s after the English speaker and 28 s after the Malayalam speaker. The next evaluation should measure phrase intelligibility, missed and duplicated meanings, and perceived speaker identity on paired human calls before changing default behavior.

### Development runs and limits

- An early version took 10.69 s and 20.95 s to send its first clips. Reconsidering uncertain pauses with more evidence and accepting earlier completed clauses reduced both delays on these development recordings.
- The shortest English phrase configuration returned audio at 4.53 s but measured 0.486 speaker cosine across 42 clips. When Malayalam playback is already queued, the new path prefers at least 4.32 s of source audio until playback is estimated to be within 1.8 s of catching up. It leaves the renderer and playback rate unchanged.
- One repeat with the longer references took 23.92 s for the first audio and finished playback at about 168.65 s. The cause was not isolated. The phone service now checks both private review and synthesis calls before declaring readiness. The table uses the last English replay after this change. Malayalam was tested before that startup change. Its speech path has no adaptive length filter.
- Offline tests exercised 30, 60 and 90 s of continuous input with simulated models, cancellation, review and synthesis failures, timing and exact frame coverage. Physical phone playback, overlapping speech, background noise and generalization to unseen voices remain open. No speed or quality guarantee follows from a single synthetic script.


Two authenticated WebSocket seats used the deployed phone gateway and private Modal GPU. Each direction used the same PCM for both modes. The driver sent 80 ms packets against one monotonic clock. The synthetic scripts use 30 distinct translated sentences and repeat the beginning to reach at least 90 s. Short pauses keep each pilot recording within a single detected turn. The tests cover continuous delivery with clause boundaries. They do not represent live, overlapping callers or speech without acoustic gaps.

First audio measures receipt of the first playable clip at the listening socket after the room was ready. Estimated finish queues clips in order at normal speed. Neither includes Android decoder or speaker latency. Audio coverage checks validate source intervals and non-silent playback, not word-level correctness.

Word and character error rates compare recognized text to the synthesis script, so they include source synthesis errors and spelling or script differences. Voice cosine compares normalized mean speaker embeddings over approximately seven-second windows of source and generated speech. Pitch error measures the absolute difference in median voiced pitch in semitones. The Malayalam source was generated by DhVaani itself, which can inflate similarity. No proxy certifies identity, emotion, naturalness or intelligibility. Native-speaker listening with consented human references is still required.

## Repeat the test

Use the project's Windows Python environments, local model pack and configured Modal workspace. Check the zero spend limit and credits first. Online tests consume credits and require an idle room. The synthetic test harness closes the room after use. It stores audio and result files under the ignored `.asr-panel/interpret` directory.

```powershell
$env:PYTHONPATH = "demo;.asr-panel/modal-client;.asr-panel/demo-deps;.asr-panel/mt/deps;.asr-panel/deps"
.venv/Scripts/python.exe -X utf8 -m unittest demo.test_interpret demo.test_modal_call demo.test_mobile
node demo/test_pauses.cjs
node demo/test_replies.cjs
pwsh -File demo/interpret_samples.ps1
.venv/Scripts/python.exe -X utf8 demo/prepare_interpret.py --zero-spend-verified
.venv/Scripts/python.exe -X utf8 demo/check_interpret.py 90 --zero-spend-verified
.venv/Scripts/python.exe -X utf8 demo/interpret_listen.py 90
$env:PYTHONPATH = ".asr-panel/tts/deps;tts;demo;."
.gama-env/Scripts/python.exe -X utf8 demo/score_interpret.py --voice
```

Open `.asr-panel/interpret/compare.html` to listen and jump to individual caption boundaries. The page runs locally. It loads adjacent WAV files and makes no network requests.
