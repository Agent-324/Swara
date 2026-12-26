# ASR baseline for translation

Use Gama drafts, automatic language detection, the quiet speech detector and full-phrase Shruti review. These are the defaults with all local components installed. If a call uses one known Indian language with English, choosing that pair under Spoken language removes the automatic routing decision. The smaller bilingual model still has to recognize the English words.

## Translation interface

Swara displays the original `speech-final` text and requests a [local translation](live-translation.md) for that line. Subscribe to `translation-final` for translated text. A single utterance can contain two languages, and a single recording can contain multiple final captions. The optional `detail.original` is for comparison only. Pause hints can start background work, but only confirmed text produces a visible translation. Stop or drain pending translations when the call ends.

For an initial translation evaluation, translate the reference transcript and the ASR final separately. Score changes in meaning, particularly names, numbers, negation and English terms. This separates translation errors from words already lost during recognition.

## Same recordings, two kinds of tests

The [accuracy panel](full-review.md) has one recording from each of 36 speakers, 12 each for Malayalam, Tamil and Hindi mixed with English. The clips total about 172 seconds. We reused the panel to investigate segmentation, so the results are exploratory. They do not establish performance on new calls, phones, overlapping voices or all accents.

Word error rate (WER) is the mean of the per-recording rates. Lower is better. Insertions can push the rate above 100%. English matches count tagged Latin words, with repetitions capped at the reference counts.

| System | Malayalam WER | Tamil WER | Hindi WER | Mean WER | English matches |
|---|---:|---:|---:|---:|---:|
| Previous browser settings, full phrase + filter | 48.05% | 44.86% | 31.84% | 41.58% | 45/71 |
| Updated browser defaults | 48.05% | 44.86% | 31.84% | 41.58% | 45/71 |
| SraVaani 1.0 Live, right context 6 | 40.25% | 52.72% | 25.51% | 39.49% | 53/71 |
| Whisper Large v3 | 153.74% | 81.94% | 57.78% | 97.82% | 19/71 |
| Whisper Large v3 Turbo | 297.29% | 164.91% | 65.68% | 175.96% | 13/71 |

**Browser replay.** Chrome played the same files at normal speed through the local app. Each run emitted 39 captions. Three recordings produced two segments. The updated run had no failed HTTP reviews. The transcript text was unchanged. From the detector's last speech packet to the final event, median delay fell from 944 to 392 ms and p95 from 1,484 to 1,418 ms. Comparing the last caption of each recording, 31 of 36 finished sooner, with a median paired reduction of 264 ms. These are separate runs with variable laptop load and model warmup. The entire difference cannot be attributed to the change. Neither measurement includes network or translation time.

**Segmentation decision.** The first attempt extended weak speech at all volumes. It merged a Tamil turn and added a word error, increasing mean WER to 41.83%. The shipped rule only retains weak tails between -70 and -40 dBFS for up to four packets. It extended one Hindi segment by 320 ms without changing its transcript. Shruti starts after the first quiet packet when a draft is available. If the spoken span or pair changes, the final uses a fresh review or Gama. Both the Tamil and Hindi packs timed out once during preliminary cold starts, so the HTTP process now loads the installed packs during Gama startup.

**Follow-up on the same speech boundaries.** SraVaani with right context 6 was given the original audio from each onset through the last voice frame logged in the new browser replay. The output was joined in caption order. WER was 37.75% for Malayalam, 52.64% for Tamil and 33.84% for Hindi. The average was 41.41% with 53 of 71 English words. That is a 0.17 percentage point difference overall compared with Gama and Shruti. SraVaani helped Malayalam but increased Tamil and Hindi errors. Its 1,079 ms median processing time per recording was measured offline with unpaced packets. This does not measure live finalization latency. Run `replay_sravaani.py` in the Gama environment after the new replay, then run the panel report.

**Decision.** Keep Gama plus full-phrase Shruti as the default for live calls. It has measured live timing, supports automatic switching, and has lower word error for Tamil and Hindi on matched segments. A dedicated Malayalam path needs independent validation with simultaneous translation and measured live finalization latency. Recheck on independent callers before claiming production readiness.

**Standalone models.** Each model received the whole recording without browser gating. SraVaani consumed contiguous 80 ms packets as fast as possible and finalized once. Whisper used the highest-ranked language among English, Hindi, Malayalam and Tamil, beam size five, no language prompt and no repetition guard. Some outputs included many extra words or the wrong script. These scores apply to this decoding configuration only. In particular, the app's separate Whisper fallback uses different settings.

Median time to process the entire recording on the laptop GPU was 1.83 s for SraVaani, 4.02 s for Large v3 and 1.04 s for Turbo. These timings include decoding work that streaming could perform during speech. Model startup, compilation, memory pressure and overlapping background work make them unsuitable for comparing live latency.

## Local reproduction

Use the local environments and audited panel described in [Full phrase](full-review.md). The browser harness needs Chrome and playwright-core. All outputs stay in the ignored panel directory. Run each recognizer separately with the server stopped to reduce resource contention.

- In the Gama environment, run `python multilingual_panel.py sra6` with the verified SraVaani Live snapshot.
- In the server environment, run `python multilingual_panel.py turbo` with the installed Turbo pack. Run `python multilingual_panel.py large-v3` with Systran/faster-whisper-large-v3 revision edaa852ec7e145841d8ffdb056a99866b5f0a478 in `.asr-panel/large-v3`.
- The old replay used the server at a2757a9 with the Malayalam encoder, hybrid support and route confidence enabled. The Gama page used full review and filtering, with hybrid drafts unchecked. Run `node replay-panel.cjs old` against that version. For the new run, start the current server with `start.cmd` and run `node replay-panel.cjs new`. Use a fresh output filename for a repeat, since the harness resumes completed clips by hash.
- Run `python multilingual_panel.py report --accuracy` in the server environment with the panel dependencies available. The report verifies matching hashes and skips incomplete panels.
