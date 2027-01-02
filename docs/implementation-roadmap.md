# Swara implementation roadmap

**Goal** — Let two people speak naturally in English, Malayalam, Tamil or Hindi. The listener should hear a continuous translation in the speaker’s recognizable voice, with their pace, pauses and emotional delivery. The owner should be able to run the call from Android with the laptop off.

**First decision** — Translate in meaningful phrases while the speaker continues. Keep a short, revisable ending until the meaning is clear. Never force the voice to finish a sentence just because a timer expired.

[Phase 1 pilot results and test procedure](phase1.md) track the English ↔ Malayalam build. Whole-turn mode remains the default while listening quality and playback lag are under review.

## Starting point

The reference build is `ab5224e`. Keep its whole-turn mode available throughout development.

| Observation | What it means for the next build |
|---|---|
| The [speech detector](../speech_gate.py) normally waits for 320 or 480 ms of quiet. It also closes a turn at 30 seconds. | A short breath can still end a phrase. A continuous speaker can leave the listener waiting. |
| In a local replay of the 11.41 s synthetic English sample, the first turn closed at packet 140, about 11.20 s into the clip. | The [call handler](../demo/modal_call.py) had no finalized audio to translate before then. This wait exists even with an infinitely fast GPU. |
| A direct Modal test received English → Malayalam and Malayalam → English audio 1.27 s and 1.02 s after the source endpoint. | These were two synthetic turns. They measure receipt after an endpoint and exclude the preceding speech and phone playback. |
| The [voice renderer](../demo/turn_audio.py) joins sections before sending one clip. Recognition and synthesis [reuse GPU memory](../demo/shared_weights.py). | Stream playable sections in order. Schedule GPU work serially while the two models share an allocation. |

## Proposed 12-week sequence

The weeks are planning estimates for one team. Advance when the acceptance checks pass. Extend a stage if real callers expose a regression.

| Weeks | Priority and deliverable | Acceptance check |
|---|---|---|
| 1–3 | **1. Simultaneous interpretation.** Build a switchable English ↔ Malayalam pilot, then add Tamil and Hindi. | In 30, 60 and 90 s monologues, play useful speech before the speaker stops, carry context across 30 s, preserve the closing words and avoid duplicate audio. |
| 4 | **2. Reevaluate speech synthesis.** Compare DhVaani with at least two viable zero-shot alternatives on identical human references and verified translations. | Rank per language by intelligibility, identity, delivery, first audio, VRAM and permission to deploy. Keep the current model where no challenger wins. |
| 5–6 | **3. Stabilize voice and expression.** Maintain one clean voice reference per caller and use current speech for pitch, emphasis, pace and pauses. | Blind listeners prefer the new delivery without a meaningful loss of intelligibility or identity. No speaker mix-ups or audible joins in the regression set. |
| 7–8 | **4. Regional accents and vocabulary.** Start with colloquial Thiruvananthapuram Malayalam and English. Extend to other Malayalam regions, Tamil and Hindi with English. | Improve difficult-word recall and spoken pronunciation on held-out speakers. Retain accuracy on ordinary speech in each language. |
| 9 | **5. Reduce end-to-end delay.** Profile capture, recognition, translation, synthesis, transport and playback. Optimize the slowest measured stages. | Meet the timing targets below in warm calls, including the last minute of a long call. Report cold starts and poor connections separately. |
| 10–11 | **6. Reduce VRAM and test edge execution.** Measure full-device peak use, try scheduling and memory reuse first, then test lower precision and local execution. | Each accepted change lowers peak memory and passes the same language and listening tests. Report laptop and phone feasibility separately. |
| 12 | **7. Improve optional AI replies.** Use recent conversation context for suggestions. Abstain when uncertain. | Suggestions stay off the speech path, require a tap and disappear when stale. Call quality and latency remain within the same limits. |

## First three weeks in detail

### Week 1 — Measure the complete path

- [x] Verify the current endpoint behavior on the synthetic long sample.
- [ ] Add call, speaker, turn and sequence IDs to timing events. Track source speech onset, last input frame, first draft, committed phrase, translation, first audio sent, decoded audio and scheduled playback. Keep raw speech and transcript text out of routine telemetry.
- [ ] Use one clock for replay measurements. On two phones, estimate clock offset and uncertainty or record both ends on a single test device. Validate first audible output with an acoustic recording made with both callers’ permission.
- [x] Compare the current whole-turn build and a streaming prototype behind a room-level switch. Keep the existing Android start, share, join and stop flow.
- [ ] Test a private streaming connection from the CPU gateway to the GPU. The deployment warned about `remote_gen()`. Follow [Modal’s migration guide](https://modal.com/docs/guide/migrate-generators), keep service credentials on the backend and verify cancellation, cold starts and idle shutdown before switching.

### Week 2 — Decide when a phrase is safe to speak

1. Feed contiguous 80 ms packets to a persistent recognition stream for each caller. Reuse Gama drafts. Request Shruti review for uncertain Indian-language spans without repeatedly decoding an entire monologue.
2. Compare successive drafts and keep the unstable words editable. Use pauses and clause boundaries as evidence. A timer can trigger a review, never a forced spoken guess.
3. Give Bodhan the committed conversation context and pending clause. Commit only the target words whose meaning is stable. Hold unfinished names, numbers, negation and clauses awaiting a verb. If uncertain, show a provisional caption and wait.
4. Track the exact source interval covered by each spoken phrase. Later revisions can update unsent text. Prevent replaying text already heard. Flush the remaining words at a genuine ending.

**Example.** In “I went to Trivandrum yesterday, and the meeting was cancelled,” the first clause can be spoken while the second is still arriving. In “I thought the meeting was confirmed, but it wasn’t,” preserve the uncertainty and final negation. A premature “the meeting was confirmed” is a failed test even if it was fast.

### Week 3 — Make the listener hear one continuous voice

- Send ordered audio sections as soon as each committed phrase is ready. Group them into one conversational turn for captions and replay. Keep pauses only where they fit the translated meaning.
- Bound the playback queue. Test short acknowledgments, actual interruptions, simultaneous speech and echo. Let the listener interrupt stale playback without silently dropping the next speaker’s opening words.
- Retain enough source context across internal buffer boundaries to preserve words. On reconnect, discard stale results. On a failed voice section, retain captions and offer original audio.
- Test both directions on two physical phones with the laptop off. Keep the pilot optional until the timing and quality checks pass.

## How to evaluate quality

Use identical inputs for baseline and candidate. Keep development speakers separate from the final evaluation. Begin with English ↔ Malayalam and repeat for all 12 directed language pairs. Include short replies, continuous speech, natural code switches, quiet voices, interruptions, accent variation and noisy rooms.

| Measure | Proposed target or decision rule |
|---|---|
| First audible translation | Warm-call median below 2 s from speech onset on examples with an early translatable phrase. Report all examples separately, including delayed or missing outputs. |
| Ongoing interpretation lag | Aim for 1.5–3 s between matching source and translated meaning. Report median and 95th percentile by direction. Check that lag does not steadily grow during 90 s speech. |
| Continuity | Zero lost or repeated phrases at internal boundaries in the scripted tests. Count clipped first and last words, long unexplained gaps and unintended interruptions. |
| Recognition and meaning | Track word and character error rates, code-switched word recall, names, numbers, negation and meaning changes. Score each language separately. |
| Voice | Blind raters score intelligibility, speaker identity, emotion, pace, emphasis and pause placement separately from 1–5. Include “both poor” and “no difference.” Reject gains that trade away clear speech. |
| Resources | Record cold start, peak total GPU memory, host RAM, device heat and credits per connected minute. Include idle time and shutdown. |

### Diagnose one failure at a time

For each missed term, compare the microphone recording, recognized words, translated text and spoken output. Repeat translation using a corrected transcript, then synthesize a verified translation. This separates recognition, translation and pronunciation errors.

- Test *Trivandrum*, *Thiruvananthapuram*, colloquial Malayalam, names, DRAM, VRAM and genuine VRM references. Include counterexamples where a technical correction would change a person’s name.
- Compare the current voice reference against a rolling reference using the same speaker in different moods. Reject noisy, overlapping or replayed audio. Preserve a soft speaker’s identity without learning background voices. Start with the available speech and improve the reference during the call.
- Map pauses and emphasis to equivalent ideas across languages. Preserve clearly observed hesitation or breathing only when it sounds natural. Never invent an emotion or copy unrelated background sound.

## Release and cost controls

- Keep the existing room as the fallback. Test one pipeline change at a time. If a candidate fails, revert the affected stage and record the failure before proceeding.
- Preserve explicit voice consent, independent speaker state and automatic deletion of temporary voice references at call end. Never publish recordings, pairing codes or private model packs.
- Keep the workspace spend limit at $0, check credit headroom before GPU use, retain one GPU maximum and verify scale-to-zero. Avoid persistent volumes. Run offline regressions before any paid-resource test.
- Each milestone produces a reproducible comparison, a short decision note and a tested Git commit. Do not replace the default based on one synthetic call.

**Next task** — Instrument a single 60-second English → Malayalam replay. Plot the first audible translation and the lag of each translated clause against the whole-turn baseline. Use those results to decide how much text Swara can safely commit while the speaker continues.
