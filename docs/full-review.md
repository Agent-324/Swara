# Full-phrase local captions

Choose **Gama → Full phrase** under Shruti review. Select the expected pair under Spoken language or leave it on Auto-detect. The older pair options under Shruti review only display a second opinion. Fast Auto still favors a short pause and covers Tamil and Malayalam.

Gama streams drafts. At the end of each phrase the browser sends its buffered audio to local Shruti. In Auto, a matching acoustic hint takes priority, followed by a single Indian script in the Gama final. Ambiguous or English-only text stays with Gama. Explicit pairs skip detection. Empty drafts at the endpoint are discarded. Learned edits, missing audio, busy or unavailable models and timeouts retain the Gama final. At most two reviews can be pending, each with a five-second request timeout. Completed captions stay ordered. Expand a changed caption to see Gama.

## Whole-utterance comparison

Mean word error rate per recording, lower is better. One IndicVoices recording per speaker, 12 speakers per language. Each recording contains annotated English. The panel excludes prior Swara speakers and checks audio hashes. Foundation model training overlap is unknown.

| Pair | Gama | Fast Auto | Full Auto | Known pair |
|---|---:|---:|---:|---:|
| Malayalam + English | 55.50% | 56.97% | 51.80% | 50.97% |
| Tamil + English | 54.33% | 55.62% | 41.45% | 41.45% |
| Hindi + English | 37.24% | 37.24% | 23.51% | 23.51% |
| All | 49.02% | 49.94% | 38.92% | 38.64% |

Fast Auto recovered 33 of 71 tagged English words, Full Auto 46, and the known pair 48. Both scripts appeared in 28, 26 and 26 clips respectively. Malayalam fell from 9 mixed-script clips to 5. Full Auto routed 34 correctly, skipped one and misrouted one. The acoustic tie-break was added during analysis, so this is exploratory. A larger independent test is needed.

Gama and Fast Auto used real-time WebSocket replay. Full Auto applies the routing rule to Gama results and uses local HTTP responses on the original complete recordings. Known pair supplies the correct Shruti pack directly. Median additional known-pair HTTP time was 260 ms. Runs overlapped, and one busy request was rerun. These are component measurements. Browser segmentation, padding, live overload and microphone noise can change outcomes. In a separate browser replay, the quiet speech filter kept one Tamil phrase intact that the basic gate split and misrouted.

## Reproduction

Use the local server with --hybrid --ml-encoder --route-confidence and all three packs. With earlier audit panels installed, run the following once against the authorized IndicVoices snapshot. Use Malayalam and Tamil train shards 24 and 25 and Hindi shard 0. Keep all outputs under the ignored .asr-panel directory. Completed rows are reused on resume.

    python speed_panel.py panel <snapshot-directory> --accuracy
    python accuracy_panel.py smart --accuracy
    python accuracy_panel.py full --accuracy
    python accuracy_panel.py report --accuracy
