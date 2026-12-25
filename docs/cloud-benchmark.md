# Swara cloud and local call trials

**Keep Gama Auto with full Shruti review and the quiet speech filter for captions.** For the next local translation experiment use Bodhan direct on a GPU. Keep the original caption visible. A faster cloud caption can still lose a language switch, and a good translator cannot reliably reconstruct missing words. The benchmark makes no changes to live calls.

## What was measured

We used the [written test set](../translation/calls.tsv) and generated six 16 kHz mono clips from it with Gemini 2.5 Flash Preview TTS. Kore read cases 2, 5 and 10. Puck read 3, 7 and 9. Each recognizer received the same WAV for each case it attempted. Hindi case 10 tests a number correction. The other five mix English with Malayalam, Tamil or Hindi. The script labels are based on the written prompts. Synthetic pronunciation and wording can differ from those prompts. In particular, several recognizers heard a different Tamil verb in case 7. A listening review with human recordings is needed to isolate that error.

These are single observations per completed case, with no private recordings. Two synthetic voices cannot establish real accent, noise, whisper or phone performance. Shared demo queues, service load and network conditions affect the timings. No real call was sent to a cloud model.

## Recognition and speech translation

| Recognizer | Clips with output | Both scripts on mixed clips | Expected English tokens in Latin script | Median first text | Median tail |
|---|---:|---:|---:|---:|---:|
| Swara default, CPU browser replay | 6 | 5/5 | 11/11 | 1,328 ms | 1,036 ms |
| Gemini 3.5 Transcribe Live | 6 | 0/5 | 6/11 | 1,351 ms | 634 ms |
| Gemini Transcribe Live 1 | 4 | 0/3 | 0/7 | 936 ms | 297 ms |
| Gemini Transcribe Live 1 with known pair | 3 | 0/2 | 0/5 | 847 ms | 405 ms |
| [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) hosted demo | 6 | 5/5 | 9/11 | Full clip | 3,575 ms request |

Both scripts means any source script character and any Latin word. Token counts match case-insensitive Latin words with multiplicity. English rendered phonetically in another script gets no credit here, even if its meaning is clear. A fully Romanized transcript can score Latin hits without preserving the source script. These metrics measure display behavior. They cannot measure word accuracy.

Google timing starts after WebSocket setup. Tail is time from WAV end to last transcript event. Local times come from the UI relative to detected speech start and end, and can reflect the last segment on split turns. Compare directionally. The hosted demo duration includes queueing and upload after the entire clip is ready. Google received four language hints unless the pair was supplied. Live 1 disconnected on case 7 and stopped before 9. On the same three clips as the pair test, four hints gave 877 ms first text and 353 ms tail. Neither configuration preserved mixed scripts there.

- Both Gemini Live recognizers preserved the Hindi correction of 150 versus 500. Local captions lost the second amount. Live 1 often wrote English in the surrounding script. The 3.5 model sometimes Romanized the entire phrase.
- Three full-clip trials each gave median request times of 790 ms for Gemini 3.5 Transcribe, 1,038 ms for Transcribe 1 and 1,844 ms for prompted 3.5 Flash Lite. None produced both scripts on either mixed clip. Flash Lite direct speech-to-English translated Tamil but transliterated the Malayalam and Hindi inputs.
- Hosted Whisper large-v3 took 4,497 ms and rendered Malayalam in Devanagari. Qwen3-ASR took 13,305 ms and rendered Tamil in Malayalam script. These are demo medians over three clips each. Indic Seamless and the IITM demo returned no usable results.
- [Gemini Live Translate](https://ai.google.dev/gemini-api/docs/live-translate) 4 returned its first audio packet in a median 1,674 ms versus 3,200 ms for 3.5 Preview on cases 2, 5 and 10. We sent 40 ms frames, one second of trailing silence and an end signal. Neither returned the completion signal expected by our harness within six more seconds. All six results are provisional. The version 4 text stopped before the Hindi correction. Version 3.5 preserved it but changed a Malayalam instruction to leave a link unopened into a statement that it was closed. We did not assess audio playback or voice identity.

## Written translation

chrF++ compares wording with a single reference. Higher is closer. It is not a percentage of correct translations. Each cell gives chrF++ and median elapsed milliseconds on identical cases in that column. Source and target were supplied. Local rows reuse [earlier warmed runs](../translation/README.md). Hosted timings include a fresh HTTP request or demo job. The local browser replay used CPU because CUDA was unavailable in this session.

| Engine | All 24 core cases | Cases 1–11 into English | 12 hosted demo cases |
|---|---:|---:|---:|
| Bodhan direct Q4_K_M, GPU | 67.7 / 193 | 66.1 / 204 | 70.8 / 202 |
| IndicTrans2, CPU greedy | 53.7 / 284 | 53.0 / 242 | 51.8 / 328 |
| NLLB, CPU greedy | 58.9 / 666 | 60.9 / 724 | 56.7 / 717 |
| MyMemory anonymous API | 74.9 / 1,066 | 72.1 / 1,106 | 78.6 / 977 |
| Gemini 3.5 Flash Lite | — | 71.2 / 877 | — |
| TranslateGemma 4B demo | — | — | 60.9 / 19,818 |

The 24 cases cover 12 translation directions. The demo subset was 2, 4, 5, 8, 10, 12, 13, 15, 17, 19, 22 and 24. TranslateGemma reversed the Tamil instruction to avoid hurrying in case 22. MyMemory preserved it and handled the meal reference in case 23. Its [anonymous limit](https://mymemory.translated.net/doc/usagelimits.php) is 5,000 characters per day.

Gemini 3.5 Flash Lite preserved Ravi's name and avoided adding PM to an unspecified time. Both Gemini 2.5 Flash and 3.5 Flash Lite used the previous sentence to change the financial sense of bank to riverbank in case 25. One context check is insufficient for a ranking. On the four common core prompts 2, 4, 5 and 10, 2.5 Flash scored 60.2 at 1,411 ms versus 64.0 at 873 ms for 3.5 Flash Lite. Both hit [API limits](https://ai.google.dev/gemini-api/docs/rate-limits). Gemini 3.8 Flash, Gemma 4 31B and the TranslateGemma 27B demo produced no scored results.

## Translating actual captions

We also passed saved ASR outputs to three translators with the correct source language supplied. Cells show chrF++ against the original English reference and median translation-only ms. The four-clip row has a different sample. These numbers exclude recognition time and do not measure live end-to-end latency.

| ASR input | Cases | MyMemory | IndicTrans2 CPU | NLLB CPU |
|---|---:|---:|---:|---:|
| Local default | 6 | 59.0 / 1,050 | 52.3 / 73 | 47.4 / 292 |
| Gemini 3.5 Live transcription | 6 | 63.5 / 1,027 | 33.6 / 91 | 38.9 / 357 |
| SraVaani 1.5 | 6 | 61.6 / 1,036 | 58.0 / 68 | 51.0 / 322 |
| Gemini Transcribe Live 1 | 4 | 57.0 / 935 | 44.2 / 58 | 50.0 / 287 |

All three translators lost the Hindi correction when it was absent from local captions. Both smaller local translators turned an uncancelled Tamil meeting into a cancelled one. MyMemory preserved the negation on local captions, but introduced a condition on Gemini 3.5's Romanized input. A higher aggregate score can hide a change of intent. Bodhan was not rerun on ASR outputs in this CPU session.

## Next candidates

[Sarvam's Saaras documentation](https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras) describes explicit code-mixed script output. Test that mode first, then [Soniox streaming translation](https://docs.soniox.com/translation/supported-languages) and [Sarvam Mayura](https://docs.sarvam.ai/api/api-guides-tutorials/models/mayura). These services require separate credentials. [Deepgram language prompting](https://developers.deepgram.com/docs/nova-3-language-prompting), [Google Chirp 3](https://docs.cloud.google.com/speech-to-text/docs/models/chirp-3), [Azure Speech](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support) and [Cloud Translation](https://docs.cloud.google.com/translate/docs/languages) were documentation checks only. No unlimited hosted service was established.

Before changing defaults, run the same consented human calls through each candidate, verify the spoken reference, and measure number, name, negation and script errors. Use a common clock from microphone onset to first stable text and from speech end to final translation. Measure median and p95 alongside active ASR and compare against the same laptop running Bodhan.

## Reproduce

From the repository root use the project Python environment. Add sacrebleu for scoring and gradio_client 2.7.2 for hosted demos. For the browser replay install playwright-core and Chrome, then start Swara with the default local settings. For offline translation install the [optional local dependencies and weights](../translation/README.md). The direct option also requires the local Bodhan service.

Run only the desired commands. Google calls use GEMINI_API_KEY or a hidden terminal prompt and may incur costs. Hosted tests send synthetic prompts, generated WAVs or saved synthetic caption outputs to the named providers. Keep the ignored .asr-panel/cloud directory exclusively for these fixtures. Completed records are reused, including timed-out interpreter samples. Use a fresh directory for a new trial. Regenerating speech can change pronunciation.

~~~powershell
$py = ".venv/Scripts/python.exe"
& $py -X utf8 online_google.py tts --full
node replay-cloud.cjs
& $py -X utf8 online_google.py live --full
& $py -X utf8 online_google.py live --model gemini-3.5-transcribe-live --full
& $py -X utf8 online_google.py live-pair
& $py -X utf8 online_google.py asr
& $py -X utf8 online_google.py asr --model gemini-3.5-transcribe
& $py -X utf8 online_google.py prompt
& $py -X utf8 online_google.py speech-en
& $py -X utf8 online_google.py interpret
& $py -X utf8 online_google.py interpret --model gemini-3.5-live-translate-preview
& $py -X utf8 online_google.py mt --full
& $py -X utf8 online_google.py mt --model gemini-2.5-flash
& $py -X utf8 public_panel.py sra15 whisper qwen
& $py -X utf8 public_panel.py memory translate4
& $py -X utf8 public_panel.py memory --synthetic-asr local-cpu
& $py -X utf8 cloud_report.py --offline indic
& $py -X utf8 cloud_report.py --offline nllb
& $py -X utf8 cloud_report.py
~~~

Use public_panel.py --help to see the other caption sources and demo names. Select each available source separately to reproduce the MyMemory comparisons. The report intersects completed IDs, excludes partial responses from scoring and leaves saved outputs and audio out of Git.
