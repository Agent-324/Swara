# Choosing an offline recognizer for Swara

16 December 2026 · Group 5

## Decision

Use Gama for live captions on the laptop. Leave the API key unset. Choose Auto for open-ended calls, or the Indian language plus English when a pair is known. Try the optional Shruti reading when a phrase sounds wrong. Shruti gets the language pair in advance. Its suggestions stay separate from the caption sent for translation.

No recognition request needs a paid service. Live throughput still depends on the CPU, GPU, RAM, microphone, number of simultaneous speakers and call network. Installing models uses a network connection. Running downloaded models locally avoids service credits and requests-per-minute limits. [Sarvam](https://docs.sarvam.ai/api/getting-started/pricing) offers ₹100 of signup credits and [Gemini](https://ai.google.dev/gemini-api/docs/rate-limits) has service limits, so both fail the unlimited criterion.

## What we measured

The laptop has an Intel i7-14650HX, 16 GB RAM and an RTX 5060 Laptop GPU. The baseline used Swara’s Gama Auto pipeline in CUDA mode, including its local English review and Indic script checks. We replayed 16 kHz audio in real time through the worklet logic and the local WebSocket. The nine recordings yielded 19 phrases. Median first visible text was 685 ms and the 95th percentile was 1,044 ms. Finalization after the last detected speech frame took 398 ms at the median and 685 ms at the 95th percentile. First text may be a word fragment. These measurements exclude call transport, microphone hardware and cold startup.

A second run reduced the silence threshold from 320 to 240 ms. The median final delay fell from 398 to 382 ms but 19 phrases became 23 and word edits rose from 44 to 49. The original setting remains in place. The [measurement table](asr-results.csv) includes per-clip results.

Shruti used its INT8 ONNX language packs on CPU with greedy decoding of complete recordings. It took 341–3,541 ms per complete clip on this run. This is a comparison of two usable configurations. The engines received different language hints and segmentation. The table counts word edits after case and punctuation normalization. Spelling, spacing, digits versus written numbers and script differences can count as errors even when the meaning survives.

| Recording | Reference words | Gama Auto edits | Shruti edits |
|---|---:|---:|---:|
| English reminder | 8 | 0 | 5 |
| Hindi and English banking question | 9 | 0 | 1 |
| Malayalam passage | 19 | 10 | 6 |
| Tamil passage | 9 | 6 | 9 |
| Hindi passage | 24 | 5 | 5 |
| Indian English sample 1 | 6 | 0 | 0 |
| Indian English sample 2 | 9 | 1 | 3 |
| Synthetic Tamil and English | 16 | 7 | 1 |
| **Total** | **100** | **29** | **30** |

Selecting Tamil + English in Gama cut the synthetic clip to 4 edits. One example cannot establish a universal accuracy rate. In a separate replay, Shruti heard “tomato” for “tomorrow” while Gama kept the English word. On a ninth, stitched English–Tamil–Hindi clip, Gama Auto made 15 edits in 30 words. Shruti was excluded there because its packs cover a single Indian language plus English. The total for all nine clips in Gama Auto was 44 edits in 130 words. There was no phone benchmark or broad multi-speaker accent study.

## Model search

The [catalog](asr-catalog.csv) contains 455 distinct Hugging Face repository IDs from 14 searches. It includes conversions, derivatives, adapters and unrelated hits. These are metadata leads. We compared Gama with Shruti above and with SraVaani on a [separate set of conversational excerpts](code-mix-live.md). Language tags and streaming tags can be incomplete. Each search was capped at 200 ASR listings by downloads. Filters were ml+ta+hi, ml+streaming, ml+code-switching and ml+indic. Search phrases were indic-stream, malayalam, tanglish, code-mix, indictranscrib, indicasr, gama, akshara, indic-conformer and saaras. Additional model cards were checked separately.

| Model | Fit for the next experiment |
|---|---|
| [Gama](https://huggingface.co/Thanushttk/gama) | Native streaming, all four target languages, switching within a sentence and English mixed with each Indian language. Its first chunk duration does not measure time to a readable caption. |
| [SraVaani 1.0 Live](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0-live) | Tested locally on the RTX 5060. The 80 ms mode reduced overall character errors on our ten clips but often wrote English words in Malayalam script. See [timings and script retention](code-mix-live.md). |
| [SraVaani 0.5 Live](https://huggingface.co/ARTPARK-IISc/SraVaani-0.5-live) | Low-lookahead streaming CTC option. Evaluate separately for English-heavy conversations. Access gated. |
| [Shruti ONNX](https://huggingface.co/udgamlabs/Shruti-ONNX) | Compact phone candidate. About 53 MB per INT8 pair. Test sustained mobile CPU speed, battery and memory before claiming live phone support. |
| [Pravega](https://huggingface.co/dheeyantra/pravega-streaming-asr-v1) | Streaming with 320 ms chunks and mixed scripts, requires a language code. Candidate for a known pair. |
| [Hima](https://huggingface.co/Prahaladha/hima-asr) and [Akshara](https://huggingface.co/ConvoZenAI/akshara) | Explicit mixed transcription options or support. Need measured streaming delay, license review and accent testing before deployment. |
| [Bodhan Indic Transcribe Flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex) | Mixed-script mode and language ID. Access gated. Consider a second pass after speech ends. |
| [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) and [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) | Already useful as local checks. Swara uses them for targeted verification, with Gama handling continuous input. |
| [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), [Voxtral Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Published language lists do not establish coverage for all four required languages. |
| [Omnilingual ASR](https://huggingface.co/facebook/omniASR-CTC-1B) and [Cohere Transcribe 2](https://cohere.com/blog/transcribe-2) | Broad recognition and accent results are useful leads. No evidence from this test of a single real-time four-language switcher that beats Gama. |

## Next evaluation and a reusable prompt

> Improve one thing in Swara at a time. Run locally on this laptop, without API keys, hosted inference, free trials or paid credits. Keep one audio stream per caller. Compare the baseline and candidate on the same consented recordings, including quiet speech, fan noise, a second voice, names, numbers and mid-sentence Tamil–English, Malayalam–English and Hindi–English switches. Hold out entire speakers. Report first useful word and final delay at the median and 95th percentile, word and character errors, wrong scripts, dropped switches, false captions during silence and memory use. Show actual failures. Keep a change only when its trade-offs are documented and it can be switched off. Distinguish measured results from claims in model cards.

Use word corrections in Auto to adapt recurring words within one call. No speaker profile is saved. Training would need a separate, consented dataset and evaluation on speakers absent from training.
