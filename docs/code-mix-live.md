# Swara · Tamil and Malayalam live captions

16 December 2026 · RTX 5060 Laptop GPU · local inference

The [follow-up hybrid test](hybrid-test.md) covers the optional live drafts and the English review fix introduced after this experiment.

**Keep Gama as Swara’s default for mixed-script captions.** Gama Auto preserved the most English words in Latin letters. Select Tamil + English for known Tamil conversations to reduce excursions into Devanagari. SraVaani at 80 ms is worth testing for Tamil transcription quality. The optimized zero-lookahead mode offers the quickest first draft but often spells English phonetically in Malayalam. Swara’s live server remains unchanged.

## Latency

Each row covers the same ten conversational excerpts, five per language, replayed twice. Times are median / 95th percentile in milliseconds. Each number includes the time needed to collect audio. The lookahead setting is additional context, not the time to a usable word.

| Mode | First draft | First stable word | Final delay | English kept | Character error | Word error |
|---|---:|---:|---:|---:|---:|---:|
| Gama Auto | 684 / 2335 | 1006 / 4715 | 420 / 560 | 26/42 | 35.4% | 59.0% |
| Gama bilingual | 684 / 2333 | 858 / 2572 | 396 / 432 | 24/42 | 34.0% | 57.8% |
| SraVaani 0 ms, optimized | 340 / 658 | 543 / 900 | 389 / 430 | 10/42 | 35.6% | 57.8% |
| SraVaani 80 ms, optimized | 592 / 824 | 748 / 988 | 508 / 573 | 14/42 | 30.5% | 49.4% |
| SraVaani 480 ms, optimized | 744 / 1170 | 1012 / 1170 | 508 / 583 | 8/42 | 31.9% | 47.0% |
| SraVaani 0 ms, standard | 615 / 2010 | 1012 / 2507 | 3284 / 7234 | 10/42 | 35.6% | 57.8% |
| SraVaani 80 ms, standard | 742 / 1781 | 943 / 1984 | 683 / 1770 | 14/42 | 30.5% | 49.4% |

At 0 and 80 ms, the optimized runs produced the same final captions as the standard runs in all 40 comparisons. At 0 ms the median final delay dropped from 3,284 to 389 ms. That improvement alone would not solve the mixed-script errors.

## Code mixing and accuracy

The table uses the optimized SraVaani runs. We counted exact English words in Latin script separately from overall transcript errors. Lower error rates are better. “Both” only checks for the presence of the target script and Latin letters in the same final caption.

| Language | Mode | English kept | Both | Character error | Word error |
|---|---|---:|---:|---:|---:|
| Tamil | Gama Auto | 14/26 | 6/10 | 29.6% | 60.0% |
| Tamil | Gama bilingual | 14/26 | 8/10 | 29.6% | 62.5% |
| Tamil | SraVaani 0 ms | 10/26 | 8/10 | 27.0% | 45.0% |
| Tamil | SraVaani 80 ms | 10/26 | 8/10 | 22.2% | 42.5% |
| Tamil | SraVaani 480 ms | 8/26 | 10/10 | 26.5% | 42.5% |
| Malayalam | Gama Auto | 12/16 | 9/10 | 40.1% | 58.1% |
| Malayalam | Gama bilingual | 10/16 | 8/10 | 37.7% | 53.5% |
| Malayalam | SraVaani 0 ms | 0/16 | 2/10 | 42.6% | 69.8% |
| Malayalam | SraVaani 80 ms | 4/16 | 4/10 | 37.3% | 55.8% |
| Malayalam | SraVaani 480 ms | 0/16 | 0/10 | 36.3% | 51.2% |

- **Tamil** · Gama Auto preserved “Turkish Coffee” but continued in Devanagari. The bilingual mode stayed in Tamil and Latin letters but still garbled the following words. SraVaani at 80 ms wrote “talkish coffee” and missed the Tamil continuation. On a different clip it correctly kept “method” and “start” within the Tamil sentence.
- **Malayalam** · Gama Auto retained “positive impact” twice, though one replay lost the rest of the Malayalam. SraVaani wrote “പോസിറ്റീവ് ഇമ്പാക്ട്”. That is a script miss even though the phrase is recognizable. At 80 ms it preserved “action movie” in Latin letters. More context at 480 ms did not fix English retention.
- **Interpretation** · The two repeats test consistency and add no new speakers. Script-sensitive scoring penalizes transliteration, colloquial spelling, digits and suffixes. No semantic accuracy or accent-wide success rate was measured. A faster wrong word is still wrong.

## Test conditions

For [SraVaani 1.0 Live](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0-live), access was granted and the model, tokenizer and preprocessor hashes matched revision `291201c5d96db78d8dcad2ad1f94d381a9fa10c4`. The PyTorch 2.11.0+cu128 wrapper ran in FP32 on CUDA with Transformers 4.57.3. The benchmark redirects hard-coded CPU mask and index creation to CUDA in memory. The downloaded files stay unchanged.

The standard SraVaani runs used a one-second silent warm-up per pass. At each setting the first spoken clip stalled for about 17 s before the first text. Those results remain in the table and raw measurements (kept locally in `code-mix-live.csv`). The same clips took 646 and 861 ms on the second passes. The optimized runs use one CPU thread, disable TorchScript execution optimization, keep scalar constants on the host and replay full encoder chunks with CUDA graphs. Each context used a separate speech warm-up with the first Tamil clip and a fresh stream for every measurement. The first warm-up took 23.7 s after model loading. This is a warm runtime comparison. The changes were tested together, so the timings do not isolate the contribution of GPU graphs alone. A CPU test process briefly overlapped the first 480 ms pass. Treat the timings as indicative.

The excerpts come from [Sarvam AI Indic DiarBench](https://huggingface.co/datasets/sarvamai/indic-diarbench), revision `92877bad8aab6e598167d91c6ee02aa8ca6ede09`, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We trimmed near-field conversations to annotated turns and substituted the parenthesized English spellings for local transliterations, replacing hyphens in those spellings with spaces. Filenames combine sample ID and zero-based turn index. All audio hashes matched across conditions. Blank English review flags indicate the first Gama runs predated that field.

Every stream received 16 kHz mono audio at call speed in 80 ms packets. Gama used Swara’s local WebSocket with review logic. SraVaani used its in-process streaming wrapper. The test excludes microphone capture, phone hardware, acoustic filtering, startup and network transport. We measured neither whispers nor noisy live calls.

- First draft starts at the annotated clip boundary and ends at the first nonempty draft.
- First stable word is the earliest time the first word matches the final caption and stays unchanged.
- Final delay starts at the end of the clip and includes packet padding and 320 ms of trailing silence.
- English retention counts exact case-insensitive Latin word matches with repetition counts, including names. Order and apostrophes are ignored. Error rates aggregate edits over all reference characters or words.

## Reproduction on this laptop

Run the Gama commands twice with the app running. Run SraVaani separately with the GPU free. The SraVaani benchmark executes the trusted local model wrapper. The local audio and dependency directory are excluded from Git.

```powershell
$py = ".\.gama-env\Scripts\python.exe"
$clips = ".asr-panel\clips.tsv"
& $py -X utf8 compare_streams.py $clips --engine gama-auto
& $py -X utf8 compare_streams.py $clips --engine gama-pair

$env:PYTHONPATH = "$PWD\.asr-panel\deps"
$env:HF_HUB_OFFLINE = "1"
$model = "$HOME\.cache\huggingface\hub\models--ARTPARK-IISc--SraVaani-1.0-live\snapshots\291201c5d96db78d8dcad2ad1f94d381a9fa10c4"
& $py -X utf8 compare_streams.py $clips --engine sravaani --model $model --right 0 1 0 1
& $py -X utf8 compare_streams.py $clips --engine sravaani --model $model --right 1 0 6 1 0 6 --cuda-graph --primer .asr-panel\tamil_001_3.wav
```
