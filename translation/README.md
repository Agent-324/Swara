# Local translation trials for Swara

Swara uses the direct Bodhan adapter for [live translation](../docs/live-translation.md). This page describes the standalone text benchmarks and model installation. Both the local CLI and the live Bodhan adapter use only local translation models.

## Test design

[The 30 written examples](calls.tsv) are original call-like phrases. The first 24 span all 12 directions between Malayalam, Tamil, Hindi and English. Twelve translate mixed speech into English, including three Romanized turns. Six go from English to Indian languages. Six mix English with an Indian source language and target another Indian language. Source and target labels are supplied. There is one reference per example.

Six additional examples form three contrastive pairs. The current words stay identical, but the previous turn changes the intended meaning of bank, bat or date. We ran each twice, with and without the previous sentence. The adapter translates both sentences together and keeps the last if it can separate them. It retries the current sentence alone if it cannot. This heuristic suits these short test cases. It can drop a clause in longer conversations. The context metric counts a short list of expected words in the output. It does not measure general fluency or conversation quality.

chrF++ measures character and word overlap with the written reference. Higher scores indicate closer wording. A fluent paraphrase may score lower. The model can also reverse a negation and still score well. In particular, both smaller systems translated Tamil case 5 as a cancellation. The speaker explicitly says the meeting was **not** cancelled and will be online. Both systems left substantial Latin-script source text in examples 4, 8 and 12.

## Recommendation

Test Bodhan Indic-Translate Q4_K_M in direct mode first for laptop calls. It preserved the Tamil negation that both small models reversed and conveyed all three Romanized turns. Direct translation improved the six Indian-to-Indian cases over the English pivot on this set and avoided a second decode. Treat this as an experimental route. The upstream model explicitly targets English pairs.

Bodhan still changed Ravi to Rabi, added an unspecified time of day in case 1 and missed the intended meal reference in case 23. In the last case, both direct translation and the English pivot produced an unreliable instruction. Never use these results to justify safety-critical translation. The smaller IndicTrans2 pair is the CPU candidate for limited memory. Its weak handling of Romanized text and Tamil negation needs more testing.

Before live integration, measure end-of-speech to translated text on the same device with Gama and Shruti running. Feed the same conversations as reference text and actual captions to separate upstream recognition errors. Include natural code switching, human judgments and a held-out set of conversations. The current benchmark is text only.

## Measurements

| Model and configuration | Core chrF++ | Mixed into English | Indian pairs | Median ms | p95 ms | Sense hits with context |
|---|---:|---:|---:|---:|---:|---:|
| Bodhan Q4_K_M direct, GPU | 67.7 | 67.3 | 75.2 | 193 | 258 | 5/6 |
| Bodhan Q4_K_M English pivot, GPU | 64.2 | 67.3 | 61.2 | 217 | 447 | 5/6 |
| IndicTrans2 CPU, greedy | 53.7 | 50.4 | 61.6 | 284 | 1,019 | 5/6 |
| IndicTrans2 GPU, greedy | 56.3 | 53.1 | 64.6 | 630 | 1,203 | 5/6 |
| IndicTrans2 GPU, beam 3 | 57.1 | 53.1 | 64.3 | 738 | 1,461 | 5/6 |
| NLLB CPU, greedy | 58.9 | 57.5 | 59.7 | 666 | 802 | 3/6 |
| NLLB GPU, greedy | 57.6 | 54.3 | 60.8 | 94 | 457 | 3/6 |
| NLLB GPU, beam 3 | 59.3 | 56.8 | 66.4 | 521 | 683 | 3/6 |

Bodhan's median for the six Indian pairs was 180 ms direct and 439 ms via English. With the previous sentence, Bodhan and IndicTrans2 went from 3/6 to 5/6 sense hits. They still translated the dried fruit as a calendar date. NLLB went from 2/6 to 3/6. Bodhan direct took a median 308 ms with context on these six cases. Test code-mixed multi-turn context on more speakers before generalizing those results.

Latencies in the table cover the 24 core items. NLLB greedy on the GPU was fastest in the final pass but especially variable. Its median was 403 ms during the earlier download-heavy pass. The 5.30 GB Bodhan file requires testing alongside ASR to assess memory contention. The two IndicTrans2 weight files total about 437 MB.

The latency measurements are wall time for a single translation after two warm-up requests. They include tokenization, decoding, context extraction and any English pivot. They exclude ASR, cold model loading, network transport between callers and TTS. Each row is a single pass. The smaller models were rerun sequentially after the downloads finished. The RTX 5060 laptop ran each translator separately from live ASR. Power state, contention and cache effects can change the ranking. Treat these as screening results. Test sustained two-way calls alongside ASR before choosing a production configuration.

## Models and setup

Model weights are excluded from Git. Download only the packs needed for a given test, under `.asr-panel/mt`. Review each upstream license before deployment.

| Folder | Local checkpoint | Pinned revision |
|---|---|---|
| indic-en | [IndicTrans2 distilled to English](https://huggingface.co/Snifts/indictrans2-indic-en-dist-200M-ct2-int8) | 2c6c48eb962cef82888462747bcd002c97b258bb |
| en-indic | [IndicTrans2 distilled from English](https://huggingface.co/zaidwhys/indictrans2-en-indic-dist-200M-ct2-int8) | abf8512c45febe9cc9fbb30ee781bb3be4f18956 |
| nllb | [NLLB distilled 600M INT8](https://huggingface.co/mydubber-org/nllb-200-distilled-600M-ct2-int8) | 9e63a771e9ec358ef812d2ea149d97e16d5f8cee |
| bodhan | [Indic-Translate Q4_K_M](https://huggingface.co/Bonenk/indic-translate-GGUF) | 5ff8e645285b3bb4343c6abd2987f7f73f70490e |

[AI4Bharat's IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) uses two 200M models and a Devanagari script conversion. We use a lightweight Indic NLP and Moses preprocessing adapter. [Meta NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M) supports direct translation across the test languages and its weights are noncommercial. Both run with CTranslate2, using INT8 on CPU or INT8 with FP16 computation on CUDA. [Bodhan Indic-Translate](https://huggingface.co/bodhan-ai/indic-translate) uses the model card's single-turn translation template. IndicTrans2 and the pivot configuration of Bodhan translate between Indian languages via English.

## Reproduction

In a separate environment install ctranslate2, numpy, sentencepiece, sacrebleu, indic-nlp-library, pandas and sacremoses. On this laptop the optional dependencies are in the ignored mt/deps directory. Run from the repository root.

```powershell
$env:PYTHONPATH = ".asr-panel/mt/deps;."
$py = ".venv/Scripts/python.exe"
& $py -X utf8 translation/local.py ml en "ഞാൻ link അയച്ചിട്ടുണ്ട്, പക്ഷേ ഇപ്പോൾ open ചെയ്യരുത്."
& $py -X utf8 translation/bench.py indic --device cpu --beam 1
& $py -X utf8 translation/bench.py indic --device cuda --beam 3
& $py -X utf8 translation/bench.py nllb --device cuda --beam 3
```

Repeat with beam 1 on CUDA and with NLLB on CPU to compare all runs. The runner writes local JSON lines under the ignored model directory. Use `--report` to rescore existing results.

For the laptop GPU, put the unpacked Windows CUDA 13.5 x64 binary and runtime archives from [llama.cpp b13689](https://github.com/ggml-org/llama.cpp/releases/tag/b13689) together in `.asr-panel/mt/llama13`. The model filename is `indic-translate-Q4_K_M.gguf`. The CUDA 12.4 build stalled during initialization on this machine. The benchmark uses the local completion endpoint on port 8794 with a 2,048-token context, greedy decoding and a limit of 96 new tokens.

For live captions Swara starts this service automatically. For standalone tests with Swara stopped, run `pwsh -File translation/start-bodhan.ps1` in its own terminal. Wait until it is ready, then run the following in the repository. Stop the benchmark server with Ctrl+C afterward. It only binds to loopback. Keep it separate from public-facing services.

```powershell
$py = ".venv/Scripts/python.exe"
& $py -X utf8 translation/local.py ta en "நாளைக்கு meeting cancel ஆகல, online-ல நடக்கும்." --engine direct
& $py -X utf8 translation/local.py en ml "We finally reached the bank." --previous "Our boat was stuck in the river." --engine direct
& $py -X utf8 translation/bench.py direct
& $py -X utf8 translation/bench.py bodhan
```

`direct` runs one translation for every direction. `bodhan` uses English as an intermediate language between two Indian languages. Direct Indian-to-Indian translation is an experiment outside the model card's documented English pairs. The CLI defaults to the compact IndicTrans2 CPU adapter when no engine is specified. The benchmark does not download models at runtime.
