# Voice Call Translator · local ASR

On the configured Windows laptop, run `start.cmd` and open
[the local app](http://127.0.0.1:8765/). Use `start.cmd --cpu` to force
CPU inference. Stop the old server with Ctrl+C before switching modes.
Wait for **Gama · streaming** and check the CPU or GPU label. The app picks
Gama when it becomes ready unless you already chose an engine or language.
Whisper and IndicConformer are also available as a separate batch mode.
GPU startup prepares Whisper in the background. CPU mode loads the batch
model on first use to conserve memory, which can delay that first request.

Use **Test my microphone** or replay a local recording. With Gama, enable
**Detect quiet speech** before starting if the volume is low or a steady
fan keeps captions open. The optional detector sends all microphone frames
to the local process, including silence. It uses the Silero v6 model bundled
with faster-whisper. It filters pauses and boosts quiet audio. It cannot
separate overlapping speakers. Leave it off for the original volume detector.

For a call, use two
browser windows, exchange the invitation and reply, and start captions on the
receiving side. The loopback server serves this laptop only. Call audio goes
to the other peer through WebRTC. Recognition runs locally. Interim captions
can change. Only the final transcript is emitted as a `speech-final` event
with `detail.text` for future translation and speech generation.

### Correct a recurring word

During live Gama captions in Auto-detect mode, click an underlined word,
enter one corrected word and apply it. Later final captions use the change
only for the same recognized spelling with a similar acoustic representation.
Green highlights mark corrections. Numbers and words that cannot be aligned
to the streaming output are excluded. The last six captions can be edited.
Up to 32 correction examples live in memory per connection. Forget corrections
clears future replacements. Stopping captions discards the session. This
does not retrain the model or identify speakers on a shared audio track.

In GPU Auto mode, the session also compares English reviews with the
streaming decoder. Two separate high-confidence reviews must agree on a
single-word change with similar acoustic features and matching context
before the app uses it in a later **draft**. A conflicting review resets
that example. Automatic changes never override a final transcript.
The session retains up to 32 such examples. Forget corrections clears
both the automatic examples and the manually entered corrections.

## Optional Gemini captions

To start with Gemini available, open PowerShell in this folder and run
`$env:GEMINI_API_KEY = Read-Host "Gemini API key" -MaskInput`, then
`.\start.cmd`. Use PowerShell 7 for the masked prompt.

- **Gemini Transcribe Live 1 · cloud** streams audio including pauses to
  Google in 40 ms packets through the local relay on port 8767. The default
  Live selection hints English, Hindi, Malayalam and Tamil. Choose a bilingual
  option to hint only that pair, or Auto-detect to send no language hints.
  The app shows Gemini's language when supplied and identifies the writing
  systems in the latest caption separately. Mixed speech can still come back
  in Latin letters. Wait for Listening before speaking. Drafts can change
  until Google returns a final caption. For existing installs run
  `uv pip install --python .venv websockets==17.4` before restarting.
- **Gemini Transcribe 1 · cloud** sends completed phrases to Google.
  Local Gama supplies drafts when available.

Both cloud options use API quota and may incur charges. Gama stays local
and is the default when ready. Start without a key to disable both cloud options.

## Moving to another laptop

Copy the source files and the local model folders `gama`, `indic` and `model`
(about 3.7 GB total). Copy `turbo` for the optional GPU Whisper backend.
The model folders are excluded from Git. Rebuild the two Python environments
on the target laptop. The following commands assume Python 3.12 and uv.
Installation uses the internet. Subsequent inference uses local model files.

```powershell
uv venv --python 3.12 .venv
uv venv --python 3.12 .gama-env
uv pip install --python .venv faster-whisper==1.2.1 ctranslate2==4.9.3 onnxruntime==1.32.0 numpy==2.5.5 av==19.1.0 websockets==17.4
uv pip install --python .gama-env torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .gama-env numpy==2.5.5 av==19.1.0 onnxruntime==1.32.0 websockets==17.4 pyyaml==6.0.4
.\start.cmd --cpu
```

This is the CPU setup. The development laptop uses a CUDA PyTorch build
instead. A fresh installation on a second machine and phone deployment
remain unverified. A phone connected to a laptop would still be using
laptop inference.

## Tests

With Node installed, run `node --test live-capture.test.cjs` for audio framing.
With the server running, use
`.gama-env\Scripts\python.exe -X utf8 benchmark.py --live clips.tsv`.
Each UTF-8 row needs a relative audio path, language (`auto`, `en`, `hi`, `ml`,
or `ta`) and reference transcript, separated by tabs. The live test includes
the worklet's pause detection and the loopback socket. First text can be part
of a word. Final delay is measured from the last detected voice frame.
The offline benchmark omits the parallel language check and browser endpointing.
See `check_calls.py` for the conversational development samples and source.

### Indian English checks

On a GPU, Gama can ask the local Whisper process to check up to eight
seconds of speech during a pause. The stream continues while it runs.
Only an English result ready at finalization can replace the line.
CPU mode skips this optional review. Review does not send audio off-device.

Run `.\accent_samples.ps1` to fetch short English clips from
[VoiceArena MonsoonASR](https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
This selects different speaker IDs and home states from a second page of
the dataset. Home state does not establish a speaker's accent.

```powershell
.gama-env\Scripts\python.exe -X utf8 benchmark.py --live --summary "$env:TEMP/voice-browser-check/accent-check/test.tsv"
```

Word errors are summed over reference words, including deletions on empty
clips. Case and punctuation are ignored. Spelling variants still count.
Timings include only phrases producing text, so also check the empty count.
First text means a draft, not necessarily a complete word.
