# Swara · Voice call translator

Developing with both tools? See the [Codex and Antigravity setup](docs/dual-agent.md) for workspaces, example prompts and review steps.

See the [implementation roadmap](docs/implementation-roadmap.md) for the simultaneous interpretation pilot, voice evaluation and release criteria.

## Live call with a Modal GPU

Check
[Modal billing](https://modal.com/settings) for remaining compute credits
and set the workspace **Spend limit** to **$0** before using this mode.
The free allowance is finite. See [Modal budgets](https://modal.com/docs/guide/budgets).

### Run from Android without the laptop

Install the updated **Swara.apk** on an Android 8+ phone with a current
Android System WebView. On the owner's phone, tap **Set up owner controls**,
enter the private code from `.asr-panel/mobile-owner.txt` once, then tap
**Connect this phone**. The owner code is reusable and grants control of
this room. Keep it private. The app encrypts the saved code using Android
Keystore. Neither caller needs a Modal login.

1. Tap **Start Swara**. Allow time for the GPU to start and check speech.
2. Tap **Share guest invite** before **Join my call**. Guests can open
   the link in their browser or paste it into Swara. Each seat is unique.
3. Choose different languages, confirm microphone sharing and voice
   synthesis, then tap **Join call**. Wear headphones and keep Swara
   in the foreground. Switching apps disconnects your seat.
4. Use Android **Back** to return to the owner screen. Tap **Stop Swara**
   and wait for **Swara is off**. Ending a call alone leaves the room
   available for reconnection. A room closes after three minutes without
   a speech request or 30 minutes total. A disconnected room can expire
   sooner if the gateway scales down.

For the [English ↔ Malayalam pilot](docs/phase1.md), the owner checks
**Simultaneous interpretation** before joining. Check for **Interpreting
as you speak** on both screens. The setting applies to this call only.
A draft can change. Each spoken section has its own replay controls.
**Skip queued voice** stops current and queued translations, keeping the
captions and replays available. Leave the box clear for whole-turn mode.

The deployed **swara-phone** app hosts speech detection, pairing and
WebSockets on one CPU container. A private single GPU worker handles ASR,
translation and voice. Stop invalidates both invites immediately. Modal
can still meter work in progress and idle time while containers scale to
zero. A public page request can wake the CPU. Only the authenticated owner
can start a room. No volume or always-on GPU is configured. Startup checks
the same Starter credit estimate as desktop and fails closed on billing
errors. Keep the workspace $0 limit in place.

### Deploy or update the Android test build

From the configured Windows checkout with its private model pack, synthetic
test WAV and signed-in Modal workspace, verify billing first. Then run

```powershell
$env:PYTHONPATH=".asr-panel/modal-client;.asr-panel/demo-deps"
.venv/Scripts/python.exe -X utf8 demo/deploy_mobile.py --zero-spend-verified
pwsh -File android/build.ps1
```

Repeat deployment before building if the endpoint changed, to pin its exact
origin. The script uses JDK 17, SDK platform 34 and build-tools 34.0.0.
Install `.asr-panel/android/Swara.apk` over the prior test build. It also
accepts legacy desktop invitations. Keep APKs, signing keys and pairing
codes out of Git. To revoke all owner devices, replace the local code with
24 newly generated random hex characters and redeploy. Forgetting a code
on one phone only removes its local copy.

Run `.venv/Scripts/python.exe -X utf8 demo/check_mobile.py` when the room is
off to test an actual two-seat synthetic call. This consumes credits and
stops the test room. To retire the deployment entirely, stop **swara-phone**
in Modal Apps. Relaunching from Android then requires redeployment.

### Desktop shortcut

Double-click **Swara** on the configured Windows desktop. If your login has
expired, use **Sign in** to authorize a new 12-hour session. The shortcut
starts an ephemeral Modal app, mounts the private pack and tests the full
voice pipeline. Allow a few minutes before your demo. Scan a different QR
code on each phone or use **Join on laptop** for one seat. Select different
languages, wear headphones and grant microphone and voice consent.

**Stop Swara** or the window's **×** ends both invitations and checks that
the matching Modal app has stopped. Closing a caller tab only leaves the call.
Keep the laptop awake. The room expires after 30 minutes. If shutdown can't
be confirmed, check **swara-call** in [Modal Apps](https://modal.com/apps).

To reinstall the shortcut after completing the terminal setup, run
`pwsh -File ./install-swara.ps1` in the repository. It binds the launcher
to the current private workspace. The launcher estimates remaining Starter
usage as $30 minus this month's metered cost. It refuses to launch with less
than $2 estimated headroom or any reported billed cost. Billing can lag.
The launcher cannot verify the spend limit or actual credit balance.

Optional **Quick replies** appear under matching captions. A small local
nearest-neighbour classifier suggests fixed replies for greetings, audio
checks, readiness, thanks and goodbyes. Tap one to send it as bilingual text.
There is no automatic reply or additional GPU model.

### Continuous turns and technical terms

The Modal call waits for a speech break (320 ms on short answers and
480 ms on longer turns). A 30-second safety limit still applies. After
the turn ends it translates the full transcript once, then synthesizes
shorter sections internally and sends one joined clip. Long answers take
longer to play and their cadence depends on the translated word order.
Compatible clients receive lossless FLAC. Other clients receive WAV.

English recognition uses hardware context to distinguish DRAM and VRAM
from common transcription errors. The Malayalam voice reads them as
**ഡി റാം** and **വി റാം**. This heuristic can still confuse names or
voltage-regulator terminology. Check the original caption first, then
the translated caption and finally the replay to isolate an error.

For a synthetic two-seat regression, run `powershell -File demo/turn_samples.ps1`
then `.venv\Scripts\python.exe -X utf8 demo/check_launcher.py --turns`.
This uses Modal credits. It checks the two memory terms and a continuous
English sentence, writes test WAVs under `.asr-panel` and verifies shutdown.

### Terminal alternative

1. Run **[project-modal.cmd](project-modal.cmd)**. If prompted, authorize
   the 12-hour login in your signed-in browser. Check the selected workspace.
   Type **START** to mount the verified private Swara voice pack on Modal.
   Only use a private workspace authorized for these models.
2. Wait for the English → Malayalam synthesis checks and **Phone link verified**.
   Open the [laptop dashboard](http://127.0.0.1:8779) and use a separate
   invitation for each caller. Share only the second invite with your partner.
3. Wear headphones, select different languages and agree to microphone sharing
   and AI voice synthesis. Join and speak normally with a short pause between
   sentences. No notebook or Send button is needed.
4. Keep the terminal open and the laptop awake. Click **Stop session** or use
   Ctrl+C when finished. The room expires after 30 minutes. The single GPU
   worker (L40S, L4, A10 or T4) can scale down after two idle minutes, so the
   next turn may be slow.

The laptop detects speech on CPU. Cloudflare relays phone audio and captions.
Modal receives detected phrases and runs Gama, Shruti, Bodhan and DhVaani.
Captions arrive before voice audio. Use non-sensitive test speech only.
The GPU worker uses an ephemeral app with no public inference endpoint or
Modal storage volume. Initial model setup and uploads can take several minutes.

Expressive delivery is the default for new Modal rooms. Run
`project-modal.cmd --standard-voice` for the previous pitch and energy
settings. Run `project-modal.cmd --check-only` to compare four target
languages on synthetic speech without starting a call. This uses compute
credits. The terminal reports PyTorch peak allocations and total device
memory in use at the end of each turn. The latter includes other processes
such as Bodhan and can miss transient peaks.

The single-input Modal worker shares a GPU buffer between large Gama and
DhVaani weights. This trades about 900 MiB of pinned host RAM and two
transfers per turn for lower VRAM use. Keep model calls serial. Use
`project-modal.cmd --resident` for independent GPU allocations, or
`project-modal.cmd --compare-memory` to compare captions and exact WAV bytes
on four synthetic turns in a single worker. Both use Modal credits.

See the [speech synthesis notes](tts/README.md) for the local listening test.

## Project hour · CPU call with optional Colab review

Start **[project-hour.cmd](project-hour.cmd)** on the configured laptop
15 minutes early. Leave the terminal open. The [dashboard](http://127.0.0.1:8779)
shows two invitations. Allow time for Cloudflare to publish the link.

1. Wait for **Phone link verified**. Each caller scans a different QR in
   Chrome or Safari, wears headphones, selects their own language, agrees to
   microphone sharing and joins. Start with English and Malayalam.
2. Wait for **Connected** on both phones. Speak one short sentence at a time.
   You hear the original speech and see captions after pauses. Use **Read aloud**
   for a translation if a matching voice is installed on the device.
3. If the QR link fails, stop the room and run
   **[project-hour-backup.cmd](project-hour-backup.cmd)** for a new pair of
   invitations via localhost.run. Tap **Start phrase**, speak for up to eight
   seconds, then tap **Send**. Its free links can rotate and slow down.
   Both providers carry audio and captions. Use only non-sensitive examples.
   Keep the host code private. Stop the session before changing partners.
4. If the network is unreliable, use **Join on this device** on both cards.
   Turn off **Hear original audio** in both tabs and mute the listening tab.
   Swap the muted mic when the other speaker takes a turn. For offline use
   on a configured laptop, open [project-hour-local.cmd](project-hour-local.cmd).

Recognition uses CPU-only faster-whisper for English and Shruti for the
Indian languages. IndicTrans2 translates on CPU. The host uses the existing
`.venv`, `model`, `shruti` and `.asr-panel/mt` installations. No laptop GPU,
paid API, speaker cloning or Colab connection is required for this mode.

### Optional second caption

Both callers can opt into review before joining. Open **Review one turn in
Colab** on the host dashboard and launch [Swara-Review.ipynb](colab/Swara-Review.ipynb)
on a free T4. Run cell 1 once, then use **Copy host code** and paste it into
cell 2's hidden prompt. The code grants access to eligible turns in this room.
Use different languages and run cell 3 after a caption appears. Pause until
both callers see the review. Only the latest turn can be reviewed, for 60
seconds. The main route sends that phrase and its caption to the notebook, where
Gama, public Shruti and Bodhan generate a second result. The backup sends only
the caption for Bodhan to retranslate. No voice ZIP is needed.
Disconnect and delete the runtime when done. A new room requires a new code.

The notebook runs one interactive comparison at a time under
[Colab's restrictions](https://research.google.com/colaboratory/faq.html).
If no free GPU is available, continue the CPU call. The separate clip notebook
below supports voice synthesis.

## Two-person phone demo

1. On the configured Windows laptop, plug in power and double-click
   [project-day.cmd](project-day.cmd). Give the models and HTTPS link a minute.
   The host page opens automatically at http://127.0.0.1:8779. Check for **Voice ready**.
2. Each person scans a **different** QR code in Chrome or Safari. You can also
   join from the laptop. Use headphones and keep the call tab in the foreground.
3. Select your own language and allow the microphone. Both callers must opt in
   to voice imitation for translated playback. Otherwise the call uses original
   audio and translated captions. Wait for **Connected** before speaking.
4. Try English and Malayalam first. Take turns speaking short sentences with
   pauses. Compare **Original** and **Translation** on the received captions
   for clarity, identity, emotion and pace. The buttons show clip lengths.
5. **End call** disconnects both people and clears their on-screen history.
   **Stop session** on the laptop invalidates both invites. Restart to change
   partners. Invites can be reused until stopped or the two-hour timeout.

The laptop runs recognition, translation and synthesis. Internet access is
required for the temporary [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).
Audio and captions pass through Cloudflare and the host laptop. Anyone with an
invite can take its seat. Only share privately and avoid sensitive conversations.
Audio for replay is kept in browser memory during the call. The host dashboard
and model endpoints stay on loopback. No Azure or AWS account is needed.

If campus Wi-Fi blocks the tunnel, try a phone hotspot. For a laptop-only test,
run `project-day.cmd --local` and open both seats locally. Use headphones and
mute the idle tab. The first run uses `uv` to install the demo dependencies
and downloads a checksum-verified Windows x64 tunnel client for online calls.

## Google Colab

Use [Swara.ipynb](colab/Swara.ipynb) for one recording at a time in English,
Malayalam, Tamil or Hindi. The models run inside the Colab VM. The notebook
does not expose a public call server or require a paid API key.

1. Open the notebook in Colab and choose a free T4 GPU. If no free GPU is
   available, try again later. Run cell 1 to download the public models.
2. Upload `.asr-panel/Swara-voice.zip` to `/content` via the Files sidebar.
   Keep this pack private. On a configured machine with authorized DhVaani
   weights and the adapted Malayalam encoder, `python colab/private_pack.py`
   builds the pack using the checksums in `colab/pack_manifest.json`.
3. When both transfers finish, run cells 2 and 3. Wait for **Swara ready**.
   To translate a clip, choose both languages in cell 4 and confirm speaker
   permission before uploading a short recording. Audio is sent to Colab.
4. Choose **Runtime → Disconnect and delete runtime** when finished. Repeat
   steps 1–3 on a new VM.

After changing the Python modules, rebuild the notebook with
`python colab/build.py` from the repository root. It embeds the inference
code and checksums so the runtime can start without access to this Git repo.

## Standard local app

On the configured Windows laptop, run `start.cmd` and open
[the local app](http://127.0.0.1:8765/). Use `start.cmd --cpu` to force
CPU inference. Stop the old server with Ctrl+C before switching modes.
Wait for **Gama · streaming** and check the CPU or GPU label. The app picks
Gama when it becomes ready unless you selected an engine or a batch-only native-script option. Choosing a
language pair during startup keeps that pair when Gama becomes available.
Whisper and IndicConformer are also available as a separate batch mode.
GPU startup prepares Whisper in the background. CPU mode loads the batch
model on first use to conserve memory, which can delay that first request.

### Default captions for translation

On a configured laptop, use **Gama**, **Auto-detect**, **Full phrase** and
**Detect quiet speech**. These are selected automatically when available.
If the caller consistently uses a known pair, set **Spoken language** to
Tamil, Malayalam or Hindi with English. The fixed options under **Shruti
review** only show a second opinion.

Try **Test my microphone** or replay a recording. Gama streams drafts.
During a pause Swara starts a local Shruti review. If speech resumes or
the selected pair changes, the early result is discarded. Gama covers
uncertain routing and unavailable models. Expand a changed caption to see
the original. [ASR evaluation and translation handoff](docs/asr-baseline.md).

The Silero detector sends all frames to the local worker, including silence.
It boosts quiet audio and can bridge a dip in speech confidence for up to
four 80 ms packets inside an active phrase. Clean silence still closes a
turn after four packets. It cannot separate overlapping speakers. Disable
**Detect quiet speech** to use the basic volume detector.

### Live offline translation

When the [Bodhan Q4_K_M pack and llama.cpp runtime](translation/README.md#reproduction) are installed, start Swara as usual. Wait for **Bodhan · on this device** and choose **Translate into**. English is the initial target. Malayalam, Tamil, Hindi and Off are available. The original caption appears first and its translation follows underneath. Each listener chooses their own target. This adds text translation to microphone tests, recordings and incoming call audio. Voice playback is optional.

If you know which Indian language is being mixed with English, choose that pair under **Spoken language**. Use **Auto-detect** when the language can switch between phrases. Watch the third timing field for the delay from the end of speech to translated text.

Use `start.cmd --no-translation` to skip loading the translator and free GPU memory. Choosing **Off** in the browser just stops new requests. Missing model files leave ASR available. [Live measurements, limitations and test commands](docs/live-translation.md).

### Local translated voice (experimental)

With the speaker’s permission, select a translation language, enable **Play translation in the speaker’s voice** and wait for **Ready**. Start captions for incoming call audio, test the microphone or replay a recording. Use headphones. The call player’s mute control silences the original audio independently. Each listener enables playback on their own device. Swara never sends the synthesized voice back through the microphone track.

[DhVaani setup and call tests](tts/README.md) cover English, Malayalam, Tamil and Hindi. The model can omit words or change meaning. Keep the original speech and captions available.

### Translation benchmark

[Local translation tests and setup](translation/README.md) cover code-mixed English, Malayalam, Tamil and Hindi. The benchmark runs separately from the caption service. See [online versus local results](docs/cloud-benchmark.md) for the optional synthetic speech, translation and caption replay tests.

### Alternative Shruti finals with Gama drafts

Choose **Shruti · Gama drafts · local** under **Recognition engine** and
**Auto-detect** under language. Both local Shruti packs must be installed in
the Gama environment. A known Tamil or Malayalam pair can also be selected.
The automatic route uses Gama's streaming script and available local audio
evidence to choose one bilingual model per phrase. It can switch between
Tamil–English and Malayalam–English in the same call. Hearing both Indian
languages within one phrase remains difficult.

Shruti runs on the CPU as soon as an existing pause starts. Its final can
replace the opening or the whole draft. If the language is uncertain, the
worker is busy or late, numeric strings disagree, or output is implausible,
Gama covers the turn. No caption waits for the CPU model. The progress line
identifies the source. Expand a changed line to compare it with Gama. On the
fast path this comparison is the last Gama draft, which may be incomplete.
Shruti finals do not have Gama's word-level correction controls. Existing
manual corrections keep Gama in charge until cleared. The Gama engine with
automatic review remains available for more stable drafts.

For local file replay Swara finishes the last 80 ms packet and supplies
four quiet packets so the final phrase gets the same pause as live audio.
This padding is confined to file playback. Stopping a live session can
still flush the last phrase directly to Gama.

Swara checks Shruti's first word against the two most recent distinct Gama
drafts. It can retain an established opening when the spellings or adjacent
words agree. A new script or conflicting evidence can still change the first
word. In Malayalam, when Gama repeatedly wrote an English word and Shruti
wrote a matching pronunciation in Malayalam, Swara can restore the Latin
spelling and keep a recognized Malayalam ending. It skips ambiguous matches.
Both checks use text already available at finalization.

See the [stability and Malayalam results](docs/stable-captions.md) and the
[original primary ASR comparison](docs/shruti-primary.md).

An optional [adapted Malayalam decoder](docs/ml-adaptation.md) can be
enabled with `start.cmd --ml-adapted` after local installation. It recovered
two more tagged English words on held-out speech but increased overall
Malayalam word error. Use `start.cmd --ml-base` to request the original pack.

The separate [Malayalam acoustic encoder experiment](docs/acoustic-encoder.md)
is selected automatically when installed and validated. It recovered
seven additional tagged English words in 40 held-out Malayalam mixed clips.
Use one experimental Malayalam pack at a time.

### Acoustic routing and transcript confidence

The [routing experiment](docs/routing.md) reuses Gama's audio features to
choose between Tamil and Malayalam, then checks the recognizers' token
scores before accepting a Shruti final. After local training, run
`start.cmd --hybrid --ml-encoder --route-confidence`. Choose Shruti with
automatic language detection. This mode is optional. Routing improved on
the test speakers, while the confidence checks sometimes rejected a better
Shruti transcript.

### Faster Shruti on Windows

The [optional CPU optimization](docs/shruti-speed.md) combines decoder operations
and starts reviewing a possible pause before it is confirmed. After building
the local library, add `--fast-shruti` to the existing start command. The
original decoder remains the default. The experimental mode increased live
word error on the held-out speakers despite faster processing.

### Optional early drafts

Run `start.cmd --hybrid` for the experimental local GPU mode. When Gama is ready,
select **Show early SraVaani drafts** under **Live captions**. Leave it off
for ordinary Gama captions. Pick Tamil + English or Malayalam + English when
you know the pair. Auto can show the wrong script in the first few words.

SraVaani sees at most the first 1.2 seconds of each phrase, with 80 ms of
lookahead. Gama listens from the start and takes over at its first output.
Only Gama's final caption, including its local checks and corrections, goes
to the transcript and the `speech-final` event. Early drafts can change.
Auto now protects mixed sentences with two or more distinct words in the
same Indian script from replacement by an all-English review.

The extra mode uses the existing gated SraVaani snapshot and local dependencies
on this laptop. See [benchmark setup](docs/code-mix-live.md) for the exact
snapshot and versions. If CUDA, weights, dependencies or GPU memory are
unavailable, the server keeps ordinary Gama. Use `start.cmd` without the flag
to avoid loading the second model. [Hybrid measurements](docs/hybrid-test.md)

For a call, use two
browser windows, exchange the invitation and reply, and start captions on the
receiving side. The loopback server serves this laptop only. Call audio goes
to the other peer through WebRTC. Recognition runs locally. Interim captions
can change. Only the final transcript is emitted as a `speech-final` event
with `detail.text`. A successful local translation emits `translation-final` with the original text, translation, target and timing.

### Local Tamil and Malayalam review

Choose **Gama**, **Auto-detect**, and **Fast Auto** under **Shruti review
for Gama** to prioritize a short pause. This requires both packs in the live
worker. Gama streams the drafts. During a pause, Swara chooses Tamil–English
or Malayalam–English for that phrase using the draft and any available audio
hint. If both Indian scripts appear together, the automatic reviewer abstains.
It can switch pairs between phrases. Each Shruti model still covers one pair.

The reviewer uses the CPU during the existing pause. It skips busy or late
reviews. When a whole suggestion fails the agreement check, Swara aligns
matching words and can use just the parts that fit. For example, Gama can
keep “Zoom” while Shruti supplies “meeting” in the same Malayalam sentence.
New English words in a partial change need a similar consonant pattern in
the original. A final word check compares individual spellings with Shruti,
the existing local vocabulary and up to eight recent Gama drafts for that
phrase. It can correct a likely misheard English word or restore Latin script
for matching sounds. It protects the opening word, numbers and repeated
English words. Common call terms like “ഹലോ” and “ஹலோ” display as “hello”
from the draft onward. This spelling pass also works when Shruti is busy.
Expand a changed line to check the original. Automatic mode skips late
English checks. [English word selection results](docs/word-selection.md)

Select **Off** for the standard Gama checks. Select a fixed
Shruti pair for a separate suggestion that leaves the final caption alone.
See the [combined caption test](docs/fusion.md) and
[earlier speaker and latency tests](docs/generalization.md).

For a fresh installation run `uv pip install --python .venv shruti-onnx==0.2.0`.
For automatic review also run
`uv pip install --python .gama-env --no-deps shruti-onnx==0.2.0` in the
configured Gama environment with ONNX Runtime.
Copy the contents of each desired `<code>/onnx-int8/` directory from
[Udgam Labs Shruti ONNX](https://huggingface.co/udgamlabs/Shruti-ONNX/tree/a15d53d46583a36213432797e4f5318d9f552437)
into `shruti/<code>/` where the code is `ta`, `ml` or `hi`. Restart Swara.
The optional packs are excluded from Git. See the [local comparison](docs/asr-study.md).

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
that example. These learned draft corrections never override a final transcript.
The session retains up to 32 such examples. Forget corrections clears
both the automatic examples and the manually entered corrections.

## Tamil and Malayalam with English

Use **Gama** with **Auto-detect** when the caller may switch languages. The
caption area shows the languages estimated from the writing systems in the
text. A separate audio hint appears when the local acoustic model supports
Tamil or Malayalam in the caption. English in Latin script is an estimate.
Romanized Tamil or Malayalam can look English. Choose a bilingual setting
when you know the pair.

Auto checks disputed spellings against a second local decoder during speech
or the existing pause. Late results are skipped. A small list in
`code_mix.py` restores English spellings of familiar borrowed words in a
native sentence. Select **Mixed-language adjustment** under a changed
caption to inspect the original. See [measurements and limitations](docs/code-mix-v2.md).

## Optional Gemini captions

Run `start.cmd --gemini` to enter the API key in a hidden prompt. Add
`--hybrid` for the optional local draft engine. An existing `GEMINI_API_KEY`
environment variable also works. Selecting a cloud engine sends audio to
Google and may incur charges. Gama stays local.

- **Gemini Transcribe Live 1 · cloud** streams audio including pauses to
  Google in 16 ms packets through the local relay on port 8767. The default
  Live selection hints English, Hindi, Malayalam and Tamil. Choose a bilingual
  option to hint only that pair, or Auto-detect to send no language hints.
  The app shows Gemini's language when supplied and identifies the writing
  systems in the latest caption separately. Mixed speech can still come back
  in Latin letters. Wait for Listening before speaking. Drafts can change
  until Google returns a final caption. For existing installs run
  `uv pip install --python .venv websockets==17.4` before restarting.
  Quiet speech enhancement adjusts the input level and attenuates steady noise.
  It cannot separate nearby speakers. The meter shows input level and gain.
  On calls, the sender can also choose **Preserve quiet speech** before connecting.
  Mixed-script recovery compares repeated drafts with the final and may make
  mistakes. Expand a changed caption to see the original. Spelling alignment
  uses the local Whisper vocabulary when installed. Optional Gama previews
  use more CPU and never supply the final caption in this mode.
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
