// A separate output context lets a recording finish while its final translation plays.
class LiveVoice {
  constructor(status, started) {
    this.status = status;
    this.started = started;
    this.sources = new Set();
    this.reset();
  }
  reset() {
    this.abort?.abort();
    this.abort = new AbortController();
    for (const source of this.sources) source.stop();
    this.sources.clear();
    this.until = 0;
    this.pending = 0;
    this.queue = Promise.resolve();
  }
  disable() {
    this.enabled = false;
    this.reset();
    void this.output?.close();
    this.output = null;
  }
  async enable() {
    this.disable();
    const output = (this.output = new AudioContext({ latencyHint: 'interactive' }));
    this.status('Loading DhVaani locally…');
    try {
      const [response] = await Promise.all([
        this.request('/voice/start', null, AbortSignal.timeout(95000)),
        output.resume(),
      ]);
      if (!response.ok || output.state !== 'running') throw Error();
      if (this.output !== output) return;
      this.enabled = true;
      this.status('Ready · use headphones and the caller’s permission.');
    } catch {
      if (this.output !== output) return;
      this.disable();
      this.status('DhVaani unavailable. Check the local installation and try again.');
    }
  }
  request(path, body, signal) {
    return fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body,
      signal,
    });
  }
  enqueue(final, chunks, end) {
    if (!this.enabled) return;
    const output = this.output;
    const { signal } = this.abort;
    if (!chunks?.length || this.pending >= 2 || this.until - output.currentTime > 4) {
      this.status('Skipped voice for this phrase · captions continue.');
      return;
    }
    this.pending++;
    // Reserve order before asynchronous translation. Synthesis can run during playback.
    this.queue = this.queue
      .then(async () => {
        const detail = await final;
        if (signal.aborted || !detail || detail.correction) return;
        const { text, translation, target } = detail;
        const body = new Blob([JSON.stringify({ text, translation, target }) + '\n', ...chunks]);
        this.status('Generating translated speech…');
        const before = performance.now();
        const response = await this.request(
          '/speak',
          body,
          AbortSignal.any([signal, AbortSignal.timeout(12500)]),
        );
        if (!response.ok) throw Error();
        const buffer = await output.decodeAudioData(await response.arrayBuffer());
        if (signal.aborted) return;
        const now = performance.now();
        const when = Math.max(this.until, output.currentTime);
        const wait = (when - output.currentTime) * 1000;
        if (output.state !== 'running' || wait > 4000 || (end != null && now + wait - end > 5500))
          throw Error();
        const source = output.createBufferSource();
        source.buffer = buffer;
        source.connect(output.destination);
        source.onended = () => {
          this.sources.delete(source);
          if (!signal.aborted && !this.sources.size && !this.pending)
            this.status('Ready · listening for the next phrase.');
        };
        this.sources.add(source);
        source.start(when);
        this.until = when + buffer.duration;
        this.status('Playing translated speech');
        // Estimate first audible sample, including silence in the synthesized waveform.
        const first = buffer.getChannelData(0).findIndex((x) => Math.abs(x) > 0.005);
        const lead = (Math.max(0, first) * 1000) / buffer.sampleRate;
        const latency = ((output.baseLatency || 0) + (output.outputLatency || 0)) * 1000;
        this.started({
          target,
          ms: Math.round(now - before),
          duration: buffer.duration,
          tail: end == null ? null : Math.round(now - end + wait + latency + lead),
        });
      })
      .catch(() => {
        if (!signal.aborted)
          this.status('Voice skipped · captions continue. If this repeats, turn voice off and on.');
      })
      .finally(() => {
        if (!signal.aborted) this.pending--;
      });
    return this.queue;
  }
}
if (typeof module !== 'undefined') module.exports = LiveVoice;
