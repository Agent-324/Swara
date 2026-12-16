// Send each sample once. Endpointing delimits turns without delaying partial text.
class LiveCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.filtered = !!options?.processorOptions?.filtered;
    this.maxFrames = options?.processorOptions?.maxFrames || 375;
    this.frame = new Float32Array(options?.processorOptions?.shortFrames ? 640 : 1280);
    this.offset = 0;
    this.quiet = 0;
    this.frames = 0;
    this.previous = null;
    this.noise = 0.001;
    this.onset = null;
    this.closed = false;
    this.port.onmessage = ({data}) => {
      if (data !== 'drain' || this.closed) return;
      this.closed = true;
      // Complete the last packet even when input stops exactly at a frame boundary.
      if (this.offset || this.frames || this.filtered) {
        this.frame.fill(0, this.offset);
        this.sendFrame(true);
      }
      this.port.postMessage({drained:true});
    };
  }

  process(inputs) {
    if (this.closed) return false;
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const sample of samples) {
      this.frame[this.offset++] = sample;
      if (this.offset === this.frame.length) {
        this.sendFrame();
        this.offset = 0;
      }
    }
    return true;
  }

  sendFrame(flush = false) {
    if (this.filtered) {
      const end = flush ? currentTime : currentTime + 128 / sampleRate;
      this.port.postMessage({samples:this.frame, final:flush,
        onset:end - (flush ? this.offset : this.frame.length) / sampleRate, lastVoice:end});
      return;
    }
    let energy = 0;
    for (const sample of this.frame) energy += sample * sample;
    const rms = Math.sqrt(energy / this.frame.length);
    const speech = rms > Math.max(0.004, this.noise * 3);
    if (!speech) this.noise = this.noise * 0.95 + rms * 0.05;
    if (!this.frames && !speech) {
      this.previous = this.frame.slice();
      return;
    }
    const frameEnd = flush ? currentTime : currentTime + 128 / sampleRate;
    this.onset ??= frameEnd - (flush ? this.offset : this.frame.length) / sampleRate;
    if (speech) this.lastVoice = frameEnd;
    if (this.previous) {
      this.port.postMessage({samples:this.previous, final:false, onset:this.onset, lastVoice:this.onset});
      this.previous = null;
      this.frames++; // Count the pre-roll packet toward the server limit.
    }
    this.quiet = speech ? 0 : this.quiet + 1;
    this.frames++;
    const final = flush || this.quiet >= 4 || this.frames >= this.maxFrames;
    this.port.postMessage({
      samples:this.frame, final, quiet:!speech, onset:this.onset, lastVoice:this.lastVoice
    });
    if (final) {
      this.frames = this.quiet = 0;
      this.onset = null;
    }
  }
}
registerProcessor('live-capture', LiveCapture);
