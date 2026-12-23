// No lookahead. Assess the current packet before converting quiet floats to PCM16.
class SpeechLevel {
  constructor() {
    this.x = this.y = this.z = 0;
    this.gain = 1;
    this.floor = 0;
    this.envelope = 0;
    this.hold = 6;
    this.minLevel = Infinity;
    this.maxLevel = this.windowFrames = 0;
    this.weight = 1;
  }

  process(samples, enhance) {
    let power = 0, peak = 0;
    for (let i = 0; i < samples.length; i++) {
      const x = samples[i];
      // Two DC blockers reduce low rumble and mechanical vibration.
      const y = 0.96 * (this.y + x - this.x);
      this.z = 0.96 * (this.z + y - this.y);
      this.x = x;
      this.y = y;
      const v = this.z;
      if (enhance) samples[i] = v;
      power += v*v;
      peak = Math.max(peak, Math.abs(v));
    }
    const rms = Math.sqrt(power / samples.length);
    // A fan that starts after silence should not receive sustained speech gain.
    this.minLevel = Math.min(this.minLevel, rms);
    this.maxLevel = Math.max(this.maxLevel, rms);
    if (++this.windowFrames === 16) {
      if (this.maxLevel < 1.35*this.minLevel) this.floor = this.minLevel;
      this.windowFrames = this.maxLevel = 0;
      this.minLevel = Infinity;
    }
    // Follow dips quickly, and learn upward slowly during speech.
    if (!this.floor) this.floor = Math.max(0.000003, rms);
    const rate = rms < this.floor ? 0.21 : rms < 1.6*this.floor ? 0.065 : 0.003;
    this.floor = Math.max(0.000003, this.floor + rate*(rms - this.floor));
    const ratio = rms / this.floor;
    const active = ratio > 1.8 || (peak > 4.3*rms && ratio > 1.25);
    if (active) this.hold = 10;
    else if (this.hold) this.hold--;
    if (enhance) {
      // Soft attenuation instead of cutting frames. Keep low-energy consonants.
      const weight = this.hold ? 1 : Math.min(1, Math.max(0, ratio-1.18)*1.6);
      this.weight += (weight - this.weight) * (weight > this.weight ? 1 : 0.24);
      this.envelope = Math.max(rms, this.envelope*0.973);
      const target = Math.min(192, Math.max(1, 0.055 / Math.max(0.00001, this.envelope)));
      const limit = 0.94 / Math.max(peak, 0.00001);
      const next = Math.min(limit, 0.25 + (target-0.25) * this.weight);
      const start = Math.min(this.gain, limit);
      this.gain = next;
      for (let i = 0; i < samples.length; i++) {
        samples[i] *= start + (next-start)*(i+1)/samples.length;
      }
    }
    return {rms, gain:this.gain, active};
  }
}

// Send each sample once. Endpointing delimits turns without delaying partial text.
class LiveCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.filtered = !!options?.processorOptions?.filtered;
    this.maxFrames = options?.processorOptions?.maxFrames || 375;
    this.live = options?.processorOptions?.geminiLive ? new SpeechLevel() : null;
    this.enhance = options?.processorOptions?.enhance !== false;
    this.frame = new Float32Array(this.live ? 256 : 1280);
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
      if (this.offset || this.frames || (this.filtered && !this.live)) {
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
      const level = this.live?.process(this.frame, this.enhance);
      this.port.postMessage({samples:this.frame, final:flush, level,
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
