// Browser microphone rates vary. Accumulate fractional input samples into
// 16 kHz bins before emitting the 80 ms frames expected by Swara.
class CallMic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Int16Array(1280);
    this.offset = 0;
    this.sum = 0;
    this.phase = 0;
  }
  process(inputs) {
    const x = inputs[0]?.[0];
    if (!x) return true;
    for (const sample of x) {
      let left = 16000;
      while (left > 0) {
        const width = Math.min(sampleRate - this.phase, left);
        this.phase += width;
        this.sum += sample * width;
        left -= width;
        if (this.phase === sampleRate) {
          const value = Math.max(-1, Math.min(1, this.sum / sampleRate));
          this.samples[this.offset++] = Math.round(value * 32767);
          this.phase = this.sum = 0;
          if (this.offset === 1280) {
            this.port.postMessage(this.samples.buffer, [this.samples.buffer]);
            this.samples = new Int16Array(1280);
            this.offset = 0;
          }
        }
      }
    }
    return true;
  }
}
registerProcessor("call-mic", CallMic);
