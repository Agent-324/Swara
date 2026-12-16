// Buffer speech until a short pause, retaining a little audio before onset.
class PhraseCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.finalOnly = !!options?.processorOptions?.finalOnly;
    this.audio = new Float32Array(16000 * 6);
    this.length = 0;
    this.voiced = 0;
    this.quiet = 0;
    this.nextUpdate = 16000;
    this.phrase = 0;
    this.onset = null;
    this.port.onmessage = () => this.port.postMessage({drained:true});
  }

  process(inputs) {
    const frame = inputs[0][0];
    if (!frame) return true;
    let energy = 0;
    for (const sample of frame) energy += sample * sample;
    if (energy / frame.length > 0.0001) {
      this.onset ??= currentTime;
      this.voiced += frame.length;
      this.quiet = 0;
    } else {
      this.quiet += frame.length;
    }
    this.audio.set(frame, this.length);
    this.length += frame.length;
    const final = this.quiet >= 4096 || this.length + frame.length > this.audio.length;
    if (this.voiced >= 1600 && (final || (!this.finalOnly && this.length >= this.nextUpdate))) {
      this.port.postMessage({
        samples: this.audio.slice(0, this.length), final, phrase: this.phrase,
        onset: this.onset, lastVoice: currentTime + (frame.length - this.quiet) / sampleRate
      });
      this.nextUpdate = this.length + 12800;
    }
    if (final) {
      this.phrase++;
      this.onset = null;
      this.nextUpdate = 16000;
      this.audio.copyWithin(0, this.length - 2400, this.length);
      this.length = 2400;
      this.voiced = this.quiet = 0;
    }
    return true;
  }
}
registerProcessor('phrase-capture', PhraseCapture);
