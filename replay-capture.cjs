// Feed mono 16 kHz float samples through the browser's actual endpoint detector.
const vm = require('node:vm');
const fs = require('node:fs');
let worklet;
const raw = fs.readFileSync(0);
const audio = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const env = {
  currentTime:0, sampleRate:16000,
  AudioWorkletProcessor: class {
    port = {postMessage: ({samples, final, quiet, onset, lastVoice, drained}) => {
      if (drained) return;
      const data = Buffer.from(samples.buffer).toString('base64');
      console.log(JSON.stringify({data, final, quiet, onset, lastVoice, sent:env.currentTime + (flushing ? 0 : .008)}));
    }};
  },
  registerProcessor: (_, Capture) => { worklet = new Capture(); }
};
let flushing = false;
vm.runInNewContext(fs.readFileSync(__dirname + '/live-capture.js', 'utf8'), env);
for (let i=0; i<audio.length; i+=128) {
  env.currentTime = i / 16000;
  worklet.process([[audio.subarray(i,i+128)]]);
}
flushing = true;
env.currentTime = audio.length / 16000;
worklet.port.onmessage({data:'drain'});
