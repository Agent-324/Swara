// Run locally with node --test live-capture.test.cjs. No GPU or microphone needed.
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync(__dirname + '/live-capture.js', 'utf8');

function replay(blocks, filtered = false, shortFrames = false) {
  const messages = [];
  let capture;
  const env = {
    currentTime: 0, sampleRate: 16000,
    AudioWorkletProcessor: class {
      port = { postMessage: data => messages.push(structuredClone(data)) };
    },
    registerProcessor: (_, Capture) => { capture = new Capture({processorOptions:{filtered, shortFrames}}); }
  };
  vm.runInNewContext(source, env);
  for (const [count, level] of blocks) {
    const input = new Float32Array(128).fill(level);
    for (let i = 0; i < count; i++) {
      capture.process([[input]]);
      env.currentTime += 0.008;
    }
  }
  capture.port.onmessage({data:'drain'});
  capture.port.onmessage({data:'drain'});
  assert.equal(capture.process([]), false);
  assert.deepEqual(messages.pop(), {drained:true});
  assert.ok(messages.every(m => m.samples?.length === (shortFrames ? 640 : 1280) && m.lastVoice >= m.onset));
  return messages;
}

test('Gemini Live preserves pauses and pads the last 40 ms packet', () => {
  const frames = replay([[5, 0], [7, 0.5]], true, true);
  assert.deepEqual(frames.map(f => f.final), [false, false, true]);
  assert.ok(frames[0].samples.every(x => x === 0));
  assert.ok(Math.abs(frames[1].onset - 0.04) < 1e-6);
  assert.ok(frames[2].samples.every((x, i) => x === (i < 256 ? 0.5 : 0)));
});

test('filtered mode delivers soft audio, timing and a single final packet', () => {
  const frames = replay([[10, 0],[13, 0.0001]], true);
  assert.deepEqual(frames.map(f => f.final), [false, false, true]);
  assert.ok(frames[1].samples.every(x => x > 0));
  assert.ok(frames[2].samples.slice(384).every(x => x === 0));
  assert.ok(frames[2].lastVoice > frames[1].lastVoice);
});

test('preserves a partial final word and zero-pads only unused samples', () => {
  const frames = replay([[13, 0.25]]);
  assert.deepEqual(frames.map(f => f.final), [false, true]);
  assert.ok(frames[1].samples.slice(0,384).every(x => x === 0.25));
  assert.ok(frames[1].samples.slice(384).every(x => x === 0));
});

test('drain at a frame boundary finishes the phrase exactly once', () => {
  const frames = replay([[10, 0.25]]);
  assert.deepEqual(frames.map(f => f.final), [false, true]);
  assert.equal(frames[0].lastVoice, frames[1].lastVoice);
  assert.ok(frames[1].samples.every(x => !x));
});

test('silence and completed phrases never create extra captions', () => {
  assert.equal(replay([[55,0]]).length, 0);
  assert.equal(replay([[10,0.25],[45,0]]).length, 5);
});

test('pre-roll counts toward the 30 second server limit', () => {
  const frames = replay([[10,0],[3740,0.25]]);
  assert.equal(frames.length,375);
  assert.equal(frames.findIndex(f => f.final),374);
});
