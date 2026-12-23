// Run locally with node --test live-capture.test.cjs. No GPU or microphone needed.
const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync(__dirname + '/live-capture.js', 'utf8');

function replay(blocks, filtered = false, geminiLive = false, enhance = false) {
  const messages = [];
  let capture;
  const env = {
    currentTime: 0, sampleRate: 16000,
    AudioWorkletProcessor: class {
      port = { postMessage: data => messages.push(structuredClone(data)) };
    },
    registerProcessor: (_, Capture) => { capture = new Capture({processorOptions:{filtered, geminiLive, enhance}}); }
  };
  vm.runInNewContext(source, env);
  for (const [count, level] of blocks) {
    const input = new Float32Array(128);
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < input.length; j++) input[j] = typeof level === 'function' ? level(i*128+j) : level;
      capture.process([[input]]);
      env.currentTime += 0.008;
    }
  }
  capture.port.onmessage({data:'drain'});
  capture.port.onmessage({data:'drain'});
  assert.equal(capture.process([]), false);
  assert.deepEqual(messages.pop(), {drained:true});
  assert.ok(messages.every(m => m.samples?.length === (geminiLive ? 256 : 1280) && m.lastVoice >= m.onset));
  return messages;
}

test('Gemini Live preserves pauses and pads the last 16 ms packet', () => {
  const frames = replay([[2, 0], [3, 0.5]], true, true);
  assert.deepEqual(frames.map(f => f.final), [false, false, true]);
  assert.ok(frames[0].samples.every(x => x === 0));
  assert.ok(Math.abs(frames[1].onset - 0.016) < 1e-6);
  assert.ok(frames[2].samples.every((x, i) => x === (i < 128 ? 0.5 : 0)));
});

test('level control boosts soft onsets immediately, limits peaks and never duplicates packets', () => {
  const tone = i => Math.sin(i*Math.PI/8);
  const frames = replay([[20,0],[2,i=>tone(i)*0.0002],[2,tone]],true,true,true);
  assert.equal(frames.length,12);
  assert.ok(frames[10].level.active);
  assert.ok(Math.max(...frames[10].samples)>0.01);
  assert.ok(frames[11].samples.every(x=>Math.abs(x)<0.95));
});

test('steady fan hum is attenuated and silence stays silent', () => {
  const frames = replay([[200,i=>0.02*Math.sin(i*Math.PI/64)]],true,true,true);
  assert.ok(!frames.at(-1).level.active);
  assert.ok(Math.max(...frames.at(-1).samples)<0.01);
  assert.ok(replay([[2,0]],true,true,true)[0].samples.every(x=>x===0));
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
