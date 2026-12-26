const test = require('node:test');
const assert = require('node:assert/strict');
const LiveVoice = require('./live-voice.js');
const chunks = [new Float32Array([0.1, 0.2])];
const detail = { text: 'hello', translation: 'வணக்கம்', target: 'ta' };
function setup() {
  const starts = [],
    events = [],
    status = [],
    packets = [];
  const v = new LiveVoice(
    (msg) => status.push(msg),
    (e) => events.push(e),
  );
  v.enabled = true;
  v.output = {
    state: 'running',
    currentTime: 1,
    destination: {},
    close() {},
    createBufferSource() {
      return {
        connect() {},
        start(t) {
          starts.push(t);
        },
        stop() {
          this.stopped = true;
        },
      };
    },
    decodeAudioData() {
      return { duration: 1.5, sampleRate: 24000, getChannelData: () => chunks[0] };
    },
  };
  v.request = async (path, body, signal) => {
    packets.push({ path, body, signal });
    return { ok: true, arrayBuffer() {} };
  };
  return { v, starts, events, status, packets };
}
test('only confirmed translations carry a matched reference, in speech order', async () => {
  const { v, starts, events, packets } = setup();
  const first = Promise.withResolvers();
  v.enqueue(first.promise, chunks, performance.now());
  const second = v.enqueue(Promise.resolve({ ...detail, text: 'next' }), chunks, null);
  await Promise.resolve();
  assert.equal(packets.length, 0);
  first.resolve(detail);
  await second;
  assert.deepEqual(starts, [1, 2.5]);
  assert.equal(events[1].tail, null);
  const packet = Buffer.from(await packets[0].body.arrayBuffer());
  const newline = packet.indexOf(10);
  assert.deepEqual(JSON.parse(packet.subarray(0, newline)), detail);
  assert.deepEqual(packet.subarray(newline + 1), Buffer.from(chunks[0].buffer));
});
test('hangup or target change stops active output and cancels in-flight audio', async () => {
  const { v, starts } = setup();
  await v.enqueue(detail, chunks, null);
  const [source] = v.sources;
  const delayed = Promise.withResolvers();
  v.request = () => delayed.promise;
  const next = v.enqueue(detail, chunks, null);
  await Promise.resolve();
  v.reset();
  delayed.resolve({ ok: true, arrayBuffer() {} });
  await next;
  assert.ok(source.stopped);
  assert.deepEqual(starts, [1]);
  assert.equal(v.pending, 0);
});
test('no playback for revisions, missing translations, disabled voice or a full queue', async () => {
  const { v, packets } = setup();
  await v.enqueue({ ...detail, correction: true }, chunks, null);
  await v.enqueue(undefined, chunks, null);
  await v.enqueue(detail, null, null);
  v.pending = 2;
  await v.enqueue(detail, chunks, null);
  v.disable();
  await v.enqueue(detail, chunks, null);
  assert.equal(packets.length, 0);
});
test('a failed synthesis does not break the next turn', async () => {
  const { v, status, starts } = setup();
  const request = v.request;
  v.request = async () => ({ ok: false });
  await v.enqueue(detail, chunks, null);
  assert.match(status.at(-1), /skipped/);
  v.request = request;
  await v.enqueue(detail, chunks, null);
  assert.deepEqual(starts, [1]);
});
