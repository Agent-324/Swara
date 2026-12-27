const test = require('node:test');
const assert = require('node:assert/strict');
const LiveTranslation = require('./live-translation.js');

function line() {
  const output = {
    remove() {
      this.removed = true;
    },
  };
  return { output, querySelector: () => output, isConnected: true };
}
function setup() {
  const calls = [],
    events = [];
  const client = new LiveTranslation(
    (body) => new Promise((resolve, reject) => calls.push({ body, resolve, reject })),
    (e) => events.push(e),
  );
  client.reset('en');
  return { client, calls, events };
}

test('a pause can translate early but cannot publish early', async () => {
  const { client, calls, events } = setup();
  const early = client.prepare('hello');
  calls[0].resolve({ translation: 'ready' });
  assert.equal(events.length, 0);
  await client.finish(line(), 'hello', performance.now(), early);
  assert.equal(calls.length, 1);
  assert.equal(events[0].early, true);
  assert.equal(events[0].translation, 'ready');
});
test('resumed speech discards speculative text', async () => {
  const { client, calls, events } = setup();
  const early = client.prepare('send');
  const result = client.finish(line(), 'send later', null, early);
  calls[0].resolve({ translation: 'send' });
  calls[1].resolve({ translation: 'later' });
  await result;
  assert.deepEqual(
    events.map((e) => e.translation),
    ['later'],
  );
});
test('only the latest completed turn supplies context, even if requests finish out of order', async () => {
  const { client, calls } = setup();
  const older = client.finish(line(), 'one', null);
  const later = client.finish(line(), 'two', null);
  calls[1].resolve({ translation: 'second' });
  await later;
  calls[0].resolve({ translation: 'first' });
  await older;
  const next = client.finish(line(), 'three', null);
  assert.equal(calls[2].body.previous.translation, 'second');
  calls[2].resolve({ translation: 'third' });
  await next;
  client.updated -= 31000;
  assert.equal(client.history(), null);
});
test('reset suppresses stale translations and clears call history', async () => {
  const { client, calls, events } = setup();
  const row = line();
  const result = client.finish(row, 'hi', null);
  client.reset('ta');
  calls[0].resolve({ translation: 'old' });
  await result;
  assert.equal(events.length, 0);
  assert.equal(row.output.removed, true);
  assert.equal(client.history(), null);
  client.reset('');
  await client.finish(line(), 'disabled', null);
  assert.equal(calls.length, 1);
});
test('correction replaces the pending turn and errors stay out of context', async () => {
  const { client, calls, events } = setup();
  const row = line();
  const first = client.finish(row, 'wrong', null);
  const fixed = client.finish(row, 'correct', null, null, true);
  calls[1].resolve({ translation: 'corrected' });
  calls[0].resolve({ translation: 'stale' });
  await Promise.all([first, fixed]);
  assert.deepEqual(
    events.map((e) => e.translation),
    ['corrected'],
  );
  assert.equal(client.history().text, 'correct');
  const failed = client.finish(line(), 'timeout', null);
  calls[2].reject(new Error('timeout'));
  await failed;
  assert.equal(client.history(), null);
  assert.equal(events.length, 1);
});
test('a repeated pause reuses only successful text from the same context', async () => {
  const { client, calls } = setup();
  const initial = client.preparePause('hello');
  assert.equal(client.preparePause('hello', initial), initial);
  calls[0].resolve({ translation: 'hello' });
  await initial.result;
  assert.equal(client.preparePause('hello', initial), initial);
  await client.finish(line(), 'hello', null, initial);
  const retry = client.preparePause('hello', initial);
  assert.notEqual(retry, initial);
  calls[1].reject(new Error('busy'));
  await retry.result;
  const next = client.preparePause('hello', retry);
  assert.notEqual(next, retry);
  client.reset('ta');
  assert.notEqual(client.preparePause('hello', next), next);
  assert.equal(calls.length, 4);
});
