const {readFileSync}=require("node:fs");
const assert=require("node:assert/strict");
const {runInNewContext,Script}=require("node:vm");
const html=readFileSync(__dirname+"/join.html","utf8");
const code=html.split("<script>")[1].split("</script>")[0];
new Script(code);
const play=code.slice(code.indexOf("function play("),code.indexOf("function replayButton("));
function schedule(kind,previousEnd,pauseMs){
  let when;
  const active={ctx:{currentTime:2,createBufferSource(){return {connect(){},start(t){when=t;}}}},[kind]:previousEnd};
  runInNewContext(play+"; play(active, {duration: 1}, kind, pauseMs);",{active,kind,pauseMs});
  return when;
}
assert.equal(schedule("voice",undefined,320),2.015);
assert.equal(schedule("voice",1,320),2.015);
assert.equal(schedule("voice",1.9,200),2.1);
assert.equal(schedule("voice",2.8,320),2.8);
assert.equal(schedule("voice",2.1,1000),2.1+0.32);
assert.equal(schedule("original",2.1,320),2.1);
// A long translation must not drop the next utterance at the old 12 s cap.
assert.equal(schedule("voice",19.5,0),19.5);

// Once the listener interrupts, previously received decodes cannot autoplay.
{
  const handlers = {};
  const sent=[];
  const active = {ws:{readyState:1,send:code=>sent.push(code)},interpret:true, playing:new Set(), playbackVersion:0,
    ctx:{currentTime:1,createBufferSource(){return {
      connect(){}, start(){}, stop(){this.stopped=true;},
    }}}};
  const el = id => handlers[id] ??= {};
  let tick;
  const timers = {
    setInterval(fn) { assert.equal(tick, undefined); tick = fn; return 1; },
    clearInterval() { tick = undefined; },
  };
  const controls = code.slice(code.indexOf("function updateVoiceQueue("), code.indexOf("function replayButton("));
  runInNewContext(controls+'; play(active,{duration:2},"voice"); play(active,{duration:3},"voice");',{active,el,...timers});
  const nodes=[...active.playing];
  assert.equal(nodes.length,2);
  assert.equal(el("skipVoice").hidden,false);
  active.ctx.currentTime = 2.2;
  tick();
  assert.match(el("skipVoice").textContent, /4 s left/);
  el("skipVoice").onclick();
  assert.equal(tick, undefined);
  assert.ok(nodes.every(node=>node.stopped));
  assert.equal(active.playbackVersion,1);
  assert.deepEqual(sent,["skipVoice"]);
  assert.equal(active.voice,0);
  assert.equal(el("skipVoice").hidden,true);
  runInNewContext(controls+'; play(active,{duration:1},"voice");',{active,el,...timers});
  nodes[0].onended(); // A delayed callback from a skipped section.
  assert.equal(el("skipVoice").hidden,false);
  [...active.playing][0].onended();
  assert.equal(tick, undefined);
  assert.equal(el("skipVoice").hidden,true);
}
