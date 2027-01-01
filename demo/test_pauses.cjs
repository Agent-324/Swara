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
