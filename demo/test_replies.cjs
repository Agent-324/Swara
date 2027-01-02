// Check the actual phone handler with a small in-memory DOM.
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");
const assert = require("node:assert/strict");
const html = readFileSync(__dirname + "/join.html", "utf8");
const receive = html.slice(html.indexOf("function receive("), html.indexOf('el("join").onclick'));
function element(tag) {
  return {
    tag, dataset: {}, children: [],
    get childElementCount() { return this.children.length; },
    append(...nodes) { this.children.push(...nodes); },
    prepend(node) { this.children.unshift(node); },
    remove() { this.removed = true; },
  };
}
const history = element("section"), sent = [];
const active = {lang:"ml", ws:{readyState:1, send:code => sent.push(code)}};
const context = {
  active, classroom:false, WebSocket:{OPEN:1},
  document:{createElement:element}, el:id => id === "history" ? history : element(id),
  rememberOriginal() {},
};
runInNewContext(receive, context);
function render(last, replies) {
  context.receive(active, JSON.stringify({type:"line", text:"hi", translation:"ഹലോ", last, replies}));
}
render(1, {"reply:1:hello":"ഹലോ!"});
const old = active.options.children[1];
assert.deepEqual(sent, []);
render(2, {"reply:2:hello":"ഹലോ!"});
old.onclick();
assert.deepEqual(sent, []);
const button = active.options.children[1];
assert.equal(button.textContent, "ഹലോ!");
button.onclick();
button.onclick();
assert.deepEqual(sent, ["reply:2:hello"]);
context.receive(active, JSON.stringify({type:"quick", text:"Hello", translation:"ഹലോ!"}));
assert.equal(history.children[0].dataset.turn, undefined);
render(3, {});
assert.equal(history.children[0].childElementCount, 3);

history.querySelector = () => history.children.find(child => child.dataset.groupId === "peer-9");
for (const section of [1,2]) {
  context.receive(active, JSON.stringify({type:"line", text:"hi", translation:"ഹലോ", turn:9, section, last:9+section}));
}
assert.equal(history.children[0].dataset.groupId,"peer-9");
assert.deepEqual(history.children[0].children.map(box=>box.dataset.turn),[10,11]);
