const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const {runInNewContext} = require('node:vm');
const page = readFileSync(join(__dirname, 'index.html'), 'utf8');
const pair = runInNewContext('(' + page.slice(page.indexOf('function fullPair('),
  page.indexOf('async function localText(')) + ')');
const installed = ['ta','hi','ml'];
const result = {text:'meeting', languages:['en']};
test('Auto uses one native script or a matching audio hint', () => {
  for (const code of installed) {
    assert.equal(pair('auto',{...result,languages:['en',code]},installed),code);
    assert.equal(pair(code,result,installed),code);
  }
  const conflict = {...result,languages:['ta','en','hi']};
  assert.equal(pair('auto',conflict,installed),null);
  assert.equal(pair('auto',{...conflict,acoustic:'ta'},installed),'ta');
  assert.equal(pair('auto',{...conflict,acoustic:'ml'},installed),null);
});
test('Skip empty segments, learned corrections and unsupported pairs', () => {
  assert.equal(pair('auto',result,installed),null);
  assert.equal(pair('en',result,installed),null);
  assert.equal(pair('ml',result,['ta']),null);
  assert.equal(pair('ta',{...result,text:' '},installed),null);
  assert.equal(pair('ta',{...result,adapted:[0]},installed),null);
});
const matches = runInNewContext('(' + page.slice(page.indexOf('function matchesReview('),
  page.indexOf('function fullPair(')) + ')');
test('Reuse only the same acoustic span and pair', () => {
  const job = {pair:'ta',onset:4,last:31};
  assert.ok(matches(job,{onset:4,last:31},'ta'));
  assert.ok(!matches(job,{onset:4,last:32},'ta'));
  assert.ok(!matches(job,{onset:5,last:31},'ta'));
  assert.ok(!matches(job,{onset:4,last:31},'ml'));
});
test('Starting Gama keeps a chosen pair without overriding a manual engine or active session', () => {
  const fields = {engine:{value:'baseline', onchange(){}}, language:{value:'ml'}};
  const state = {gamaAvailable:false,engineChosen:false,context:null,el:id=>fields[id]};
  const apply = runInNewContext('(' + page.slice(page.indexOf('function applyDefaultEngine('),
    page.indexOf('async function checkEngine(')) + ')',state);
  apply();
  assert.equal(fields.engine.value,'baseline');
  state.gamaAvailable=true;
  state.context={};
  apply();
  assert.equal(fields.engine.value,'baseline');
  state.context=null;
  state.engineChosen=true;
  apply();
  assert.equal(fields.engine.value,'baseline');
  state.engineChosen=false;
  fields.language.value='ml-native';
  apply();
  assert.equal(fields.engine.value,'baseline');
  fields.language.value='ml';
  apply();
  assert.equal(fields.engine.value,'gama');
  assert.equal(fields.language.value,'ml');
});
