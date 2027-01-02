"""Build an offline blinded listening panel from prepared case folders."""

import argparse
import json
import random
import re
import secrets
import sys
from pathlib import Path

ARMS = ("baseline", "tuned", "maya")
SLOTS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _safe_json(obj):
    text = json.dumps(obj, ensure_ascii=False)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _validate_id(raw, seen):
    if not isinstance(raw, str) or not ID_RE.fullmatch(raw):
        raise ValueError(f"Invalid case id: {raw!r}")
    if raw.upper() in WINDOWS_RESERVED:
        raise ValueError(f"Reserved case id: {raw!r}")
    folded = raw.casefold()
    if folded in seen:
        raise ValueError(f"Duplicate case id: {raw!r}")
    seen.add(folded)
    return raw


def load_cases(directory):
    cases_path = Path(directory) / "cases.json"
    try:
        raw = json.loads(cases_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {cases_path}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ValueError("cases.json must be a non-empty JSON list")
    seen = set()
    cases = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Case {index} must be a JSON object")
        cid = _validate_id(item.get("id"), seen)
        for field in ("source", "target", "translation"):
            value = item.get(field)
            if not isinstance(value, str):
                raise ValueError(f"Case {cid!r} field {field!r} must be a string")
        if not item["source"].strip() or not item["target"].strip():
            raise ValueError(f"Case {cid!r} source and target must be non-empty")
        entry = {
            "id": cid,
            "source": item["source"],
            "target": item["target"],
            "translation": item["translation"],
        }
        if "text" in item:
            if not isinstance(item["text"], str):
                raise ValueError(f"Case {cid!r} field 'text' must be a string")
            entry["text"] = item["text"]
        if "translations" in item:
            variants = item["translations"]
            if (
                not isinstance(variants, dict)
                or not variants
                or any(
                    arm not in ARMS or not isinstance(value, str) or not value.strip()
                    for arm, value in variants.items()
                )
            ):
                raise ValueError("Invalid alternative translations")
            entry["translations"] = variants
        cases.append(entry)
    return cases


def _clip_rel(root, folder, case_id):
    folder_path = (root / folder).resolve()
    clip = root / folder / f"{case_id}.wav"
    if not clip.is_file():
        return None
    if not clip.resolve().is_relative_to(folder_path):
        return None
    if clip.stat().st_size <= 0:
        return None
    return f"{folder}/{case_id}.wav"


def _load_prior_key(key_path):
    if not key_path.exists():
        return None
    try:
        prior = json.loads(key_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Invalid existing key.json; refusing to overwrite prior blind mapping"
        ) from exc
    if (
        not isinstance(prior, dict)
        or prior.get("version") != 1
        or not isinstance(prior.get("panel_id"), str)
        or not prior["panel_id"].strip()
        or not isinstance(prior.get("cases"), dict)
    ):
        raise ValueError(
            "Invalid existing key.json; refusing to overwrite prior blind mapping"
        )
    for cid, entry in prior["cases"].items():
        if not isinstance(entry, dict) or not isinstance(entry.get("slots"), dict):
            raise ValueError(
                "Invalid existing key.json; refusing to overwrite prior blind mapping"
            )
        seen_slots = set()
        seen_arms = set()
        for slot, arm in entry["slots"].items():
            if (
                not isinstance(slot, str)
                or len(slot) != 1
                or slot not in SLOTS
                or slot in seen_slots
                or not isinstance(arm, str)
                or arm not in ARMS
                or arm in seen_arms
            ):
                raise ValueError(
                    "Invalid existing key.json; refusing to overwrite prior blind mapping"
                )
            seen_slots.add(slot)
            seen_arms.add(arm)
    return prior


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swara · Blind Voice Panel</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:20px;max-width:980px;background:#f3f5f2;color:#163735;font:15px/1.45 system-ui}
header,nav,footer,.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:space-between}
header{border-bottom:1px solid #cad7d0;padding-bottom:12px}
.brand{font-size:19px;font-weight:750;letter-spacing:-.03em}
h1{font-size:clamp(22px,3.6vw,28px);letter-spacing:-.03em;margin:16px 0 6px}
p{margin:6px 0 12px}
select,button,input[type=text]{font:inherit;background:#fff;border:1px solid #c4d1ca;border-radius:8px;color:#173d39;padding:7px 11px}
button{cursor:pointer}button:hover,select:hover{border-color:#168677}
button[aria-pressed=true],#next{background:#075b51;color:#fff;border-color:#075b51}
nav{justify-content:start;margin:14px 0}nav select{flex:1;min-width:180px}
article{background:#fff;border:1px solid #dce4df;border-radius:14px;padding:14px 16px;margin-bottom:12px}
#refbox{background:#e1eeea;border-color:#c5dcd7}
.tag{color:#15645c;font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
audio{width:100%;height:38px;display:block;margin:8px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.axis{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;margin:6px 0}
.axis span{font-size:13px;font-weight:600;text-transform:capitalize}
.scale{display:flex;gap:4px}.scale button{min-width:34px;padding:4px 8px;font-size:13px}
.textbox{margin-top:10px;padding:10px 12px;background:#fff;border:1px solid #c5dcd7;border-radius:8px}
.pref{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.sub,small{font-size:13px;color:#4f6763}
.missing{color:#7a4b1f;font-size:13px;margin:8px 0}
footer{margin:16px 0 8px}
.notes{width:100%;min-width:220px}
@media(max-width:640px){body{padding:12px}.grid{grid-template-columns:1fr}}
</style>
<main>
<header>
  <span class="brand">Swara / Blind Voice Panel</span>
  <div class="row">
    <label class="sub">Listener ID <input id="rater" type="text" placeholder="optional"></label>
    <span id="count" class="sub"></span>
  </div>
</header>
<h1>Compare the voices blindly</h1>
<p class="sub">Listen to the reference clip, then rate each candidate voice from 1 (poor) to 5 (excellent). Candidate labels are shuffled per case.</p>
<nav>
  <button id="prev" type="button">← Prev</button>
  <select id="picker" aria-label="Case"></select>
  <button id="next" type="button">Next →</button>
  <button id="export" type="button">Export ratings</button>
</nav>
<article id="refbox">
  <div class="row">
    <strong class="tag" id="refTitle">Reference</strong>
    <span class="sub" id="direction"></span>
  </div>
  <div id="refAudioWrap"></div>
  <div class="row" style="margin-top:8px">
    <button id="toggleText" type="button" aria-expanded="false">Reveal text</button>
    <small class="sub">Hidden by default to reduce reading bias.</small>
  </div>
  <div id="textBox" class="textbox" hidden></div>
</article>
<section class="grid" id="arms"></section>
<article id="prefBox">
  <div class="row">
    <strong class="tag">Overall preference</strong>
    <div id="prefButtons" class="pref"></div>
  </div>
  <label class="sub" style="display:block;margin-top:10px">Notes
    <input id="notes" class="notes" type="text" placeholder="Optional observations (missing words, pacing, voice drift)">
  </label>
</article>
<footer>
  <small id="storage" class="sub"></small>
</footer>
</main>
<script>
const PANEL=/*PANEL*/{};
const AXES=["intelligibility","identity","emotion","pacing","naturalness"];
const STORAGE_KEY="swara-blind-voice-"+PANEL.panel_id;
const by=id=>document.getElementById(id);
let store={rater:"",ratings:{}};
try{
  const saved=JSON.parse(localStorage.getItem(STORAGE_KEY));
  if(saved&&typeof saved==="object"){
    store.rater=typeof saved.rater==="string"?saved.rater:"";
    store.ratings=saved.ratings&&typeof saved.ratings==="object"?saved.ratings:{};
  }
}catch{}
let index=0,textShown=false;
function save(){
  try{
    localStorage.setItem(STORAGE_KEY,JSON.stringify(store));
    by("storage").textContent="Saved in this browser. Use Export ratings to download a JSON file.";
  }catch{
    by("storage").textContent="Stored in this tab only. Use Export ratings before closing.";
  }
}
function caseState(cid){
  if(!store.ratings[cid]||typeof store.ratings[cid]!=="object"){
    store.ratings[cid]={arms:{},preference:null,notes:""};
  }
  return store.ratings[cid];
}
function pauseOthers(active){
  document.querySelectorAll("audio").forEach(a=>{if(a!==active)a.pause()});
}
function makeAudio(src,emptyText){
  if(!src){
    const p=document.createElement("p");
    p.className="missing";
    p.textContent=emptyText;
    return p;
  }
  const a=document.createElement("audio");
  a.controls=true;
  a.preload="none";
  a.setAttribute("src",src);
  a.addEventListener("play",()=>pauseOthers(a));
  return a;
}
function updateText(c){
  const box=by("textBox");
  const btn=by("toggleText");
  btn.setAttribute("aria-expanded",String(textShown));
  btn.textContent=textShown?"Hide text":"Reveal text";
  box.hidden=!textShown;
  box.replaceChildren();
  if(!textShown)return;
  if(typeof c.text==="string"&&c.text){
    const srcLabel=document.createElement("div");
    srcLabel.className="sub";
    srcLabel.textContent="Source text ("+c.source+")";
    const srcVal=document.createElement("p");
    srcVal.setAttribute("lang",c.source);
    srcVal.textContent=c.text;
    box.append(srcLabel,srcVal);
  }
  if(c.arms.some(arm=>arm.translation)){
    for(const arm of c.arms){
      const label=document.createElement("div");
      label.className="sub";
      label.textContent="Voice "+arm.slot+" ("+c.target+")";
      const value=document.createElement("p");
      value.setAttribute("lang",c.target);
      value.textContent=arm.translation;
      box.append(label,value);
    }
    return;
  }
  const tgtLabel=document.createElement("div");
  tgtLabel.className="sub";
  tgtLabel.textContent="Target text ("+c.target+")";
  const tgtVal=document.createElement("p");
  tgtVal.setAttribute("lang",c.target);
  tgtVal.textContent=c.translation;
  box.append(tgtLabel,tgtVal);
}
function render(){
  const c=PANEL.cases[index];
  const state=caseState(c.id);
  by("picker").selectedIndex=index;
  by("count").textContent="Case "+(index+1)+" of "+PANEL.cases.length;
  by("prev").disabled=index===0;
  by("next").disabled=index===PANEL.cases.length-1;
  by("refTitle").textContent="Reference · "+c.id;
  by("direction").textContent=c.source+" → "+c.target;
  by("refAudioWrap").replaceChildren(makeAudio(c.ref,"Reference clip missing"));
  updateText(c);
  const armsWrap=by("arms");
  armsWrap.replaceChildren();
  if(!c.arms.length){
    const card=document.createElement("article");
    const msg=document.createElement("p");
    msg.className="missing";
    msg.textContent="No candidate clips available for this case.";
    card.append(msg);
    armsWrap.append(card);
  }else{
    c.arms.forEach(arm=>{
      const card=document.createElement("article");
      const head=document.createElement("div");
      head.className="row";
      const title=document.createElement("strong");
      title.className="tag";
      title.textContent="Voice "+arm.slot;
      head.append(title);
      card.append(head,makeAudio(arm.src,"Clip unavailable"));
      if(!state.arms[arm.slot]||typeof state.arms[arm.slot]!=="object"){
        state.arms[arm.slot]={};
      }
      const scores=state.arms[arm.slot];
      const axes=arm.translation?[...AXES,"meaning"]:AXES;
      axes.forEach(axis=>{
        const row=document.createElement("div");
        row.className="axis";
        const label=document.createElement("span");
        label.textContent=axis;
        const scale=document.createElement("div");
        scale.className="scale";
        for(let n=1;n<=5;n++){
          const btn=document.createElement("button");
          btn.type="button";
          btn.textContent=String(n);
          btn.setAttribute("aria-label","Voice "+arm.slot+" "+axis+" "+n);
          btn.setAttribute("aria-pressed",String(scores[axis]===n));
          btn.addEventListener("click",()=>{
            if(scores[axis]===n)delete scores[axis];
            else scores[axis]=n;
            save();
            for(const item of scale.children){
              item.setAttribute("aria-pressed",String(Number(item.textContent)===scores[axis]));
            }
          });
          scale.append(btn);
        }
        row.append(label,scale);
        card.append(row);
      });
      armsWrap.append(card);
    });
  }
  const prefWrap=by("prefButtons");
  prefWrap.replaceChildren();
  const options=c.arms.map(a=>a.slot).concat(["Tie","None"]);
  options.forEach(opt=>{
    const btn=document.createElement("button");
    btn.type="button";
    btn.textContent=opt.length===1?"Voice "+opt:opt;
    btn.setAttribute("aria-pressed",String(state.preference===opt));
    btn.addEventListener("click",()=>{
      state.preference=state.preference===opt?null:opt;
      save();
      for(const [i,item] of Array.from(prefWrap.children).entries()){
        item.setAttribute("aria-pressed",String(state.preference===options[i]));
      }
    });
    prefWrap.append(btn);
  });
  by("notes").value=typeof state.notes==="string"?state.notes:"";
}
const picker=by("picker");
PANEL.cases.forEach((c,i)=>{
  picker.add(new Option(c.id+" ("+c.source+" → "+c.target+")",String(i)));
});
by("rater").value=store.rater;
by("rater").addEventListener("input",e=>{store.rater=e.target.value;save()});
by("notes").addEventListener("input",e=>{caseState(PANEL.cases[index].id).notes=e.target.value;save()});
picker.addEventListener("change",e=>{index=Number(e.target.value);textShown=false;render()});
by("prev").addEventListener("click",()=>{if(index>0){index--;textShown=false;render()}});
by("next").addEventListener("click",()=>{if(index<PANEL.cases.length-1){index++;textShown=false;render()}});
by("toggleText").addEventListener("click",()=>{textShown=!textShown;updateText(PANEL.cases[index])});
by("export").addEventListener("click",()=>{
  const payload={
    version:1,
    panel_id:PANEL.panel_id,
    exported_at:new Date().toISOString(),
    rater:store.rater,
    axes:PANEL.cases.some(c=>c.arms.some(a=>a.translation))?[...AXES,"meaning"]:AXES,
    scale:"1-5",
    ratings:store.ratings
  };
  const blob=new Blob([JSON.stringify(payload,null,2)+"\\n"],{type:"application/json"});
  const url=URL.createObjectURL(blob);
  const link=document.createElement("a");
  link.href=url;
  link.download="blind-ratings-"+PANEL.panel_id+".json";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
});
render();
save();
</script>
</html>
"""


def build(directory, *, seed=None):
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")
    cases = load_cases(root)
    # In wording experiments identical scripts produce an uninformative A/B.
    # Preserve the records in cases.json for the full-call timing denominator.
    cases = [
        case
        for case in cases
        if "translations" not in case
        or any(text != case["translation"] for text in case["translations"].values())
    ]
    if not cases:
        raise ValueError("No wording differences to compare")
    key_path = root / "key.json"
    prior = _load_prior_key(key_path)
    rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
    if prior is not None:
        panel_id = prior["panel_id"]
        key_cases = {
            cid: {
                **entry,
                "slots": dict(entry["slots"]),
                "missing": list(entry.get("missing", [])),
            }
            for cid, entry in prior["cases"].items()
        }
    else:
        panel_id = (
            f"{rng.getrandbits(64):016x}" if seed is not None else secrets.token_hex(8)
        )
        key_cases = {}

    panel_cases = []
    for case in cases:
        cid = case["id"]
        ref_rel = _clip_rel(root, "ref", cid)
        present = [arm for arm in ARMS if _clip_rel(root, arm, cid) is not None]
        missing = (["ref"] if ref_rel is None else []) + [
            arm for arm in ARMS if arm not in present
        ]
        if prior is not None and cid in prior["cases"]:
            slots = dict(prior["cases"][cid]["slots"])
            existing_arms = set(slots.values())
            new_arms = [arm for arm in present if arm not in existing_arms]
            if new_arms:
                rng.shuffle(new_arms)
                unused = [s for s in SLOTS if s not in slots]
                for slot, arm in zip(unused, new_arms):
                    slots[slot] = arm
            html_arms = [
                {
                    "slot": slot,
                    "src": f"{arm}/{cid}.wav" if arm in present else None,
                }
                for slot, arm in sorted(slots.items())
            ]
        else:
            shuffled = list(present)
            rng.shuffle(shuffled)
            slots = {SLOTS[i]: arm for i, arm in enumerate(shuffled)}
            html_arms = [
                {"slot": slot, "src": f"{arm}/{cid}.wav"} for slot, arm in slots.items()
            ]
        if "translations" in case:
            for choice in html_arms:
                arm = slots[choice["slot"]]
                choice["translation"] = case["translations"].get(
                    arm, case["translation"]
                )
        key_cases[cid] = {
            "source": case["source"],
            "target": case["target"],
            "ref": ref_rel,
            "slots": slots,
            "missing": missing,
        }
        panel_entry = {
            "id": cid,
            "source": case["source"],
            "target": case["target"],
            "translation": case["translation"],
            "ref": ref_rel,
            "arms": html_arms,
        }
        if "text" in case:
            panel_entry["text"] = case["text"]
        panel_cases.append(panel_entry)

    key_data = {
        "version": 1,
        "panel_id": panel_id,
        "arms": list(ARMS),
        "cases": key_cases,
    }
    if prior is None or key_data != prior:
        key_path.write_text(
            json.dumps(key_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    panel_data = {
        "version": 1,
        "panel_id": panel_id,
        "cases": panel_cases,
    }
    html_path = root / "blind.html"
    html_path.write_text(
        HTML_TEMPLATE.replace("/*PANEL*/{}", _safe_json(panel_data)),
        encoding="utf-8",
    )
    return html_path, key_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="Folder with cases.json and audio subfolders")
    args = parser.parse_args(argv)
    try:
        html_path, key_path = build(args.directory)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {html_path} and {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
