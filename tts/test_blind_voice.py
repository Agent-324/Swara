"""Offline unit tests for tts/blind_voice.py using temporary dummy files."""

import json
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tts import blind_voice

DUMMY_WAV = b"RIFF" + b"\x00" * 40


def _write_case_dir(root, cases, clips=None):
    """Populate a temp directory with cases.json and dummy non-empty WAV files."""
    (root / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False), encoding="utf-8"
    )
    if clips is None:
        return
    for folder, ids in clips.items():
        target = root / folder
        target.mkdir(parents=True, exist_ok=True)
        for cid in ids:
            (target / f"{cid}.wav").write_bytes(DUMMY_WAV)


def _extract_panel_json(html):
    match = re.search(r"const PANEL=(\{.*\});\r?\nconst AXES=", html, re.DOTALL)
    if not match:
        raise AssertionError("Embedded PANEL JSON not found in blind.html")
    return json.loads(match.group(1))


class BlindVoiceTests(unittest.TestCase):
    def test_alternative_text_follows_shuffled_slots(self):
        variants = {"baseline": "സമയം എത്രയായി?", "tuned": "സമയമെത്ര?"}
        case = {
            "id": "en01",
            "source": "en",
            "target": "ml",
            "translation": variants["baseline"],
            "translations": variants,
        }
        identical = dict(
            case,
            id="en02",
            translations={
                "baseline": case["translation"],
                "tuned": case["translation"],
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(
                root, [case, identical], {"baseline": ["en01"], "tuned": ["en01"]}
            )
            html, key = blind_voice.build(root, seed=42)
            data = _extract_panel_json(html.read_text(encoding="utf8"))
            slots = json.loads(key.read_text(encoding="utf8"))["cases"]["en01"]["slots"]
            self.assertEqual(len(data["cases"]), 1)
            for arm in data["cases"][0]["arms"]:
                self.assertEqual(arm["translation"], variants[slots[arm["slot"]]])
            _write_case_dir(root, [dict(case, translations={"tuned": []})])
            with self.assertRaises(ValueError):
                blind_voice.build(root)

    def test_builds_blind_html_and_key_with_relative_paths(self):
        cases = [
            {
                "id": "en01",
                "source": "en",
                "target": "ml",
                "translation": "നമസ്കാരം",
            },
            {
                "id": "ml01",
                "source": "ml",
                "target": "en",
                "translation": "Hello there",
                "text": "ഹലോ",
            },
        ]
        clips = {
            "ref": ["en01", "ml01"],
            "baseline": ["en01", "ml01"],
            "tuned": ["en01", "ml01"],
            "maya": ["en01"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(root, cases, clips)
            html_path, key_path = blind_voice.build(root, seed=42)
            self.assertEqual(html_path, root / "blind.html")
            self.assertEqual(key_path, root / "key.json")
            html = html_path.read_text(encoding="utf-8")
            key = json.loads(key_path.read_text(encoding="utf-8"))

            self.assertNotIn("http://", html)
            self.assertNotIn("https://", html)
            self.assertNotIn("innerHTML", html)
            for axis in (
                "intelligibility",
                "identity",
                "emotion",
                "pacing",
                "naturalness",
            ):
                self.assertIn(axis, html)
            self.assertIn("Reveal text", html)
            self.assertIn("Export ratings", html)

            # No model names anywhere outside the embedded PANEL JSON.
            outside_panel = re.sub(
                r"const PANEL=\{.*\};\r?\nconst AXES=",
                "const PANEL={};\nconst AXES=",
                html,
                flags=re.DOTALL,
            ).casefold()
            for arm in blind_voice.ARMS:
                self.assertNotIn(arm, outside_panel)

            panel = _extract_panel_json(html)
            self.assertEqual(panel["panel_id"], key["panel_id"])
            self.assertEqual(len(panel["cases"]), 2)

            for pcase in panel["cases"]:
                cid = pcase["id"]
                kcase = key["cases"][cid]
                self.assertEqual(pcase["ref"], f"ref/{cid}.wav")
                self.assertEqual(kcase["ref"], f"ref/{cid}.wav")
                self.assertEqual(
                    [a["slot"] for a in pcase["arms"]],
                    sorted(kcase["slots"].keys()),
                )
                for arm_entry in pcase["arms"]:
                    self.assertEqual(set(arm_entry.keys()), {"slot", "src"})
                    arm_name = kcase["slots"][arm_entry["slot"]]
                    self.assertEqual(arm_entry["src"], f"{arm_name}/{cid}.wav")
            self.assertEqual(len(key["cases"]["en01"]["slots"]), 3)
            self.assertEqual(key["cases"]["en01"]["missing"], [])
            self.assertEqual(len(key["cases"]["ml01"]["slots"]), 2)
            self.assertEqual(key["cases"]["ml01"]["missing"], ["maya"])

    def test_shuffles_arms_per_case(self):
        cases = [
            {"id": f"c{i:02d}", "source": "en", "target": "ml", "translation": "x"}
            for i in range(12)
        ]
        ids = [c["id"] for c in cases]
        clips = {folder: ids for folder in ("ref", *blind_voice.ARMS)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(root, cases, clips)
            _, key_path = blind_voice.build(root, seed=7)
            key = json.loads(key_path.read_text(encoding="utf-8"))
            orders = set()
            for cid in ids:
                slots = key["cases"][cid]["slots"]
                self.assertEqual(set(slots.keys()), {"A", "B", "C"})
                self.assertEqual(set(slots.values()), set(blind_voice.ARMS))
                orders.add(tuple(slots[s] for s in ("A", "B", "C")))
            self.assertGreater(len(orders), 1)

    def test_missing_clips_handled_gracefully(self):
        cases = [
            {"id": "no_maya", "source": "en", "target": "ml", "translation": "a"},
            {"id": "no_base", "source": "en", "target": "ml", "translation": "b"},
            {"id": "no_ref", "source": "en", "target": "ml", "translation": "c"},
            {"id": "empty_all", "source": "en", "target": "ml", "translation": "d"},
            {"id": "zero_byte", "source": "en", "target": "ml", "translation": "e"},
        ]
        clips = {
            "ref": ["no_maya", "no_base", "empty_all"],
            "baseline": ["no_maya", "no_ref"],
            "tuned": ["no_maya", "no_base", "no_ref"],
            "maya": ["no_base", "no_ref"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(root, cases, clips)
            (root / "baseline" / "zero_byte.wav").write_bytes(b"")
            html_path, key_path = blind_voice.build(root, seed=11)
            key = json.loads(key_path.read_text(encoding="utf-8"))
            panel = _extract_panel_json(html_path.read_text(encoding="utf-8"))
            by_id = {c["id"]: c for c in panel["cases"]}

            self.assertEqual(key["cases"]["no_maya"]["missing"], ["maya"])
            self.assertEqual(key["cases"]["no_base"]["missing"], ["baseline"])
            self.assertEqual(key["cases"]["no_ref"]["missing"], ["ref"])
            self.assertIsNone(by_id["no_ref"]["ref"])
            self.assertEqual(key["cases"]["empty_all"]["slots"], {})
            self.assertEqual(by_id["empty_all"]["arms"], [])
            self.assertEqual(
                key["cases"]["empty_all"]["missing"], ["baseline", "tuned", "maya"]
            )
            self.assertEqual(key["cases"]["zero_byte"]["slots"], {})
            self.assertIn("ref", key["cases"]["zero_byte"]["missing"])
            self.assertIn("baseline", key["cases"]["zero_byte"]["missing"])

    def test_validates_ids_and_cases_schema(self):
        bad_ids = [
            "../x",
            "a/b",
            "a\\b",
            "<script>",
            "en 01",
            "en01.wav",
            "",
            "CON",
            "nul",
        ]
        for bad in bad_ids:
            with self.subTest(bad_id=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_case_dir(
                    root,
                    [{"id": bad, "source": "en", "target": "ml", "translation": "hi"}],
                )
                with self.assertRaises(ValueError):
                    blind_voice.build(root)

        bad_payloads = [
            "{not json",
            "[]",
            "{}",
            '["not-an-object"]',
            json.dumps(
                [
                    {"id": "en01", "source": "en", "target": "ml", "translation": "a"},
                    {"id": "EN01", "source": "en", "target": "ml", "translation": "b"},
                ]
            ),
            json.dumps([{"id": "en01", "source": "en", "target": "ml"}]),
            json.dumps(
                [{"id": "en01", "source": 123, "target": "ml", "translation": "a"}]
            ),
            json.dumps(
                [{"id": "en01", "source": " ", "target": "ml", "translation": "a"}]
            ),
            json.dumps(
                [
                    {
                        "id": "en01",
                        "source": "en",
                        "target": "ml",
                        "translation": "a",
                        "text": 42,
                    }
                ]
            ),
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "cases.json").write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    blind_voice.build(root)

    def test_escapes_script_and_html_payloads(self):
        payload = (
            "</script><script>alert(1)</script> <!-- & < > \" ' "
            "നമസ്കാരം नमस्ते வணக்கம் \u2028\u2029"
        )
        cases = [
            {
                "id": "esc01",
                "source": "en",
                "target": "ml",
                "translation": payload,
                "text": payload,
            }
        ]
        clips = {folder: ["esc01"] for folder in ("ref", "baseline", "tuned")}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(root, cases, clips)
            html_path, _ = blind_voice.build(root, seed=3)
            html = html_path.read_text(encoding="utf-8")
            self.assertEqual(html.count("</script>"), 1)
            self.assertNotIn("<!--", html)
            panel = _extract_panel_json(html)
            self.assertEqual(panel["cases"][0]["translation"], payload)
            self.assertEqual(panel["cases"][0]["text"], payload)

    def test_rerun_preserves_prior_blind_mapping(self):
        cases = [
            {"id": "en01", "source": "en", "target": "ml", "translation": "one"},
            {"id": "en02", "source": "en", "target": "ml", "translation": "two"},
        ]
        clips = {
            "ref": ["en01", "en02"],
            "baseline": ["en01", "en02"],
            "tuned": ["en01", "en02"],
            "maya": ["en01"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(root, cases, clips)
            html_path, key_path = blind_voice.build(root, seed=1)
            original_key_bytes = key_path.read_bytes()
            original_mtime = key_path.stat().st_mtime_ns
            original_key = json.loads(original_key_bytes.decode("utf-8"))

            time.sleep(0.02)
            blind_voice.build(root, seed=2)
            self.assertEqual(key_path.read_bytes(), original_key_bytes)
            self.assertEqual(key_path.stat().st_mtime_ns, original_mtime)

            # Deleting blind.html and regenerating restores the same mapping.
            html_path.unlink()
            blind_voice.build(root)
            self.assertEqual(key_path.read_bytes(), original_key_bytes)
            panel = _extract_panel_json(html_path.read_text(encoding="utf-8"))
            for pcase in panel["cases"]:
                cid = pcase["id"]
                self.assertEqual(
                    [a["slot"] for a in pcase["arms"]],
                    sorted(original_key["cases"][cid]["slots"].keys()),
                )

            # Adding a new case and a previously missing Maya clip keeps prior slots.
            en02_prev = dict(original_key["cases"]["en02"]["slots"])
            (root / "maya" / "en02.wav").write_bytes(DUMMY_WAV)
            cases.append(
                {"id": "en03", "source": "en", "target": "ml", "translation": "three"}
            )
            for folder in ("ref", "baseline", "tuned"):
                (root / folder / "en03.wav").write_bytes(DUMMY_WAV)
            (root / "cases.json").write_text(
                json.dumps(cases, ensure_ascii=False), encoding="utf-8"
            )
            blind_voice.build(root, seed=99)
            updated_key = json.loads(key_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_key["panel_id"], original_key["panel_id"])
            self.assertEqual(
                updated_key["cases"]["en01"]["slots"],
                original_key["cases"]["en01"]["slots"],
            )
            for slot, arm in en02_prev.items():
                self.assertEqual(updated_key["cases"]["en02"]["slots"][slot], arm)
            self.assertEqual(updated_key["cases"]["en02"]["slots"]["C"], "maya")
            self.assertIn("en03", updated_key["cases"])

            # Corrupt key.json must not be overwritten.
            corrupt = b"{corrupt"
            key_path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                blind_voice.build(root)
            self.assertEqual(key_path.read_bytes(), corrupt)

    def test_cli_entrypoint(self):
        script = Path(__file__).with_name("blind_voice.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_case_dir(
                root,
                [{"id": "en01", "source": "en", "target": "ml", "translation": "hi"}],
                {"ref": ["en01"], "baseline": ["en01"], "tuned": ["en01"]},
            )
            ok = subprocess.run(
                [sys.executable, str(script), str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue((root / "blind.html").is_file())
            self.assertTrue((root / "key.json").is_file())

            missing = subprocess.run(
                [sys.executable, str(script), str(root / "does-not-exist")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(missing.returncode, 0)


if __name__ == "__main__":
    unittest.main()
