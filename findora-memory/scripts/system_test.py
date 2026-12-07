"""FindoraAI — complete system test (Megha: "Test the complete system").

Start both services first:
    findora-memory>  python -m findora_memory serve
    findora-vision>  python -m findora_vision serve
Then:
    python scripts/system_test.py [--memory http://localhost:8001] [--vision http://localhost:8002] [--image photo.jpg]

It sends a real photo through the vision AI, checks that the memory database
stored it with a photo, asks questions in plain English, checks idempotency,
search and speed, cleans up after itself, and writes SYSTEM_TEST_REPORT.md.
Uses its own user id ("system-test"), so real data is never touched.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "findora_memory" / "demo" / "hand_with_wallet.jpg"
USER = "system-test"
H = {"X-User-Id": USER}


class Runner:
    def __init__(self):
        self.rows: list[tuple[str, str, str, float]] = []

    def check(self, name: str, fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            status = "PASS"
        except SkipTest as exc:
            status, detail = "SKIP", str(exc)
        except Exception as exc:  # noqa: BLE001 - report every failure
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - t0) * 1000
        self.rows.append((name, status, str(detail), ms))
        icon = {"PASS": "\033[92mPASS\033[0m", "FAIL": "\033[91mFAIL\033[0m", "SKIP": "\033[93mSKIP\033[0m"}[status]
        print(f"  [{icon}] {name:<55} {detail}")
        return status == "PASS"


class SkipTest(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default="http://localhost:8001")
    ap.add_argument("--vision", default="http://localhost:8002")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE), help="a photo of a wallet/keys/phone in a hand")
    ap.add_argument("--expect", default="wallet", help="item label expected in the photo")
    args = ap.parse_args()
    mem = httpx.Client(base_url=args.memory, timeout=30)
    vis = httpx.Client(base_url=args.vision, timeout=120)
    r = Runner()
    state: dict = {}
    room = f"System Test Room {uuid.uuid4().hex[:4]}"
    print(f"\nFindoraAI system test — memory {args.memory} · vision {args.vision}\n")

    def mem_health():
        d = mem.get("/memory/health").json()
        assert d["status"] == "ok", d
        return f"v{d['version']}"

    def vis_health():
        try:
            d = vis.get("/vision/health").json()
        except httpx.HTTPError as exc:
            state["vision_down"] = True
            raise SkipTest(f"vision not running ({exc.__class__.__name__}) — vision steps skipped")
        assert d["status"] == "ok"
        return d["model"]

    def need_vision():
        if state.get("vision_down"):
            raise SkipTest("vision not running")

    def vis_info():
        need_vision()
        d = vis.get("/vision/info").json()
        labels = {c["label"] for c in d["detector"]["classes"]}
        assert {"keys", "wallet", "hand"} <= labels, labels
        return f"{len(labels)} classes · hands={d['hand_backend']}"

    def vis_detect():
        need_vision()
        with open(args.image, "rb") as f:
            res = vis.post("/vision/detect", files={"file": (Path(args.image).name, f, "image/jpeg")},
                           data={"camera_name": room, "camera_id": "cam-system-test", "user_id": USER, "emit_events": "true", "annotate": "false"})
        res.raise_for_status()
        d = res.json()
        found = {i["label"]: i for i in d["items"]}
        assert args.expect in found, f"expected '{args.expect}', found {list(found)}"
        state["detect"] = d
        it = found[args.expect]
        return f"{args.expect} {it['confidence']:.2f} ({'in hand' if it['near_hand'] else 'not in hand'}) · {d['inference_ms']:.0f} ms"

    def vis_to_memory():
        need_vision()
        deadline = time.time() + 15
        while time.time() < deadline:
            res = mem.get(f"/memory/items/{args.expect}/last-seen", headers=H)
            if res.status_code == 200 and res.json()["camera_name"] == room:
                state["last"] = res.json()
                return f"stored as sighting #{state['last']['id']} in '{room}'"
            time.sleep(0.5)
        raise AssertionError("event did not reach the memory service within 15 s (is the memory URL in config/vision.yaml right?)")

    def direct_ingest():
        if "last" in state:
            return "covered by the vision step"
        img = Path(args.image).read_bytes()
        import base64

        ev = {"event_type": "put_down", "label": args.expect, "confidence": 0.9, "bbox": [10, 10, 100, 100], "frame_width": 640, "frame_height": 480,
              "camera_id": "cam-system-test", "camera_name": room, "location": {"anchor": "table", "relation": "on", "description": "on the table"},
              "user_id": USER, "snapshot_jpeg_b64": base64.b64encode(img).decode()}
        res = mem.post("/memory/events", json=ev)
        assert res.status_code == 201, res.text
        state["last"] = mem.get(f"/memory/items/{args.expect}/last-seen", headers=H).json()
        return "direct event stored"

    def last_image():
        s = state["last"]
        img = mem.get(s["snapshot_url"])
        assert img.status_code == 200 and img.content[:2] == b"\xff\xd8", "snapshot is not a JPEG"
        assert s["when_text"] and s["ago_text"]
        return f"{len(img.content) // 1024} KB · {s['when_text']} · {s['where_text']}"

    def ask_where():
        t0 = time.perf_counter()
        a = mem.post("/memory/ask", json={"question": f"Where did I leave my {args.expect}?"}, headers=H).json()
        ms = (time.perf_counter() - t0) * 1000
        assert room in a["answer"], a["answer"]
        assert a["evidence"] and a["evidence"][0]["snapshot_url"]
        state["ask_ms"] = ms
        return f'"{a["answer"][:90]}…" ({ms:.0f} ms)'

    def ask_typo():
        q = {"wallet": "wheres my wallat", "keys": "where r my keyz", "phone": "where is my fone"}.get(args.expect, f"where is my {args.expect}")
        a = mem.get("/memory/ask", params={"q": q}, headers=H).json()
        assert a["intent"] == "where" and args.expect in a["items"], a
        return f'"{q}" understood'

    def search():
        d = mem.get("/memory/search", params={"q": args.expect}, headers=H).json()
        assert d["results"], d
        return f"{len(d['results'])} result(s)"

    def idempotent():
        ev = {"event_id": uuid.uuid4().hex, "event_type": "seen", "label": args.expect, "confidence": 0.5, "bbox": [1, 1, 5, 5], "frame_width": 10, "frame_height": 10,
              "camera_id": "cam-system-test", "camera_name": room, "user_id": USER, "timestamp": datetime.now(timezone.utc).isoformat()}
        a = mem.post("/memory/events", json=ev).json()
        b = mem.post("/memory/events", json=ev).json()
        assert b["status"] == "duplicate" and a["sighting_id"] == b["sighting_id"], (a, b)
        return f"first={a['status']}, retry={b['status']}"

    def validation():
        res = mem.post("/memory/events", json={"label": "keys", "confidence": 2})
        assert res.status_code == 422
        return "bad event rejected with 422"

    def speed():
        assert state.get("ask_ms", 0) < 1500, f"answer took {state.get('ask_ms'):.0f} ms"
        return f"question answered in {state.get('ask_ms', 0):.0f} ms"

    def personal_item():
        need_vision()
        name = f"System Test {args.expect.title()} {uuid.uuid4().hex[:4]}"
        with open(args.image, "rb") as f:
            res = vis.post("/vision/items", data={"name": name, "category": args.expect}, files=[("files", (Path(args.image).name, f, "image/jpeg"))])
        if res.status_code == 503:
            raise SkipTest("personal item recognition not available on the vision server")
        assert res.status_code == 201, res.text
        item_id = res.json()["item"]["id"]
        state["personal"] = item_id
        with open(args.image, "rb") as f:
            d = vis.post("/vision/detect", files={"file": (Path(args.image).name, f, "image/jpeg")},
                         data={"camera_name": room, "camera_id": "cam-system-test", "user_id": USER, "emit_events": "true", "annotate": "false"}).json()
        assert any(i.get("instance_id") == item_id for i in d["items"]), f"registered item not recognised: {[i.get('display') for i in d['items']]}"
        deadline = time.time() + 15
        while time.time() < deadline:
            a = mem.get("/memory/ask", params={"q": f"where is my {name}"}, headers=H).json()
            if item_id in a["items"] and room in a["answer"]:
                return f"'{name}' recognised by its fingerprint and answered by name"
            time.sleep(0.5)
        raise AssertionError(f"memory did not answer for the personal item: {a['answer']}")

    def cleanup():
        if state.get("personal"):
            vis.delete(f"/vision/items/{state['personal']}")
            mem.delete(f"/memory/items/{state['personal']}", headers=H)
        res = mem.delete(f"/memory/items/{args.expect}", headers=H)
        assert res.status_code in (200, 404), res.text
        assert mem.get(f"/memory/items/{args.expect}/last-seen", headers=H).status_code == 404
        return "test data deleted (privacy delete works)"

    r.check("Memory service is healthy", mem_health)
    r.check("Vision service is healthy", vis_health)
    r.check("Vision vocabulary includes keys, wallet, hand", vis_info)
    r.check("Vision AI detects the item in a real photo", vis_detect)
    r.check("Detection reaches the memory database", vis_to_memory)
    r.check("Direct event ingest (fallback without vision)", direct_ingest)
    r.check("Last detected image and time are served", last_image)
    r.check("Natural-language question is answered with evidence", ask_where)
    r.check("Typos in questions are understood", ask_typo)
    r.check("Keyword search finds the item", search)
    r.check("Retried events are not duplicated", idempotent)
    r.check("Invalid events are rejected", validation)
    r.check("Answer speed", speed)
    r.check("Personal item (My Items) is recognised and remembered by name", personal_item)
    r.check("Forget item removes all memories and photos", cleanup)

    passed = sum(1 for x in r.rows if x[1] == "PASS")
    failed = sum(1 for x in r.rows if x[1] == "FAIL")
    lines = [
        "# FindoraAI — System Test Report",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Platform: {platform.system()} {platform.release()}, Python {platform.python_version()}",
        f"- Services: memory `{args.memory}`, vision `{args.vision}`",
        f"- Test photo: `{Path(args.image).name}` (expected item: {args.expect})",
        f"- Result: **{passed} passed, {failed} failed, {len(r.rows) - passed - failed} skipped**",
        "",
        "| # | Test case | Result | Details | Time (ms) |",
        "|---|-----------|--------|---------|-----------|",
    ]
    for i, (name, status, detail, ms) in enumerate(r.rows, 1):
        mark = {"PASS": "✅ Pass", "FAIL": "❌ Fail", "SKIP": "⏭ Skip"}[status]
        lines.append(f"| {i} | {name} | {mark} | {detail.replace('|', '/')} | {ms:.0f} |")
    (ROOT / "SYSTEM_TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n  {passed} passed, {failed} failed — report written to SYSTEM_TEST_REPORT.md\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
