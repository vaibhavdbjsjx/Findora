"""`python -m findora_memory test-report` — run every test and write TEST_REPORT.md (for the project report)."""

from __future__ import annotations

import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_report() -> int:
    junit = ROOT / "data" / "junit.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}"], cwd=ROOT)
    tree = ET.parse(junit)
    cases = []
    for tc in tree.iter("testcase"):
        status = "PASS"
        detail = ""
        for tag in ("failure", "error"):
            node = tc.find(tag)
            if node is not None:
                status = "FAIL"
                detail = (node.get("message") or "")[:120]
        if tc.find("skipped") is not None:
            status = "SKIP"
        module = tc.get("classname", "").split(".")[-1].replace("test_", "")
        name = tc.get("name", "").replace("test_", "").replace("_", " ")
        cases.append((module, name, status, float(tc.get("time", 0)), detail))
    passed = sum(1 for c in cases if c[2] == "PASS")
    failed = sum(1 for c in cases if c[2] == "FAIL")
    lines = [
        "# Findora Memory — Test Report",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Platform: {platform.system()} {platform.release()}, Python {platform.python_version()}",
        f"- Result: **{passed} passed, {failed} failed** out of {len(cases)} test cases ({time.time() - t0:.1f}s)",
        "",
        "| # | Area | Test case | Result | Time (s) |",
        "|---|------|-----------|--------|----------|",
    ]
    for i, (module, name, status, secs, detail) in enumerate(cases, 1):
        mark = {"PASS": "✅ Pass", "FAIL": "❌ Fail", "SKIP": "⏭ Skip"}[status]
        lines.append(f"| {i} | {module} | {name}{' — ' + detail if detail else ''} | {mark} | {secs:.2f} |")
    out = ROOT / "TEST_REPORT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {out}  ({passed} passed, {failed} failed)")
    return proc.returncode
