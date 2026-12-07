"""Findora Memory command line.

    python -m findora_memory serve [--seed-demo] [--port 8001]
    python -m findora_memory seed [--reset]
    python -m findora_memory ask "Where did I leave my keys?"
    python -m findora_memory stats
    python -m findora_memory cleanup [--days 30] [--keep 5]
    python -m findora_memory export [--format csv|json] [--out file]
    python -m findora_memory test-report        (runs all tests -> TEST_REPORT.md)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m findora_memory", description="Findora Memory — object memory & natural-language recall")
    ap.add_argument("--user", default="default", help="user id (default: default)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("serve", help="start the API + dashboard")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--seed-demo", action="store_true", help="load demo memories on start (only if the database is empty)")
    p = sub.add_parser("seed", help="load 3 days of demo memories")
    p.add_argument("--reset", action="store_true", help="delete this user's memories first")
    p = sub.add_parser("ask", help="ask a question in plain English")
    p.add_argument("question", nargs="+")
    sub.add_parser("stats", help="database statistics")
    p = sub.add_parser("cleanup", help="apply the photo retention policy")
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--keep", type=int, default=None)
    p = sub.add_parser("export", help="export all memories")
    p.add_argument("--format", choices=["csv", "json"], default="csv")
    p.add_argument("--out", default=None)
    sub.add_parser("test-report", help="run the test-suite and write TEST_REPORT.md")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args.cmd is None:
        ap.print_help()
        return 0
    if args.cmd == "test-report":
        from .report import run_report

        return run_report()

    from .service import MemoryService

    svc = MemoryService()

    if args.cmd == "serve":
        import uvicorn

        from .api import create_app

        if args.seed_demo and not svc.known_labels(args.user):
            from .seed import seed_demo

            print("Seeding demo memories:", seed_demo(svc, args.user))
        host = args.host or svc.settings.host
        port = args.port or svc.settings.port
        print("\n  Findora Memory is starting")
        print(f"  Dashboard : http://localhost:{port}")
        print(f"  API docs  : http://localhost:{port}/docs")
        print(f"  Database  : {svc.settings.db_url}")
        print(f"  Photos    : {svc.settings.media_dir}{'  (encrypted)' if svc.media.encrypted else ''}\n")
        uvicorn.run(create_app(svc), host=host, port=port, log_level="info")
        return 0
    if args.cmd == "seed":
        from .seed import seed_demo

        print(json.dumps(seed_demo(svc, args.user, reset=args.reset)))
        return 0
    if args.cmd == "ask":
        res = svc.ask(args.user, " ".join(args.question))
        print("\n" + res["answer"] + "\n")
        for e in res["evidence"][:3]:
            print(f"  • {e['display_name']} {e['event_text']} {e['where_text']} — {e['when_text']}  [{e['snapshot_url']}]")
        return 0
    if args.cmd == "stats":
        print(json.dumps(svc.stats(args.user), indent=2))
        return 0
    if args.cmd == "cleanup":
        print(json.dumps(svc.cleanup(args.days, args.keep), indent=2))
        return 0
    if args.cmd == "export":
        data = svc.export_csv(args.user) if args.format == "csv" else json.dumps(svc.export_rows(args.user), indent=2)
        if args.out:
            Path(args.out).write_text(data, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            print(data)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
