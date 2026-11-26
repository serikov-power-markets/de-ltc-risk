"""Command line of the daily tool.

  ltc fit                                   fit the price model on 2024-2025 and store it as JSON
  ltc report --limit 25 [--paths 100]       value the book, check the limit, explain the change
  ltc serve                                 HTTP service (extra "api")

Exit code of `report`: 0 green or amber, 2 limit exceeded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data, market, run, tool


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ltc", description="Long-term power contract risk")
    p.add_argument("--root", type=Path, default=Path.cwd())
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("fit", help="fit and store the price model")
    r = sub.add_parser("report", help="daily risk report of the book")
    r.add_argument("--book", type=Path)
    r.add_argument("--limit", type=float, required=True, help="limit on the tail shortfall, million EUR")
    r.add_argument("--paths", type=int, default=100)
    r.add_argument("--as-of")
    r.add_argument("--gas", type=float)
    r.add_argument("--eua", type=float)
    s = sub.add_parser("serve", help="HTTP service")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    ops = args.root / "data" / "ops"
    model_file = ops / "model.json"
    if args.command == "fit":
        history = data.history()
        tool.save_model(market.PriceModel.fit(history[history.year >= run.FORWARD_FROM]), model_file)
        print(f"model written to {model_file}")
        return 0
    if not model_file.exists():
        print("no stored model: run `ltc fit` first", file=sys.stderr)
        return 1
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(model_file), host="127.0.0.1", port=args.port)
        return 0
    book = tool.load_book(args.book or args.root / "data" / "inputs" / "book.json")
    result = tool.daily_report(tool.load_model(model_file), book, ops / "reports", args.limit, args.paths,
                               args.gas, args.eua, args.as_of)
    print(json.dumps({k: v for k, v in result.items() if k != "book"}, indent=2))
    return 2 if result["status"] == "red" else 0


if __name__ == "__main__":
    sys.exit(main())
