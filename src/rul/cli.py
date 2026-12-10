"""rul: remaining-useful-life prediction on NASA C-MAPSS.

rul download                   fetch the data into data/raw (or --zip a CMAPSSData.zip you downloaded)
rul eval                       train, calibrate and test on FD001-FD004 -> results/FD00x.json
rul drift                      train on FD001, serve on FD001 / FD003 / FD002 -> results/drift.json
rul report                     tables -> results/summary.md, charts -> docs/*.png
rul all                        everything above in one go
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("data/raw")


def cmd_download(a):
    from .data import _extract, download

    if a.zip:
        ROOT.mkdir(parents=True, exist_ok=True)
        if not _extract(Path(a.zip).read_bytes(), ROOT):
            raise SystemExit(f"no C-MAPSS files found in {a.zip}")
        print(f"extracted to {ROOT}")
    else:
        download(ROOT)


def cmd_eval(a):
    from .evaluate import run_subset

    Path("results").mkdir(exist_ok=True)
    for s in a.subsets.split(","):
        r = run_subset(s, ROOT, models=a.models.split(","), alpha=a.alpha, horizon=a.horizon, epochs=a.epochs, seed=a.seed)
        Path(f"results/{s}.json").write_text(json.dumps(r, indent=1))
        print(f"  -> results/{s}.json ({r['seconds']:.0f}s)\n")


def cmd_drift(a):
    from .evaluate import drift

    Path("results").mkdir(exist_ok=True)
    r = drift(ROOT, alpha=a.alpha, seed=a.seed)
    Path("results/drift.json").write_text(json.dumps(r, indent=1))
    print("  -> results/drift.json")


def cmd_report(a):
    from .report import load_results, plot, tables

    subs, dr = load_results()
    if not subs:
        raise SystemExit("no results yet: run `rul eval` first")
    text = tables(subs, dr)
    print(text)
    Path("results/summary.md").write_text(text)
    plot(subs, dr)
    print("wrote results/summary.md, docs/predictions.png" + (", docs/drift.png" if dr else ""))


def cmd_all(a):
    from .data import download

    download(ROOT)
    cmd_eval(a)
    cmd_drift(a)
    cmd_report(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rul", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("download")
    s.add_argument("--zip", help="a CMAPSSData.zip downloaded by hand")
    s.set_defaults(fn=cmd_download)

    def common(s):
        s.add_argument("--subsets", default="FD001,FD002,FD003,FD004")
        s.add_argument("--models", default="linear,gbm,cnn")
        s.add_argument("--alpha", type=float, default=0.1, help="intervals cover 1 - alpha")
        s.add_argument("--horizon", type=float, default=30, help="maintenance horizon in cycles")
        s.add_argument("--epochs", type=int, default=25, help="CNN training epochs")
        s.add_argument("--seed", type=int, default=0)

    for name, fn in (("eval", cmd_eval), ("drift", cmd_drift), ("all", cmd_all)):
        s = sub.add_parser(name)
        common(s)
        s.set_defaults(fn=fn)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
