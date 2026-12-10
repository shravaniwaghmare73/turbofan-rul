"""Tables and charts from the result files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLORS = {"linear": "#9aa0a6", "gbm": "#1a73e8", "cnn": "#d93025"}


def load_results(folder: Path = Path("results")) -> tuple[list[dict], dict | None]:
    subs = [json.loads(p.read_text()) for p in sorted(folder.glob("FD00*.json"))]
    dp = folder / "drift.json"
    return subs, json.loads(dp.read_text()) if dp.exists() else None


def tables(subs: list[dict], drift: dict | None) -> str:
    models = list(subs[0]["models"])
    a = int(round((1 - subs[0]["alpha"]) * 100))
    lines = ["## Test RMSE / PHM08 score (lower is better)\n", "| Subset | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for s in subs:
        cells = []
        for m in models:
            r = s["models"][m]
            best = "**" if m == s["best_model"] else ""
            cells.append(f"{best}{r['rmse']:.2f}{best} / {r['phm_score']:.0f}")
        lines.append(f"| {s['subset']} | " + " | ".join(cells) + " |")
    lines += [f"\n## {a}% prediction intervals on the test engines\n",
              "| Subset | Best model | Split conformal: ± cycles, coverage | Adaptive (CQR): mean width, coverage |", "|---|---|---|---|"]  # fmt: skip
    for s in subs:
        b = s["models"][s["best_model"]]
        lines.append(
            f"| {s['subset']} | {s['best_model']} | ±{b['interval_halfwidth']:.1f}, {b['coverage']:.1%} | {s['cqr']['mean_width']:.1f}, {s['cqr']['coverage']:.1%} |"
        )
    h = subs[0]["horizon"]
    lines += [f"\n## Maintenance rule: pull an engine when its estimate is ≤ {h:.0f} cycles\n",
              "| Subset | Engines due | Rule on | Missed failures | Early pulls | Mean life left when pulled |", "|---|---|---|---|---|---|"]  # fmt: skip
    for s in subs:
        for name, p in s["policy"].items():
            lines.append(
                f"| {s['subset']} | {p['due']} | {name} | {p['missed_failures']} | {p['early_pulls']} | {p['mean_life_left_when_pulled']} |"
            )
    if drift:
        lines += [f"\n## Drift: a model trained on {drift['source']}, served on other subsets\n",
                  "| Served on | Domain-classifier AUC | Mean PSI | RMSE | Interval coverage |", "|---|---|---|---|---|"]  # fmt: skip
        for r in drift["rows"]:
            lines.append(
                f"| {r['target']}{' (same as training)' if r['same_as_training'] else ''} | {r['domain_auc']:.3f} | {r['mean_psi']:.3f} | {r['rmse']:.2f} | {r['coverage']:.1%} |"
            )
    return "\n".join(lines) + "\n"


def plot(subs: list[dict], drift: dict | None, out: Path = Path("docs")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(subs), figsize=(4.2 * len(subs), 4.2), squeeze=False)
    for ax, s in zip(axes[0], subs):
        e = s["engines"]
        true = np.minimum(np.array(e["true"]), 125)
        order = np.argsort(true)
        x = np.arange(len(order))
        ax.fill_between(
            x, np.array(e["cqr_lo"])[order], np.array(e["cqr_hi"])[order], color="#1a73e8", alpha=0.15, lw=0, label="adaptive 90% interval"
        )
        ax.plot(x, true[order], color="#202124", lw=1.5, label="true RUL (capped at 125)")
        ax.scatter(x, np.array(e["pred"])[order], s=6, color=COLORS.get(s["best_model"], "#1a73e8"), label=f"{s['best_model']} prediction")
        ax.set_title(f"{s['subset']}: RMSE {s['models'][s['best_model']]['rmse']:.1f}")
        ax.set_xlabel("test engines, sorted by true RUL")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("remaining useful life (cycles)")
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=150)
    plt.close(fig)

    if drift:
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
        names = [r["target"] + (" (train)" if r["same_as_training"] else "") for r in drift["rows"]]
        a.bar(names, [r["domain_auc"] for r in drift["rows"]], color=["#9aa0a6", "#f29900", "#d93025"][: len(names)])
        a.axhline(0.5, color="#444", lw=1, ls="--")
        a.set_ylim(0.4, 1.02)
        a.set_title("Drift signal: domain-classifier AUC")
        b.bar(names, [r["coverage"] * 100 for r in drift["rows"]], color=["#9aa0a6", "#f29900", "#d93025"][: len(names)])
        b.axhline((1 - drift["alpha"]) * 100, color="#444", lw=1, ls="--")
        b.set_ylim(0, 105)
        b.set_title(f"What happened: {int((1 - drift['alpha']) * 100)}% interval coverage")
        for ax in (a, b):
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Model trained on {drift['source']}, served on other subsets", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "drift.png", dpi=150)
        plt.close(fig)
