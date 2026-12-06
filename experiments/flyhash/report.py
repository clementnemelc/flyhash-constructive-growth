"""Merge grow.py runs, build the README §7.4 table and the three §4.6 curves.

Usage:  python report.py
Reads results/growth/<group>_s<seed>.json; writes results/growth.json (all runs),
results/growth_summary.json (per-group means) and results/curves.png, and prints
the §7.4 table and the outside-database query table as Markdown. Group K (k-means
templates, §7.8) comes from results/supplement3_data.json. The plot holds 8
categorical colours at most, so F, F_sign, F_val, C_norm, D_norm and D_FN(_norm)
are in the tables only.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
M_A, M_MAX, MARGIN = 7840, 3920, 0.02
GROUPS = ["A", "A8", "B", "C", "D", "D_FN", "E", "F", "F_sign", "F_val",
          "C_norm", "D_norm", "D_FN_norm", "E_norm", "K"]
PLOTTED = ["A", "B", "C", "D", "E", "E_norm", "A8", "K"]  # validated slot order
FANIN = 78
# fixed slot per entity, so a group keeps its colour across versions of the figure
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e87ba4",
          "E_norm": "#008300", "A8": "#6250d6", "K": "#e34948"}
MARKERS = dict(zip(PLOTTED, "oPsD^vxX"))
LABELS = {"A": "A 原版 FlyHash", "A8": "A8 全部 R8 取樣", "B": "B 隨機逐步加", "C": "C ＋敏感度 R8（與 A 重合）",
          "D": "D ＋Upstart R11", "D_FN": "D_FN R11 只留假陰性細胞", "E": "E 全開", "F": "F 每點隨機挑 k 個",
          "F_sign": "F_sign 固定 k 個、取正負號", "F_val": "F_val 固定 k 個、保留活化值",
          "C_norm": "C_norm", "D_norm": "D_norm", "D_FN_norm": "D_FN_norm", "E_norm": "E_norm 全開＋正規化",
          "K": "K k-means 模板（資料依賴）"}
F_KEYS = ("F", "F_sign", "F_val")


def load_runs():
    runs = {}
    for p in sorted((RES / "growth").glob("*_s*.json")):
        g, s = p.stem.split("_s")
        runs[(g, int(s))] = json.loads(p.read_text(encoding="utf-8"))
    for (g, s), r in list(runs.items()):  # F variants = E's network without the top-k step
        if g == "E":
            for f in F_KEYS:
                if all(f in c for c in r["checkpoints"]):
                    runs[(f, s)] = {"checkpoints": [{**c, **c[f]} for c in r["checkpoints"]]}
    kpath = RES / "supplement3_data.json"
    if kpath.exists():
        # shortcut: K's +1/-1 split is not recorded, so exc holds all FANIN * m synapses and inh = 0
        for s, ms in json.loads(kpath.read_text(encoding="utf-8"))["K"].items():
            runs[("K", int(s))] = {"checkpoints": [
                {"m": int(m), "exc": FANIN * int(m), "inh": 0, "cost": (FANIN + 1) * int(m), **r["topk"]}
                for m, r in ms.items()]}
    return runs


def curves(runs):
    """group -> sorted list of (m, {metric: (mean, std, n)})."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (g, _), r in runs.items():
        for c in r["checkpoints"]:
            for key, v in (("map", c["map"]), ("p200", c["p200"]), ("syn", c["exc"] + c["inh"]),
                           ("inh", c["inh"]), ("cost", c["cost"])):
                acc[g][c["m"]][key].append(v)
            if "ext" in c and g not in F_KEYS:
                acc[g][c["m"]]["ext"].append(c["ext"]["map"])
    return {g: [(m, {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
                     for k, v in d.items()})
                for m, d in sorted(ms.items())]
            for g, ms in acc.items()}


def first_reach(points, thr):
    """First checkpoint (m, metrics) whose mean mAP >= thr, or None."""
    return next(((m, d) for m, d in points if d["map"][0] >= thr), None)


def seed_reach(runs, g, thr_by_seed):
    """Per seed, the first m with mAP >= that seed's own threshold (None if never)."""
    out = {}
    for (gg, s), r in runs.items():
        if gg == g and s in thr_by_seed:
            out[s] = next((c["m"] for c in r["checkpoints"] if c["map"] >= thr_by_seed[s]), None)
    return out


def summarize(runs, cv):
    a_full = {s: next(c for c in r["checkpoints"] if c["m"] == M_A) for (g, s), r in runs.items() if g == "A"}
    thr_by_seed = {s: c["map"] - MARGIN for s, c in a_full.items()}
    a_map = float(np.mean([c["map"] for c in a_full.values()]))
    a_syn = float(np.mean([c["exc"] + c["inh"] for c in a_full.values()]))
    thr = a_map - MARGIN
    rows = {}
    for g in GROUPS:
        if g not in cv:
            continue
        hit = first_reach([p for p in cv[g] if p[0] <= M_MAX], thr)
        last = [p for p in cv[g] if p[0] <= M_MAX][-1]
        per_seed = seed_reach(runs, g, thr_by_seed)
        rows[g] = {
            "n_seeds": last[1]["map"][2],
            "reach_m": hit[0] if hit else None,
            "reach_syn": hit[1]["syn"][0] if hit else None,
            "map_at_max": last[1]["map"][:2], "p200_at_max": last[1]["p200"][:2], "m_max": last[0],
            "seeds_reached": sum(v is not None for v in per_seed.values()), "per_seed_reach_m": per_seed,
            "noninferior_and_cheaper": bool(hit) and (hit[0] <= M_A // 2 or hit[1]["syn"][0] <= a_syn / 2),
        }
    return {"A_map_7840": a_map, "A_syn_7840": a_syn, "threshold": thr, "groups": rows}


def table(summary):
    pct = lambda x: f"{100 * x[0]:.1f} ± {100 * x[1]:.1f}"
    lines = ["| 組別 | 種子數 | 達到非劣時的 m | 達到非劣時的突觸數 | 達標種子數（m ≤ 3,920） | m = 3,920 時的 mAP | m = 3,920 時的 P@200 | 是否「非劣且更省」 |",
             "|---|---|---|---|---|---|---|---|"]
    for g, r in summary["groups"].items():
        reach = f"{r['reach_m']:,}" if r["reach_m"] else "未達"
        syn = f"{r['reach_syn']:,.0f}" if r["reach_syn"] else "—"
        verdict = "是" if r["noninferior_and_cheaper"] else "否"
        lines.append(f"| {g} | {r['n_seeds']} | {reach} | {syn} | {r['seeds_reached']}／{r['n_seeds']} | "
                     f"{pct(r['map_at_max'])} | {pct(r['p200_at_max'])} | {verdict} |")
    return "\n".join(lines)


def ext_table(cv):
    """mAP on database queries vs. queries from outside the database (MNIST test rows)."""
    pct = lambda x: f"{100 * x[0]:.1f} ± {100 * x[1]:.1f}"
    lines = ["| 組別 | m | 資料庫內查詢 mAP | 資料庫外查詢 mAP | 差（外 − 內） |", "|---|---|---|---|---|"]
    for g in GROUPS:
        for m, d in cv.get(g, []):
            if "ext" in d and m in (M_MAX, M_A):
                lines.append(f"| {g} | {m:,} | {pct(d['map'])} | {pct(d['ext'])} | "
                             f"{100 * (d['ext'][0] - d['map'][0]):+.1f} |")
    return "\n".join(lines)


def plot(cv, summary, path):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    xs = [("m", "Kenyon 細胞數 m"), ("syn", "突觸數（非零權重）"), ("cost", "推論成本（突觸加法＋m）")]
    for ax, (key, xlabel) in zip(axes, xs):
        for g in PLOTTED:
            if g not in cv:
                continue
            pts = cv[g]
            x = np.array([p[0] if key == "m" else p[1][key][0] for p in pts], float)
            y = np.array([100 * p[1]["map"][0] for p in pts])
            e = np.array([100 * p[1]["map"][1] for p in pts])
            ax.plot(x, y, color=COLORS[g], marker=MARKERS[g], ms=6, lw=2,
                    ls="--" if g in ("K", "E_norm") else "-", label=LABELS[g])
            ax.fill_between(x, y - e, y + e, color=COLORS[g], alpha=0.12, lw=0)
        ax.axhline(100 * summary["threshold"], color="#888780", lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", color="#e6e5e0", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].axvline(M_MAX, color="#888780", lw=1, ls=":")
    axes[0].text(M_MAX * 0.93, 34, "m = 3,920（組 A 的 50%）", color="#5f5e5a", fontsize=9, ha="right")
    axes[2].text(axes[2].get_xlim()[1], 100 * summary["threshold"] - 3.2,
                 f"非劣門檻 {100 * summary['threshold']:.1f}%", color="#5f5e5a", fontsize=9, ha="right")
    axes[0].set_ylabel("mAP（%，k = 8，評估查詢；平均 ± 標準差）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("FlyHash 建構式生長：MNIST，k = 8，二值標籤，10 個種子", fontsize=13)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    runs = load_runs()
    merged = {f"{g}/s{s}": r for (g, s), r in sorted(runs.items()) if g not in F_KEYS}
    with open(RES / "growth.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(merged, f, indent=1)
    cv = curves(runs)
    summary = summarize(runs, cv)
    summary["curves"] = cv
    with open(RES / "growth_summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    plot(cv, summary, RES / "curves.png")
    print(f"A(7840) mAP {100 * summary['A_map_7840']:.2f}%  threshold {100 * summary['threshold']:.2f}%  "
          f"A(7840) synapses {summary['A_syn_7840']:,.0f}")
    print(table(summary))
    print(ext_table(cv))
    for g, r in summary["groups"].items():
        print(g, "per-seed reach m:", r["per_seed_reach_m"])


if __name__ == "__main__":
    main()
