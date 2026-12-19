#!/usr/bin/env python3
"""Draw the README figures of vk-amd-kit from figures.json (same folder).

Usage: python docs/img/make_figures.py      (needs matplotlib)
Every number comes from figures.json; nothing is measured here.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "figures.json").read_text())

# Palette. OURS = our build in every chart of every repo; STOCK = upstream / CPU / baseline. No other orange or red.
OURS, OURS_LIGHT, OURS_PALE = "#f47230", "#f9a77e", "#fcd3be"
STOCK, STOCK_DARK = "#8c8c8c", "#555555"
BLUE, SKY, GREEN, PURPLE = "#0072b2", "#56b4e9", "#009e73", "#cc79a7"
INK, MUTED = "#222222", "#666666"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.family": "DejaVu Sans",
})


def clean(ax, grid="x"):
    ax.grid(axis=grid, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def finish(fig, name, source, y=-0.12):
    fig.text(0.01, y, source, fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def patch_gains():
    rows = D["patch_tg128_gain_pct"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i
        col = OURS if "combined" in r["patch"] else OURS_LIGHT
        ax.barh(y, r["gain"], color=col, height=0.5)
        if r["lo"] is not None:
            ax.plot([r["lo"], r["hi"]], [y, y], color=INK, lw=1.6, solid_capstyle="butt")
            for e in (r["lo"], r["hi"]):
                ax.plot([e, e], [y - 0.12, y + 0.12], color=INK, lw=1.6)
        right = r["hi"] if r["hi"] is not None else r["gain"]
        ax.text(right + 0.06, y, f'+{r["gain"]:g} %', va="center", fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["patch"] for r in rows][::-1])
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlim(-0.3, 2.8)
    ax.set_xlabel("tg128 change, master -> patch (%)")
    ax.set_title("End-to-end decode gain per patch (each about +0.5 %)", loc="left")
    clean(ax)
    finish(fig, "patch-gains.png",
           "Source: README.md, RESULTS.md. RX 9070 XT, Windows 11, Vulkan, llama.cpp 4fd791031, results as of 2026-12-18.\n"
           "Whiskers: per-round range (0001, combined) or 90 % CI (M1c). RESULTS.md gives no range for 0002.")


def hip_vs_vulkan():
    h = D["hip_vs_vulkan"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3))
    for ax, key, title in [(axes[0], "pp512_tps", "pp512 (prompt)"), (axes[1], "tg128_tps", "tg128 (decode)")]:
        v = h[key]
        vals = [v["HIP"], v["Vulkan"]]
        ax.bar([0, 1], vals, color=[STOCK, BLUE], width=0.55)
        for i, x in enumerate(vals):
            ax.text(i, x * 1.02, f"{x:g}", ha="center", va="bottom", fontweight="bold")
        ax.text(0.5, max(vals) * 1.17, f"Vulkan / HIP = {vals[1] / vals[0]:.2f}", ha="center", color=INK, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HIP (ROCm 7.2)", "Vulkan"])
        ax.set_ylim(0, max(vals) * 1.3)
        ax.set_ylabel("tokens per second")
        ax.set_title(title, loc="left")
        clean(ax, "y")
    fig.suptitle("Same card, same commit, same model: Vulkan vs HIP", x=0.01, ha="left", y=1.02, fontsize=12)
    finish(fig, "hip-vs-vulkan.png",
           "Source: RESULTS.md 'HIP vs Vulkan'. RX 9070 XT, Windows 11, llama.cpp 4fd791031, results as of 2026-12-18.")


def decode_breakdown():
    s = D["decode_share_pct"]
    b = D["bandwidth_use_pct"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.75})
    ax = axes[0]
    names = list(s)
    cols = [BLUE if n == "dense mat-vec" else (PURPLE if n == "MoE expert ops" else STOCK) for n in names]
    for i, n in enumerate(names):
        y = len(names) - 1 - i
        ax.barh(y, s[n], color=cols[i], height=0.55)
        ax.text(s[n] + 1, y, f"{s[n]:g} %", va="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.set_xlim(0, 60)
    ax.set_xlabel("share of decode GPU time, 1 token (%)")
    ax.set_title("Where decode time goes", loc="left")
    clean(ax)
    ax = axes[1]
    for i, r in enumerate(b):
        y = len(b) - 1 - i
        if r["lo"] == r["hi"]:
            ax.barh(y, r["hi"], color=BLUE, height=0.55)
            ax.text(r["hi"] + 1.5, y, f'{r["hi"]} %', va="center")
        else:
            ax.barh(y, r["hi"] - r["lo"], left=r["lo"], color=PURPLE, height=0.55)
            ax.text(r["hi"] + 1.5, y, f'{r["lo"]} to {r["hi"]} %', va="center")
    ax.set_yticks(range(len(b)))
    ax.set_yticklabels([r["op"] for r in b][::-1])
    ax.set_xlim(0, 120)
    ax.set_xlabel(f'% of {D["peak_bandwidth_gb_s"]} GB/s peak bandwidth')
    ax.set_title("How close the mat-vecs run to peak", loc="left")
    clean(ax)
    finish(fig, "decode-breakdown.png",
           "Source: README.md, RESULTS.md 'Where decode time goes' (Vulkan perf logger). RX 9070 XT, Qwen4-35B-A3B UD-IQ2_XXS, results as of 2026-12-18.")


if __name__ == "__main__":
    patch_gains()
    hip_vs_vulkan()
    decode_breakdown()
