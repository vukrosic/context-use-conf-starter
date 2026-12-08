"""Context used: the number of context tokens after which per-position loss stops falling.

Reads runs/main.jsonl (rows with ctx_probe: the loss of the same target tokens read with
1..128 tokens of context, at several training steps). For each curve:
  end loss  = mean loss over the last 16 positions (113-128 tokens seen)
  C_m       = fewest tokens of context after which the loss stays within m nats of the end loss
Writes runs/summary.json, figs/fig1_main.png, figs/fig2_steps_depth.png.

usage: python3 analysis/context_used.py [pack_dir]
"""
import json
import os
import sys

import numpy as np

PACK = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
MARGINS = (0.02, 0.05, 0.10)
END = 16
BLUES = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
INK, INK2 = "#0b0b0b", "#52514e"


def context_used(p, m):
    p = np.asarray(p)
    end = p[-END:].mean()
    over = np.where(p > end + m)[0]
    return int(over[-1] + 2) if len(over) else 1


def load():
    rows = []
    for line in open(os.path.join(PACK, "runs", "main.jsonl")):
        r = json.loads(line)
        if "ctx_probe" in r:
            rows.append(r)
    return rows


def summarize(rows):
    out = []
    for r in rows:
        c = r["config"]
        for st, p in r["ctx_probe"].items():
            p = np.asarray(p)
            out.append(dict(tag=r["tag"], d=c["d"], layers=c["layers"], window=c.get("attn_window", 0),
                            params=r["params"], nonemb=r["nonemb_params"], step=int(st),
                            tokens_seen=int(st) * c["batch"] * c["seq"],
                            end_loss=round(float(p[-END:].mean()), 4), first_loss=round(float(p[0]), 4),
                            min_loss=round(float(p.min()), 4), argmin=int(p.argmin() + 1),
                            gain=round(float(p[0] - p[-END:].mean()), 4),
                            C_rel95=context_used(p, 0.05 * float(p[0] - p[-END:].mean())),
                            tail32=round(float(p[31] - p[-END:].mean()), 4),
                            **{f"C_{m:.2f}": context_used(p, m) for m in MARGINS}))
    return out


def kaplan_fit(p):
    """Kaplan et al. 2020 per-token form L(t) = L_inf + B t^-alpha; returns (L_inf, B, alpha)."""
    from scipy.optimize import curve_fit
    t = np.arange(1, len(p) + 1, dtype=float)
    f = lambda t, L, B, a: L + B * t ** (-a)
    try:
        (L, B, a), _ = curve_fit(f, t, p, p0=(p[-1], p[0] - p[-1], 0.5), maxfev=20000)
    except RuntimeError:
        return None
    return float(L), float(B), float(a)


def baselines(rows, last, m=0.05):
    """Score 5 published ways to read 'context used' against the measured C_m (octave error = |log2 ratio|)."""
    out = {k: [] for k in ("kaplan", "window_avg", "khandelwal", "trained_len")}
    icl, meas = [], []
    for r in rows:
        if r["config"].get("attn_window", 0):
            continue
        for st, p in r["ctx_probe"].items():
            p = np.asarray(p)
            c = context_used(p, m)
            meas.append(c)
            icl.append(float(p[9] - p[99]))           # Olsson et al. 2022 score, scaled: loss at 10 minus loss at 100 tokens
            fit = kaplan_fit(p)
            if fit and fit[2] > 0:
                pred = (fit[1] / m) ** (1 / fit[2])
                out["kaplan"].append(abs(np.log2(max(pred, 1) / c)))
            A = np.cumsum(p) / np.arange(1, len(p) + 1)   # mean loss of a window of c tokens (Xiong et al. 2023, chunk evals)
            over = np.where(A > A[-1] + m)[0]
            cw = int(over[-1] + 2) if len(over) else 1
            out["window_avg"].append(abs(np.log2(cw / c)))
            ck = context_used(p, 0.01 * p[-END:].mean())   # Khandelwal et al. 2018: within 1% of full-context loss
            out["khandelwal"].append(abs(np.log2(ck / c)))
            out["trained_len"].append(abs(np.log2(len(p) / c)))
    from scipy.stats import spearmanr
    k0 = float(np.median(meas))                       # plain extra row: one constant for every curve
    out["constant"] = [abs(np.log2(k0 / c)) for c in meas]
    res = {k: dict(median_octaves=round(float(np.median(v)), 2), n=len(v)) for k, v in out.items()}
    res["olsson_icl"] = dict(spearman_with_C=round(float(spearmanr(icl, meas)[0]), 3), n=len(icl))
    res["constant"]["value"] = k0
    return res


def slope(x, y):
    x, y = np.log2(np.asarray(x, float)), np.log2(np.asarray(y, float))
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = len(x)
    if n > 2:
        resid = y - A @ coef
        se = np.sqrt(resid @ resid / (n - 2) / ((x - x.mean()) @ (x - x.mean())))
    else:
        se = float("nan")
    return float(coef[0]), float(se)


def main():
    rows = load()
    S = summarize(rows)
    last = max(s["step"] for s in S)
    width = sorted([s for s in S if s["layers"] == 2 and s["window"] == 0 and s["step"] == last], key=lambda s: s["d"])
    depth = sorted([s for s in S if s["d"] == 64 and s["window"] == 0 and s["step"] == last], key=lambda s: s["layers"])
    fits = {}
    for m in MARGINS:
        k = f"C_{m:.2f}"
        fits[f"width_{k}"] = slope([s["params"] for s in width], [s[k] for s in width])
        fits[f"width_d_{k}"] = slope([s["d"] for s in width], [s[k] for s in width])
        for d in sorted({s["d"] for s in S if s["layers"] == 2 and s["window"] == 0}):
            ss = sorted([s for s in S if s["d"] == d and s["layers"] == 2 and s["window"] == 0], key=lambda s: s["step"])
            fits[f"steps_d{d}_{k}"] = slope([s["step"] for s in ss], [s[k] for s in ss])
    bl = baselines(rows, last)
    print("baselines", bl)
    json.dump(dict(margins=MARGINS, end_positions=END, rows=S, baselines=bl,
                   fits={k: [round(v[0], 3), round(v[1], 3)] for k, v in fits.items()}),
              open(os.path.join(PACK, "runs", "summary.json"), "w"), indent=1)
    for s in S:
        if s["step"] == last or s["window"]:
            print(s["tag"], s["step"], s["params"], s["end_loss"], s["gain"], [s[f"C_{m:.2f}"] for m in MARGINS], "argmin", s["argmin"])
    for k, v in fits.items():
        print(k, round(v[0], 3), round(v[1], 3))
    plot(rows, S, width, depth, last)
    plot_window_avg(rows, last)


def plot(rows, S, width, depth, last):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    os.makedirs(os.path.join(PACK, "figs"), exist_ok=True)
    byk = {r["tag"]: r for r in rows}
    m0 = MARGINS[1]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    x = np.arange(1, 129)
    for i, s in enumerate(width):
        p = np.asarray(byk[s["tag"]]["ctx_probe"][str(last)])
        ax[0].plot(x, p - p[-END:].mean(), color=BLUES[i % len(BLUES)], lw=2,
                   label=f"width {s['d']} ({s['params'] / 1e6:.2f}M)")
    for j, (tag, col) in enumerate([("d64_L2_w8", CAT[1]), ("d64_L2_w32", CAT[2])]):
        if tag in byk:
            p = np.asarray(byk[tag]["ctx_probe"][str(last)])
            ref = np.asarray(byk["d64_L2"]["ctx_probe"][str(last)])[-END:].mean()
            w = byk[tag]["config"]["attn_window"]
            ax[0].plot(x, p - ref, color=col, lw=2, ls="--", label=f"width 64, attention window {w}")
            ax[0].axvline(2 * (w - 1) + 1, color=col, lw=1, ls=":")
    for m in MARGINS:
        ax[0].axhline(m, color=INK2, lw=0.6, ls=":")
    ax[0].set_xscale("log", base=2)
    ax[0].set_ylim(-0.03, 0.5)
    ax[0].set_xlabel("tokens of context seen")
    ax[0].set_ylabel("loss minus loss at 113-128 tokens (nats)")
    ax[0].set_title("(a) loss of the same tokens vs context, 800 steps", fontsize=9, loc="left")
    ax[0].set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax[0].set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax[0].legend(fontsize=6.5, frameon=False, ncol=1)

    for i, m in enumerate(MARGINS):
        k = f"C_{m:.2f}"
        ax[1].plot([s["params"] for s in width], [s[k] for s in width], "o-", color=CAT[i], lw=2, ms=6,
                   label=f"margin {m:.2f} nats")
    ax[1].set_xscale("log")
    ax[1].set_xticks([s["params"] for s in width])
    ax[1].set_xticklabels([f"{s['params'] / 1e6:.2f}M\nw{s['d']}" for s in width], fontsize=7)
    ax[1].minorticks_off()
    ax[1].set_ylim(0, 20)
    ax[1].set_xlabel("parameters and width (2 layers)")
    ax[1].set_ylabel("context used (tokens)")
    ax[1].set_title("(b) context used vs model size, 800 steps", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(PACK, "figs", "fig1_main.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    k = f"C_{m0:.2f}"
    ws = sorted({s["d"] for s in width})
    for i, d in enumerate(ws):
        ss = sorted([s for s in S if s["d"] == d and s["layers"] == 2 and s["window"] == 0], key=lambda s: s["step"])
        ax[0].plot([s["step"] for s in ss], [s[k] for s in ss], "o-", color=BLUES[i % len(BLUES)], lw=2, ms=5,
                   label=f"width {d}")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks([50, 100, 200, 400, 800])
    ax[0].set_xticklabels(["50", "100", "200", "400", "800"])
    ax[0].set_ylim(0, 24)
    ax[0].set_xlabel("training steps (2,048 tokens each)")
    ax[0].set_ylabel(f"context used (tokens), margin {m0:.2f}")
    ax[0].set_title("(a) context used falls, then rises, in training", fontsize=9, loc="left")
    ax[0].legend(fontsize=7, frameon=False)
    for i, m in enumerate(MARGINS):
        kk = f"C_{m:.2f}"
        ax[1].plot([s["layers"] for s in depth], [s[kk] for s in depth], "o-", color=CAT[i], lw=2, ms=6,
                   label=f"margin {m:.2f} nats")
    ax[1].set_ylim(0, 20)
    ax[1].set_xticks([s["layers"] for s in depth])
    ax[1].set_xlabel("layers (width 64)")
    ax[1].set_ylabel("context used (tokens)")
    ax[1].set_title("(b) context used vs depth, 800 steps", fontsize=9, loc="left")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(PACK, "figs", "fig2_steps_depth.png"), dpi=200)
    plt.close(fig)


def plot_window_avg(rows, last):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = next(r for r in rows if r["tag"] == "d64_L2")
    p = np.asarray(r["ctx_probe"][str(last)])
    x = np.arange(1, len(p) + 1)
    A = np.cumsum(p) / x
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(x, p - p[-END:].mean(), color=CAT[0], lw=2, label="loss at position c (this paper)")
    ax.plot(x, A - A[-1], color=CAT[1], lw=2, label="mean loss of a c-token window")
    for m in MARGINS[1:2]:
        ax.axhline(m, color=INK2, lw=0.6, ls=":")
    c1 = context_used(p, MARGINS[1])
    over = np.where(A > A[-1] + MARGINS[1])[0]
    c2 = int(over[-1] + 2)
    for c, col in ((c1, CAT[0]), (c2, CAT[1])):
        ax.axvline(c, color=col, lw=1, ls="--")
        ax.text(c * 1.05, 0.42, f"{c}", color=INK, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.set_ylim(-0.02, 0.5)
    ax.set_xlabel("tokens of context c")
    ax.set_ylabel("loss above its value at 128 (nats)")
    ax.legend(fontsize=7, frameon=False)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig.tight_layout()
    fig.savefig(os.path.join(PACK, "figs", "fig3_window_avg.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
