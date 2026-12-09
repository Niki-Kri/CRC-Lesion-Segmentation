"""Step 3 (Neha + Anupriya run, Bidyasha makes figures): all experiments of the paper.

    python experiments.py --stats pool_stats.npz --trials 1000

Writes results/ : results.json, table_main.md, fig_*.png
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from crc import (curves, crc_lambda, mondrian_strata, mondrian_lambda, weighted_crc_lambda,
                 domain_weights, idx_of_threshold, ltt_lambda, platt_threshold)

SIZE_NAMES = ["small", "medium", "large"]


def load(path):
    d = np.load(path)
    lam, L, A = curves(d["fg_hist"], d["all_hist"], d["true_area"].astype(float))
    return d, lam, L, A


def evaluate(idx_test, lam_idx, L, A, true_area, size_bin):
    """lam_idx: scalar or per-test-image grid index."""
    lam_idx = np.broadcast_to(lam_idx, idx_test.shape)
    loss = L[idx_test, lam_idx]
    infl = A[idx_test, lam_idx] / np.maximum(true_area[idx_test], 1)
    per = [loss[size_bin[idx_test] == k].mean() if (size_bin[idx_test] == k).any() else np.nan for k in range(3)]
    return loss.mean(), per, infl.mean()


def main_experiment(d, L, A, alpha, trials, rng):
    N, B1 = L.shape; B = B1 - 1
    ta = d["true_area"].astype(float)
    size_bin = np.digitize(ta, np.quantile(ta, [1 / 3, 2 / 3]))       # evaluation bins: TRUE size
    logpred = d["feats"][:, 6]                                         # Mondrian strata: PREDICTED size
    methods = ["Threshold 0.5", "Temp. scaling + 0.5", "Platt + 0.5", "Learn-then-Test", "CRC (marginal)", "Mondrian CRC (ours)"]
    rec = {m: {"risk": [], "per": [], "infl": [], "pper": [], "parea": []} for m in methods}
    for _ in range(trials):
        perm = rng.permutation(N); cal, test = perm[: N // 2], perm[N // 2:]
        cuts = np.quantile(logpred[cal], [1 / 3, 2 / 3])
        s_cal, s_test = mondrian_strata(logpred[cal], cuts), mondrian_strata(logpred[test], cuts)
        t_platt = platt_threshold(d["fg_hist"][cal], d["all_hist"][cal])
        lam_m = mondrian_lambda(L[cal], s_cal, 3, alpha)
        choices = {
            "Threshold 0.5": idx_of_threshold(0.5, B),
            # temperature scaling is monotone in the logit, so the 0.5 mask is unchanged (reported for completeness)
            "Temp. scaling + 0.5": idx_of_threshold(0.5, B),
            "Platt + 0.5": idx_of_threshold(t_platt, B),
            "Learn-then-Test": ltt_lambda(L[cal], alpha),
            "CRC (marginal)": crc_lambda(L[cal], alpha),
            "Mondrian CRC (ours)": lam_m[s_test],
        }
        for m, li in choices.items():
            r, per, infl = evaluate(test, li, L, A, ta, size_bin)
            rec[m]["risk"].append(r); rec[m]["per"].append(per); rec[m]["infl"].append(infl)
            # same quantities grouped by PREDICTED-size stratum (what Mondrian conditions on)
            li_b = np.broadcast_to(li, test.shape)
            lo, ar = L[test, li_b], A[test, li_b] / np.maximum(ta[test], 1)
            rec[m]["pper"].append([lo[s_test == k].mean() if (s_test == k).any() else np.nan for k in range(3)])
            rec[m]["parea"].append([ar[s_test == k].mean() if (s_test == k).any() else np.nan for k in range(3)])
    out = {}
    for m in methods:
        risk = np.array(rec[m]["risk"]); per = np.nanmean(np.array(rec[m]["per"]), 0)
        pper = np.nanmean(np.array(rec[m]["pper"]), 0); parea = np.nanmean(np.array(rec[m]["parea"]), 0)
        out[m] = {"risk_mean": risk.mean(), "risk_std": risk.std(), "violation_rate": (risk > alpha).mean(),
                  "risk_small": per[0], "risk_medium": per[1], "risk_large": per[2],
                  "area_inflation": float(np.mean(rec[m]["infl"])), "all_risks": risk.tolist(),
                  "pred_risk": pper.tolist(), "pred_area": parea.tolist()}
    return out


def alpha_sweep(L, d, alphas, trials, rng):
    N = len(L); ta = d["true_area"].astype(float); logpred = d["feats"][:, 6]
    small = ta <= np.quantile(ta, 1 / 3)
    res = {"crc": [], "mondrian": [], "crc_small": [], "mondrian_small": []}
    for a in alphas:
        r = {k: [] for k in res}
        for _ in range(trials):
            perm = rng.permutation(N); cal, test = perm[: N // 2], perm[N // 2:]
            cuts = np.quantile(logpred[cal], [1 / 3, 2 / 3])
            s_cal, s_test = mondrian_strata(logpred[cal], cuts), mondrian_strata(logpred[test], cuts)
            lc = crc_lambda(L[cal], a); lm = mondrian_lambda(L[cal], s_cal, 3, a)[s_test]
            lc_loss, lm_loss = L[test, lc], L[test, lm]
            r["crc"].append(lc_loss.mean()); r["mondrian"].append(lm_loss.mean())
            r["crc_small"].append(lc_loss[small[test]].mean()); r["mondrian_small"].append(lm_loss[small[test]].mean())
        for k in res:
            res[k].append(float(np.mean(r[k])))
    return res


def price_vs_nk(L, A, d, alphas, ns, trials, rng):
    """Over-segmentation price of a stratum guarantee as a function of alpha and n_k (smallest-lesion stratum)."""
    ta = d["true_area"].astype(float)
    small_idx = np.where(d["feats"][:, 6] <= np.quantile(d["feats"][:, 6], 1 / 3))[0]
    res = {}
    for a in alphas:
        infl, risk = [], []
        for n in ns:
            ii, rr = [], []
            for _ in range(trials):
                perm = rng.permutation(small_idx)
                if n >= len(perm) - 10:
                    continue
                cal, test = perm[:n], perm[n:]
                li = crc_lambda(L[cal], a)
                ii.append(np.mean(A[test, li] / np.maximum(ta[test], 1))); rr.append(L[test, li].mean())
            infl.append(float(np.mean(ii)) if ii else np.nan); risk.append(float(np.mean(rr)) if rr else np.nan)
        res[str(a)] = {"inflation": infl, "risk": risk}
    return res


def shift_experiment(L, A, d, alpha, gamma, trials, rng):
    """Simulated 'new hospital' with covariate shift: a screening clinic that sees more SMALL lesions.
    Test images are resampled with probability proportional to exp(gamma * z), z = -standardised log predicted area.
    Because only P(x) changes (P(y|x) is untouched), this is a true covariate shift."""
    N = len(L); f = d["feats"]; z = -(f[:, 6] - f[:, 6].mean()) / f[:, 6].std()
    ta = d["true_area"].astype(float)
    res = {"CRC (unweighted)": [], "Weighted CRC (oracle w)": [], "Weighted CRC (estimated w)": [], "w_log_err": []}
    area = {k: [] for k in res if k != "w_log_err"}
    for _ in range(trials):
        perm = rng.permutation(N); cal, pool = perm[: N // 2], perm[N // 2:]
        pr = np.exp(gamma * z[pool]); pr /= pr.sum()
        test = rng.choice(pool, size=len(pool), replace=True, p=pr)
        w_true = lambda idx: np.exp(gamma * z[idx])
        wc_hat, wt_hat = domain_weights(f[cal], f[test])
        l_unw = crc_lambda(L[cal], alpha)
        l_or = weighted_crc_lambda(L[cal], w_true(cal), w_true(test), alpha)
        l_est = weighted_crc_lambda(L[cal], wc_hat, wt_hat, alpha)
        area["CRC (unweighted)"].append(np.mean(A[test, l_unw] / np.maximum(ta[test], 1)))
        area["Weighted CRC (oracle w)"].append(np.mean(A[test, l_or] / np.maximum(ta[test], 1)))
        area["Weighted CRC (estimated w)"].append(np.mean(A[test, l_est] / np.maximum(ta[test], 1)))
        res["CRC (unweighted)"].append(L[test, l_unw].mean())
        res["Weighted CRC (oracle w)"].append(L[test, l_or].mean())
        res["Weighted CRC (estimated w)"].append(L[test, l_est].mean())
        # weight-estimation error on the calibration set (both normalised to mean 1)
        wt = w_true(cal); wt /= wt.mean(); wh = wc_hat / wc_hat.mean()
        res["w_log_err"].append(float(np.mean(np.abs(np.log(wh) - np.log(wt)))))
    out = {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}
    out["area"] = {k: float(np.mean(v)) for k, v in area.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="pool_stats.npz")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--gamma", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(0)
    d, lam, L, A = load(a.stats)
    print(f"N={len(L)} images in calibration/test pool")

    print("[1/4] main comparison over", a.trials, "splits")
    main = main_experiment(d, L, A, a.alpha, a.trials, rng)
    print("[2/4] alpha sweep")
    alphas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
    sweep = alpha_sweep(L, d, alphas, max(a.trials // 5, 50), rng)
    print("[3/4] price vs n_k")
    ns = [10, 20, 40, 80, 160, 320]
    price = price_vs_nk(L, A, d, [0.05, 0.1, 0.2], ns, max(a.trials // 5, 50), rng)
    print("[4/4] covariate shift")
    shift = shift_experiment(L, A, d, a.alpha, a.gamma, max(a.trials // 5, 50), rng)

    # ---------- table
    rows = ["| Method | Mean FNR | Std | P(risk>α) | FNR small | FNR medium | FNR large | Area / true area |",
            "|---|---|---|---|---|---|---|---|"]
    for m, r in main.items():
        rows.append(f"| {m} | {r['risk_mean']:.4f} | {r['risk_std']:.4f} | {r['violation_rate']:.3f} | "
                    f"{r['risk_small']:.4f} | {r['risk_medium']:.4f} | {r['risk_large']:.4f} | {r['area_inflation']:.3f} |")
    rows += ["", "Grouped by PREDICTED lesion size (the groups Mondrian CRC uses):", "",
             "| Method | FNR pred-small | FNR pred-medium | FNR pred-large | Area pred-small | Area pred-medium | Area pred-large |",
             "|---|---|---|---|---|---|---|"]
    for m, r in main.items():
        rows.append(f"| {m} | " + " | ".join(f"{v:.4f}" for v in r["pred_risk"]) + " | " + " | ".join(f"{v:.3f}" for v in r["pred_area"]) + " |")
    rows += ["", f"Covariate shift (gamma={a.gamma}, alpha={a.alpha}):", "", "| Method | Mean FNR on new site | Std | Area / true area |", "|---|---|---|---|"]
    for k in [k for k in shift if k not in ("w_log_err", "area")]:
        mu, sd = shift[k]
        if True:
            rows.append(f"| {k} | {mu:.4f} | {sd:.4f} | {shift['area'][k]:.3f} |")
    rows.append(f"\nMean |log w_hat - log w| on calibration set: {shift['w_log_err'][0]:.3f}")
    open("results/table_main.md", "w").write("\n".join(rows))
    print("\n".join(rows))

    # ---------- figures
    plt.figure(figsize=(4.5, 3.5))
    plt.plot(alphas, alphas, "k--", label="target α")
    plt.plot(alphas, sweep["crc"], "o-", label="CRC – all lesions")
    plt.plot(alphas, sweep["crc_small"], "s-", label="CRC – small lesions")
    plt.plot(alphas, sweep["mondrian_small"], "^-", label="Mondrian CRC – small lesions")
    plt.xlabel("α"); plt.ylabel("empirical missed-lesion fraction"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig("results/fig_risk_vs_alpha.png", dpi=200); plt.close()

    plt.figure(figsize=(5.5, 3.5))
    ms = list(main); x = np.arange(3); wdt = 0.8 / len(ms)
    for i, m in enumerate(ms):
        plt.bar(x + i * wdt, [main[m]["risk_small"], main[m]["risk_medium"], main[m]["risk_large"]], wdt, label=m)
    plt.axhline(a.alpha, color="k", ls="--"); plt.xticks(x + 0.4 - wdt / 2, SIZE_NAMES)
    plt.ylabel("mean FNR"); plt.xlabel("true lesion size tertile"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig("results/fig_risk_per_size.png", dpi=200); plt.close()

    plt.figure(figsize=(5.5, 3.5))
    for i, m in enumerate(ms):
        plt.bar(x + i * wdt, main[m]["pred_risk"], wdt, label=m)
    plt.axhline(a.alpha, color="k", ls="--"); plt.xticks(x + 0.4 - wdt / 2, SIZE_NAMES)
    plt.ylabel("mean FNR"); plt.xlabel("predicted lesion size group"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig("results/fig_risk_per_pred_size.png", dpi=200); plt.close()

    plt.figure(figsize=(4.5, 3.5))
    for al, r in price.items():
        plt.plot(ns, r["inflation"], "o-", label=f"α={al}")
    plt.xscale("log"); plt.xlabel("calibration points in stratum $n_k$"); plt.ylabel("predicted area / true area")
    plt.legend(); plt.tight_layout(); plt.savefig("results/fig_price_vs_nk.png", dpi=200); plt.close()

    plt.figure(figsize=(4.5, 3.5))
    plt.hist(main["CRC (marginal)"]["all_risks"], bins=40, alpha=0.7, label="CRC")
    plt.hist(main["Mondrian CRC (ours)"]["all_risks"], bins=40, alpha=0.7, label="Mondrian CRC")
    plt.axvline(a.alpha, color="k", ls="--"); plt.xlabel(f"test FNR over {a.trials} splits"); plt.legend()
    plt.tight_layout(); plt.savefig("results/fig_risk_hist.png", dpi=200); plt.close()

    plt.figure(figsize=(4.5, 3.5))
    ks = [k for k in shift if k not in ("w_log_err", "area")]
    plt.bar(range(len(ks)), [shift[k][0] for k in ks], yerr=[shift[k][1] for k in ks])
    plt.axhline(a.alpha, color="k", ls="--"); plt.xticks(range(len(ks)), ["unweighted", "oracle w", "estimated w"])
    plt.ylabel("FNR at new site"); plt.tight_layout(); plt.savefig("results/fig_shift.png", dpi=200); plt.close()

    for m in main:
        main[m].pop("all_risks")
    json.dump({"main": main, "alpha_sweep": {"alphas": alphas, **sweep}, "price_vs_nk": {"ns": ns, **price},
               "shift": shift}, open("results/results.json", "w"), indent=2)
    print("\nAll results in results/")


if __name__ == "__main__":
    main()