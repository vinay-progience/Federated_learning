"""End-of-run report: what the study team can see after a run, explained line by line. Printed automatically by run_private_job.py
(sim, poc and prod) after the logs; can also be run on a saved result folder.

It uses ONLY what a real federation gives the study team: the final model (weights.npy) and the reports the server received in the last
round (models/server_received_last_round.npz, written by early_stop_lr.py): the hospitals' gradient and Hessian, averaged, with any
privacy noise already in them. No patient data and no single hospital's report is used.
Standard errors come from that received Hessian: added up over the hospitals, minus the public ridge, then inverted. For a private run an
approximate extra error from the privacy noise is added, so the intervals cover both kinds of uncertainty.

usage: python results_report.py <result folder> [--noise 3] [--ridge 3] [--delta 1e-5] [--age_center 2.5] [--age_half 3]
       (result folder: /tmp/nvflare/simulation/<job name>  or the "result location" a PoC/prod run prints)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "tools")]  # tools/grading.py is used by section F
from causal import columns  # noqa: E402
from dp_report import privacy_spent, sensitivity  # noqa: E402

NAMES = ("intercept",) + columns("interaction")
LINE = "=" * 118


def _find(folder: Path, name: str):
    hits = sorted(folder.rglob(f"models/{name}")) or sorted(folder.rglob(name))  # a run's results, or a saved copy (runs/...)
    return hits[0] if hits else None


def report(folder, noise=3.0, ridge=3.0, delta=1e-5, age_center=2.5, age_half=3.0, data_root=None) -> None:
    """data_root: the folder with the hospitals' site-N.duckdb files; when given (sim and PoC only), section F is added."""
    folder = Path(folder)
    w_file, r_file = _find(folder, "weights.npy"), _find(folder, "server_received_last_round.npz")
    print(f"\n{LINE}\nRESULTS  (what the study team can see: the final model and the reports the server received; no patient data)\n{LINE}")
    if w_file is None:
        print(f"  no weights.npy under {folder}")
        return
    theta = np.load(w_file).astype(float).ravel()
    print(f"  final model: {w_file}")
    received = np.load(r_file) if r_file else None
    if received is None:
        print("  (no server_received_last_round.npz: this run was made before the server saved its received reports;"
              " only the model numbers can be shown)")

    # --- A. how training went
    print("\nA. TRAINING")
    if received is not None:
        rounds, n = int(received["rounds_run"]), int(received["n_hospitals"])
        how = "stopped early (the numbers had settled)" if bool(received["stopped_early"]) else "used every allowed round"
        print(f"  {rounds} of at most {int(received['max_rounds'])} rounds; {how}; {n} hospitals reported in the last round")
        avg = int(received["averaged_over"])
        print(f"  saved model = {'average of the last ' + str(avg) + ' rounds' if avg > 1 else 'the last round'}")
        if noise > 0:
            print(f"  privacy: noise multiplier {noise}; cost per hospital epsilon = {privacy_spent(rounds, noise, delta):.2f} (delta {delta})")
        else:
            print("  privacy: NO noise (baseline run): the reports were exact")

    # --- B. the model numbers with standard errors (raw age scale, so they read like the planted truth)
    # the hospitals measured age from a public centre; convert back: intercept -= b_age*c, celecoxib -= b_cel_x_age*c (delta method for errors)
    a = np.eye(len(NAMES))
    a[NAMES.index("intercept"), NAMES.index("age_decades")] = -age_center
    a[NAMES.index("celecoxib"), NAMES.index("celecoxib_x_age_decades")] = -age_center
    raw = a @ theta
    cov = None
    if received is not None:
        g, h, n = received["gradient"].ravel(), received["hessian"], int(received["n_hospitals"])
        pull = np.full(len(NAMES), ridge)
        pull[0] = 0.0
        h_data = n * h - n * np.diag(pull)  # added up over hospitals, minus the public ridge each hospital added
        try:
            cov = a @ np.linalg.inv(h_data) @ a.T
        except np.linalg.LinAlgError:
            cov = a @ np.linalg.pinv(h_data) @ a.T
            print("  (the received Hessian could not be inverted exactly; a pseudo-inverse was used)")
    se = np.sqrt(np.clip(np.diag(cov), 0, None)) if cov is not None else np.full(len(NAMES), np.nan)
    # The SE above is the usual sampling uncertainty only. With privacy noise the numbers carry extra, random error. Approximation:
    # the noise in the averaged gradient (sd s) moves the numbers by about H_avg^-1 x noise each round; the server's damped step (0.8)
    # and the averaging of the last k rounds shrink that by `shrink`. Checked against five repeated container runs (median ratio
    # observed/one-step 0.61, this factor 0.56); it ignores the noise in the Hessian and tends to overstate it for rare inputs.
    cov_noise = np.zeros((len(NAMES), len(NAMES)))
    if received is not None and noise > 0:
        s = noise * sensitivity(len(NAMES) - 1 - 2, 2, age_half) / np.sqrt(int(received["n_hospitals"]))
        rho, k = 0.2, int(received["averaged_over"])  # rho = 1 - damping: how much of each round's noise is still in the next round
        lags = sum((k - j) * rho ** j for j in range(1, k))
        shrink = (0.8 ** 2 / (1 - rho ** 2)) * (k + 2 * lags) / k ** 2
        hi_inv = np.linalg.pinv(received["hessian"])
        cov_noise = shrink * s ** 2 * a @ hi_inv @ hi_inv.T @ a.T
    se_noise = np.sqrt(np.clip(np.diag(cov_noise), 0, None))
    se_total = np.sqrt(se ** 2 + se_noise ** 2)
    if cov is not None:
        cov_total = cov + cov_noise

    print("\nB. THE MODEL'S 16 NUMBERS  (log-odds; odds ratio = e^number; 95% interval = number +/- 1.96 x total SE)")
    print("  SE sampling = uncertainty from having only these patients.  SE privacy = extra uncertainty from the privacy noise (approximate).")
    print(f"  {'term':<28}{'number':>9}{'SE sampling':>13}{'SE privacy':>12}{'95% interval':>20}{'odds ratio':>12}{'OR 95% interval':>18}")
    for i, name in enumerate(NAMES):
        lo, hi = raw[i] - 1.96 * se_total[i], raw[i] + 1.96 * se_total[i]
        ok = np.isfinite(se_total[i])
        ci = f"{lo:+.3f} to {hi:+.3f}" if ok else "-"
        or_ci = f"{np.exp(lo):.2f} to {np.exp(hi):.2f}" if ok and name != "intercept" else "-"
        orr = "-" if name == "intercept" else f"{np.exp(raw[i]):.2f}"
        pn = f"{se_noise[i]:.3f}" if noise > 0 and received is not None else "-"
        print(f"  {name:<28}{raw[i]:>+9.3f}{se[i]:>13.3f}{pn:>12}{ci:>20}{orr:>12}{or_ci:>18}")
    print("  An interval that includes 0 (odds ratio interval including 1) means the data cannot tell that term from no effect.")
    if noise > 0 and received is not None:
        print(f"  Privacy cost per number: SE privacy / SE sampling ranges from {np.nanmin(se_noise / se):.1f} to {np.nanmax(se_noise / se):.1f} here;"
              " numbers that few patients inform (rare conditions, drug x condition terms) lose the most.")

    # --- C. the headline answer
    c, u = NAMES.index("celecoxib"), NAMES.index("celecoxib_x_peptic_ulcer")
    print("\nC. HEADLINE: celecoxib vs diclofenac, odds ratio of a GI bleed (below 1 = fewer bleeds on celecoxib)")
    for label, est, var in (("no prior ulcer", raw[c], cov_total[c, c] if cov is not None else np.nan),
                            ("prior ulcer", raw[c] + raw[u], cov_total[c, c] + cov_total[u, u] + 2 * cov_total[c, u] if cov is not None else np.nan)):
        s = np.sqrt(var) if np.isfinite(var) else np.nan
        ci = f"(95% interval {np.exp(est - 1.96 * s):.2f} to {np.exp(est + 1.96 * s):.2f})" if np.isfinite(s) else ""
        print(f"  {label:<16} {np.exp(est):.2f} {ci}")

    if received is None:
        print(LINE)
        return
    # --- D. gradient received in the last round
    g = received["gradient"].ravel()
    noise_avg = noise * sensitivity(len(NAMES) - 1 - 2, 2, age_half) / np.sqrt(int(received["n_hospitals"])) if noise > 0 else 0.0
    print("\nD. GRADIENT THE SERVER RECEIVED IN THE LAST ROUND  (average of the hospitals' reports, ridge pull included; working age scale)")
    print("  It says which way each number still wanted to move. Near 0 everywhere = the model has settled.")
    if noise > 0:
        print(f"  With noise, each received number carries random noise of about {noise_avg:.1f} (noise per hospital / sqrt(hospitals)),"
              " so values of that size are noise, not signal.")
    for i in range(0, len(NAMES), 4):
        print("  " + "".join(f"{NAMES[j][:22]:<23}{g[j]:>+10.2f}   " for j in range(i, min(i + 4, len(NAMES)))))
    print(f"  overall size (length of the gradient): {np.linalg.norm(g):,.2f}")

    # --- E. Hessian received in the last round
    h = received["hessian"]
    print("\nE. HESSIAN THE SERVER RECEIVED IN THE LAST ROUND  (average of the hospitals' reports, ridge included; working age scale)")
    print("  It says how sharply the fit curves for each number: LARGE = many patients inform that number = SMALL standard error.")
    print("  Diagonal (one value per number) and the standard error it implies:")
    for i in range(0, len(NAMES), 4):
        print("  " + "".join(f"{NAMES[j][:22]:<23}{h[j, j]:>9.1f} (SE {se[j]:.3f})  " for j in range(i, min(i + 4, len(NAMES)))))
    csv = r_file.with_name("hessian_last_round.csv")
    try:
        np.savetxt(csv, h, delimiter=",", fmt="%.4f", header=",".join(NAMES), comments="")
        print(f"  full 16 x 16 Hessian saved to {csv}")
    except OSError:
        pass
    print("  Full matrix (rounded; rows and columns in the order of section B; off-diagonal = how much two inputs overlap in the patients):")
    print("      " + "".join(f"{j:>7}" for j in range(len(NAMES))))
    for i in range(len(NAMES)):
        print(f"  {i:>3} " + "".join(f"{h[i, j]:>7.0f}" for j in range(len(NAMES))) + f"   {NAMES[i]}")
    if data_root:
        demo_checks(raw, se_total, Path(data_root))
    print(LINE)


def demo_checks(raw, se_total, root: Path) -> None:
    """Section F: checks that need the patients themselves. Possible only in sim and PoC mode, where all three hospitals' files are on
    this machine; a real federation cannot run them (each hospital would have to compute its own and send back only the scores)."""
    import json

    from grading import exact_fit, load_sites, predict
    from sklearn.metrics import roc_auc_score

    if not any(root.glob("site-*.duckdb")):
        return
    print("\nF. VALIDATION AGAINST THE KNOWN ANSWER  (uses all three hospitals' patients together, which only a test setup with synthetic data"
          " allows; a real federation cannot do this)")
    xs, ys = load_sites(root)
    truth_file = root / "truth.json"
    truth = json.loads(truth_file.read_text())["bleed"] if truth_file.exists() else {}
    planted = np.array([truth.get(n, 0.0) for n in NAMES]) if truth else None
    print("  1. Does the one shared model work at each hospital?  (AUC: 0.5 = coin flip, 1 = perfect; predicted rate should match the real rate)")
    print(f"  {'hospital':<18}{'patients':>9}{'real bleed rate':>17}{'predicted rate':>16}{'AUC':>7}" + (f"{'best possible AUC':>19}" if truth else ""))
    for k, (xk, yk) in enumerate(zip(xs, ys)):
        y = yk.ravel()
        row = f"  site-{k + 1} ({('young', 'middle', 'old')[k]:<6}){len(y):>9,}{100 * y.mean():>16.1f}%{100 * predict(raw, xk).mean():>15.1f}%"
        row += f"{roc_auc_score(y, predict(raw, xk)):>7.3f}"
        if truth:
            row += f"{roc_auc_score(y, predict(planted, xk)):>19.3f}"
        print(row)
    exact, se_exact = exact_fit(np.vstack(xs), np.vstack(ys))
    live = se_exact > 0
    err = np.abs(raw - exact)[live] / se_exact[live]
    inside_exact = int(np.sum(np.abs(raw - exact)[live] <= 1.96 * se_total[live]))
    print("  2. Compared with the exact answer (all patients pooled in one place: possible only here)")
    print(f"     typical error {np.median(err):.2f} SE; {int((err > 2).sum())} of {int(live.sum())} numbers off by more than 2 SE; "
          f"the exact value is inside this run's 95% interval for {inside_exact} of {int(live.sum())} numbers")
    if truth:
        inside_truth = int(np.sum(np.abs(raw - planted)[live] <= 1.96 * se_total[live]))
        print(f"  3. Compared with the planted truth (the effects chosen when the synthetic patients were made)")
        print(f"     the true value is inside this run's 95% interval for {inside_truth} of {int(live.sum())} numbers (about 15 of 16 expected)")
        c, u = NAMES.index("celecoxib"), NAMES.index("celecoxib_x_peptic_ulcer")
        print(f"     headline odds ratio  no prior ulcer: truth {np.exp(planted[c]):.2f}, exact {np.exp(exact[c]):.2f}, this run {np.exp(raw[c]):.2f}"
              f"  |  prior ulcer: truth {np.exp(planted[c] + planted[u]):.2f}, exact {np.exp(exact[c] + exact[u]):.2f}, this run {np.exp(raw[c] + raw[u]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--noise", type=float, default=3.0, help="the run's noise multiplier (0 for a plain run)")
    ap.add_argument("--ridge", type=float, default=3.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--age_center", type=float, default=2.5)
    ap.add_argument("--age_half", type=float, default=3.0)
    ap.add_argument("--data_root", help="the hospitals' data folder (e.g. ~/hospital-fl/data/omop_age_split): adds the validation against the known answer (section F)")
    a = ap.parse_args()
    report(a.folder, a.noise, a.ridge, a.delta, a.age_center, a.age_half, a.data_root)
