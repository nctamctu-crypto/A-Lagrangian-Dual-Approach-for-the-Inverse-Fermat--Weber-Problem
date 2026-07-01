"""
DSA benchmark for large spatial dimensions.

Runs only DSA for dimensions d = 2, 3, ..., 10 and
n = 1000, 2500, 5000, 10000, 18000, 30000, 50000
with shift = 25%.

Outputs:
  outputs_dsa_shift25_pretty/dsa_shift25_times.csv
  outputs_dsa_shift25_pretty/dsa_shift25_times.txt
  outputs_dsa_shift25_pretty/dsa_shift25_time_plot_pretty.png
  outputs_dsa_shift25_pretty/dsa_shift25_time_plot_pretty.pdf

Additional combined lambda norm plot:
  outputs_dsa_shift25_pretty/lambda_norm_combined_n50000.png
  outputs_dsa_shift25_pretty/lambda_norm_combined_n50000.pdf

The plotted time is the median over REPEATS runs.
Default norm: Change P_NORM below if needed.
"""

import os
import time
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

LAM = 314227

# ===================== USER SETTINGS =====================
DIMENSIONS = list(range(2, 11))   # d = 2, 3, ..., 10

NS = [1000, 2500, 5000, 10000, 18000, 30000, 50000]

SHIFT_FRAC = 0.25
P_NORM = 1

OUT_DIR = "outputs_dsa_shift25_pretty"
REPEATS = 5

# Chỉ lưu lambda history cho n lớn nhất
LAMBDA_PLOT_N = max(NS)
# ==========================================================

# Cần đủ seed cho 10 chiều
COORD_SEEDS = [
    105673,
    123461,
    234787,
    345893,
    456731,
    567371,
    678533,
    789221,
    891233,
    902317,
]

W0_SEED = 329453
CP_SEED = 444939
CM_SEED = 526987


def rng_seq(r1, n):
    vals = []
    r = int(r1)

    for _ in range(n):
        vals.append(r / 1e6)
        r = (LAM * r) % 1_000_000

    return vals


def make_inst(n, dim):
    """Generate n points in R^dim."""

    if dim > len(COORD_SEEDS):
        raise ValueError(f"Need more coordinate seeds for dim={dim}.")

    coords = [
        [v * 100 for v in rng_seq(COORD_SEEDS[j], n)]
        for j in range(dim)
    ]

    A = np.array(coords, dtype=float).T

    w0 = np.array([1 + v for v in rng_seq(W0_SEED, n)], dtype=float)
    cp = np.array([1 + v for v in rng_seq(CP_SEED, n)], dtype=float)
    cm = np.array([1 + v for v in rng_seq(CM_SEED, n)], dtype=float)

    up = np.full(n, 10.0, dtype=float)
    um = w0.copy()

    return A, w0, cp, cm, up, um


def dist_vec(x, A, p):
    diff = A - x[None, :]

    if p == np.inf:
        return np.max(np.abs(diff), axis=1)

    return np.sum(np.abs(diff) ** p, axis=1) ** (1.0 / p)


def char_dir(xbar, A, p):
    diff = A - xbar[None, :]
    dist = dist_vec(xbar, A, p)[:, None]

    if p == 1:
        V = np.sign(diff)
    else:
        ds = np.where(dist > 1e-14, dist, 1.0)
        V = np.sign(diff) * np.abs(diff) ** (p - 1) / ds ** (p - 1)

    V[dist[:, 0] < 1e-14] = 0.0

    return V


def weiszfeld(A, w, p, nit=60, tol=1e-8):
    """
    Fast approximate Fermat-Weber point used only to define the shifted target.
    """

    x = (A * w[:, None]).sum(axis=0) / w.sum()

    for _ in range(nit):
        ds = np.maximum(dist_vec(x, A, p), 1e-10)

        if p >= 2:
            iw = w / ds
        else:
            iw = w / ds ** (2 - p)

        xn = (iw[:, None] * A).sum(axis=0) / iw.sum()

        if np.linalg.norm(xn - x) < tol:
            return xn

        x = xn

    return x


def get_target(A, w0, p, shift_frac):
    x_opt = weiszfeld(A, w0, p)

    direction = A.mean(axis=0) - x_opt
    nd = np.linalg.norm(direction)

    if nd > 1e-10:
        direction = direction / nd
    else:
        direction = np.zeros(A.shape[1], dtype=float)
        direction[0] = 1.0

    bbox = np.linalg.norm(A.max(axis=0) - A.min(axis=0))
    xbar = x_opt + shift_frac * bbox * direction

    return np.clip(xbar, A.min(axis=0), A.max(axis=0))


def dsa(V, bp, cp, cm, up, um, save_history=False):
    """
    Maximize g(lambda) in R^d via L-BFGS-B.

    If save_history=True, the function stores lambda at each main L-BFGS-B
    iteration using callback.
    """

    t0 = time.perf_counter()
    evals = [0]
    lam_history = []

    def neg_g_and_grad(lam):
        evals[0] += 1

        Vl = V @ lam

        rp = cp - Vl
        rm = cm + Vl

        g = float(
            lam @ bp
            - up @ np.maximum(-rp, 0.0)
            - um @ np.maximum(-rm, 0.0)
        )

        ps = np.where(rp < 0, up, 0.0)
        qs = np.where(rm < 0, um, 0.0)

        grad = bp - V.T @ (ps - qs)

        return -g, -grad.astype(float)

    def callback(lam):
        if save_history:
            lam_history.append(lam.copy())

    res = minimize(
        neg_g_and_grad,
        np.zeros(V.shape[1]),
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={
            "maxiter": 800,
            "ftol": 1e-12,
            "gtol": 1e-8,
            "maxls": 50,
        },
    )

    elapsed = time.perf_counter() - t0

    return {
        "C_DSA": float(-res.fun),
        "evals": int(evals[0]),
        "time": float(elapsed),
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "lambda_star": res.x.copy(),
        "lambda_history": np.array(lam_history, dtype=float),
    }


def median_dsa(V, bp, cp, cm, up, um, repeats=REPEATS):
    results = [
        dsa(V, bp, cp, cm, up, um, save_history=False)
        for _ in range(repeats)
    ]

    times = np.array([r["time"] for r in results], dtype=float)
    k = int(np.argsort(times)[len(times) // 2])

    chosen = dict(results[k])
    chosen["time_median"] = float(np.median(times))
    chosen["time_min"] = float(np.min(times))
    chosen["time_max"] = float(np.max(times))
    chosen["all_success"] = all(r["success"] for r in results)

    return chosen


def draw_pretty_plot(rows, out_dir):
    """
    Draw DSA run time for d = 2, ..., 10.
    """

    fig_path = os.path.join(out_dir, "dsa_shift25_time_plot_pretty.png")
    fig_pdf_path = os.path.join(out_dir, "dsa_shift25_time_plot_pretty.pdf")

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
    linestyles = ["-", "--", "-.", ":"]

    for idx, dim in enumerate(DIMENSIONS):
        sub = [r for r in rows if r["d"] == dim and r["n"] >= 1000]
        sub = sorted(sub, key=lambda r: r["n"])

        xs = [r["n"] for r in sub]
        ys = [r["time_seconds"] for r in sub]

        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=2.0,
            markersize=6,
            label=rf"$d={dim}$",
        )

    ax.set_xscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels([f"{n:,}" for n in NS])

    ax.set_yscale("log")

    ax.set_xlabel(r"$n$", fontsize=12)
    ax.set_ylabel("Run time (s)", fontsize=12)

    ax.set_title(
        rf"Algorithm 1 run time for $d=2,\ldots,10$ "
        rf"with shift = {int(SHIFT_FRAC * 100)}% and $\ell_{P_NORM}$",
        fontsize=13,
        pad=12,
    )

    ax.grid(True, which="major", linestyle="--", linewidth=0.7, alpha=0.45)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, alpha=0.25)

    ax.legend(frameon=True, fontsize=9, loc="best", ncol=2)
    ax.margins(x=0.06, y=0.12)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=450, bbox_inches="tight")
    fig.savefig(fig_pdf_path, bbox_inches="tight")
    plt.close(fig)

    return fig_path, fig_pdf_path


def draw_lambda_norm_combined_plot(lambda_histories, n, out_dir):
    """
    Draw one combined plot of ||lambda||_2 for d = 2, 3, ..., 10.

    lambda_histories is a dictionary:
        lambda_histories[dim] = lambda_history
    """

    fig_path = os.path.join(out_dir, f"lambda_norm_combined_n{n}.png")
    fig_pdf_path = os.path.join(out_dir, f"lambda_norm_combined_n{n}.pdf")

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
    linestyles = ["-", "--", "-.", ":"]

    for idx, dim in enumerate(DIMENSIONS):
        if dim not in lambda_histories:
            continue

        lambda_history = lambda_histories[dim]

        if lambda_history is None or len(lambda_history) == 0:
            continue

        iterations = np.arange(1, len(lambda_history) + 1)
        lambda_norm = np.linalg.norm(lambda_history, axis=1)

        ax.plot(
            iterations,
            lambda_norm,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=1.5,
            markersize=2.5,
            label=rf"$d={dim}$",
        )

    ax.set_xlabel("Iterations", fontsize=12)
    ax.set_ylabel(r"$\|\lambda\|_2$", fontsize=12)

    ax.set_title(
        rf"Evolution of $\|\lambda\|_2$ for $d=2,\ldots,10$, "
        rf"$n={n}$, shift = {int(SHIFT_FRAC * 100)}%, $\ell_{P_NORM}$",
        fontsize=13,
        pad=12,
    )

    ax.grid(True, which="major", linestyle="--", linewidth=0.3, alpha=0.45)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.25)

    ax.legend(frameon=True, fontsize=9, loc="best", ncol=2)
    ax.margins(x=0.04, y=0.12)


    ax.set_yscale("log")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=450, bbox_inches="tight")
    fig.savefig(fig_pdf_path, bbox_inches="tight")
    plt.close(fig)

    return fig_path, fig_pdf_path


def run_benchmark():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    rows = []

    # Lưu lambda history của d = 2, 3, ..., 10 tại n = max(NS)
    lambda_norm_histories = {}

    for dim in DIMENSIONS:
        print(
            rf"\nDimension d={dim}, shift={int(SHIFT_FRAC * 100)}%, "
            rf"ell_{P_NORM}-norm"
        )
        print("       n        C_DSA    evals    time(s)   success")
        print("------------------------------------------------------")

        for n in NS:
            A, w0, cp, cm, up, um = make_inst(n, dim)

            xbar = get_target(A, w0, P_NORM, SHIFT_FRAC)
            V = char_dir(xbar, A, P_NORM)

            bp = -(V.T @ w0)

            result = median_dsa(V, bp, cp, cm, up, um)

            row = {
                "d": dim,
                "n": n,
                "shift_percent": int(SHIFT_FRAC * 100),
                "p_norm": P_NORM,
                "C_DSA": result["C_DSA"],
                "evals": result["evals"],
                "time_seconds": result["time_median"],
                "time_min": result["time_min"],
                "time_max": result["time_max"],
                "success": result["success"],
                "all_success": result["all_success"],
                "status": result["status"],
                "message": result["message"],
            }

            rows.append(row)

            print(
                f"{n:8d}  {result['C_DSA']:12.4f}  {result['evals']:7d}"
                f"  {result['time_median']:9.5f}   {result['all_success']}"
            )

            # Chỉ chạy thêm một lần có lưu lambda cho n lớn nhất
            if n == LAMBDA_PLOT_N:
                lambda_result = dsa(
                    V,
                    bp,
                    cp,
                    cm,
                    up,
                    um,
                    save_history=True,
                )

                lambda_norm_histories[dim] = lambda_result["lambda_history"]

    csv_path = os.path.join(out_dir, "dsa_shift25_times.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    txt_path = os.path.join(out_dir, "dsa_shift25_times.txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(
            f"DSA benchmark, shift={int(SHIFT_FRAC * 100)}%, "
            f"ell_{P_NORM}-norm, median of {REPEATS} repeats\n"
        )
        f.write(
            "d,n,C_DSA,evals,time_seconds,time_min,time_max,"
            "success,status,message\n"
        )

        for r in rows:
            f.write(
                f"{r['d']},{r['n']},{r['C_DSA']:.8f},{r['evals']},"
                f"{r['time_seconds']:.8f},{r['time_min']:.8f},"
                f"{r['time_max']:.8f},{r['success']},"
                f"{r['status']},{r['message']}\n"
            )

    fig_path, fig_pdf_path = draw_pretty_plot(rows, out_dir)

    lambda_norm_png, lambda_norm_pdf = draw_lambda_norm_combined_plot(
        lambda_norm_histories,
        LAMBDA_PLOT_N,
        out_dir,
    )

    print("\nSaved files:")
    print(csv_path)
    print(txt_path)
    print(fig_path)
    print(fig_pdf_path)

    print("\nSaved combined lambda norm plot:")
    print(lambda_norm_png)
    print(lambda_norm_pdf)

    return (
        rows,
        csv_path,
        txt_path,
        fig_path,
        fig_pdf_path,
        lambda_norm_png,
        lambda_norm_pdf,
    )


if __name__ == "__main__":
    run_benchmark()