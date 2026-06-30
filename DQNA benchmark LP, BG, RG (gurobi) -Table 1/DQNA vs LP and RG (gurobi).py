"""
Church-Drezner-Tamir benchmark: Gurobi LP referee vs Gurobi RG vs DSA.

This version replaces every scipy.optimize.linprog call by gurobipy.Model.

DSA: maximise g(lambda) in the d-dimensional dual space via L-BFGS-B.
     - NO LP call inside DSA.
     - NO g* required.
     - g(lambda) = lambda'bp - sum_i u+_i[c+_i - lambda'v_i]^-
                             - sum_i u-_i[c-_i + lambda'v_i]^-
     - Each function/gradient evaluation costs O(nd).
     - C*_DSA = g(lambda*) reported; GapC vs Gurobi LP referee.
"""

import os
import time
import numpy as np
from scipy.optimize import minimize

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError as exc:
    raise ImportError(
        "This script needs gurobipy. Install it and make sure your Gurobi license is active. "
        "For example: python -m pip install gurobipy"
    ) from exc

LAM = 314227


def rng_seq(r1, n):
    vals = []
    r = int(r1)
    for _ in range(n):
        vals.append(r / 1e6)
        r = (LAM * r) % 1_000_000
    return vals


def make_inst(n):
    A = np.array(
        list(
            zip(
                [v * 100 for v in rng_seq(105673, n)],
                [v * 100 for v in rng_seq(123461, n)],
            )
        )
    )
    w0 = np.array([1 + v for v in rng_seq(329453, n)])
    cp = np.array([1 + v for v in rng_seq(444939, n)])
    cm = np.array([1 + v for v in rng_seq(526987, n)])
    return A, w0, cp, cm, np.full(n, 10.0), w0.copy()


def dist_vec(x, A, p):
    diff = A - x[None, :]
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


def weiszfeld(A, w, p, nit=3000, tol=1e-12):
    x = (A * w[:, None]).sum(0) / w.sum()
    for _ in range(nit):
        ds = np.maximum(dist_vec(x, A, p), 1e-10)
        iw = w / ds if p >= 2 else w / ds ** (2 - p)
        xn = (iw[:, None] * A).sum(0) / iw.sum()
        if np.linalg.norm(xn - x) < tol:
            return xn
        x = xn
    return x


def _set_common_gurobi_params(model, method=1):
    """Silent deterministic LP solve settings."""
    model.Params.OutputFlag = 0
    model.Params.Method = method          # 1 = dual simplex, close to HiGHS dual-simplex referee
    model.Params.FeasibilityTol = 1e-9    # Gurobi minimum is 1e-9
    model.Params.OptimalityTol = 1e-9
    model.Params.Threads = 1              # easier timing comparison; change if desired


def lp_ref_gurobi(V, bp, cp, cm, up, um):
    """
    Gurobi LP referee:
        min  cp^T p + cm^T q
        s.t. V^T p - V^T q = bp,
             0 <= p <= up, 0 <= q <= um.
    """
    t0 = time.perf_counter()
    n, d = V.shape

    model = gp.Model("lp_ref_gurobi")
    _set_common_gurobi_params(model, method=1)

    pvar = model.addMVar(n, lb=0.0, ub=up, name="p")
    qvar = model.addMVar(n, lb=0.0, ub=um, name="q")

    model.setObjective(cp @ pvar + cm @ qvar, GRB.MINIMIZE)

    # d is small here, so explicit constraints are robust and readable.
    for j in range(d):
        model.addConstr(
            gp.quicksum(float(V[i, j]) * (pvar[i] - qvar[i]) for i in range(n))
            == float(bp[j]),
            name=f"balance_{j}",
        )

    model.optimize()
    cpu = time.perf_counter() - t0

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(
            f"Gurobi LP referee did not solve to optimality. status={model.Status}"
        )

    return float(model.ObjVal), cpu


def dsa(V, bp, cp, cm, up, um):
    """DSA: maximise g(lambda) via L-BFGS-B. No LP, no g* needed."""
    t0 = time.perf_counter()
    evals = [0]

    def neg_g_and_grad(lam):
        evals[0] += 1
        Vl = V @ lam
        rp = cp - Vl
        rm = cm + Vl
        g = float(lam @ bp - up @ np.maximum(-rp, 0.0) - um @ np.maximum(-rm, 0.0))
        ps = np.where(rp < 0, up, 0.0)
        qs = np.where(rm < 0, um, 0.0)
        grad = bp - V.T @ (ps - qs)
        return -g, -grad.astype(float)

    res = minimize(
        neg_g_and_grad,
        np.zeros(V.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10},
    )
    return -res.fun, evals[0], time.perf_counter() - t0


def rg_fathali_gurobi(A, w0, cp, cm, up, um, xbar, p, max_iter=150, tol=1e-3):
    """
    Fathali row generation solved by Gurobi in every master LP:
        min  cp^T p + cm^T q
        s.t. row_r^T p - row_r^T q <= rhs_r, for generated rows r,
             0 <= p <= up, 0 <= q <= um.
    """
    t0 = time.perf_counter()
    n = len(A)
    wc = w0.copy()
    dx = dist_vec(xbar, A, p)
    rows_acc = []
    rhs_acc = []
    pc = np.zeros(n)
    qc = np.zeros(n)

    for k in range(max_iter):
        xk = weiszfeld(A, wc, p)
        dxk = dist_vec(xk, A, p)
        rows_acc.append(dx - dxk)
        rhs_acc.append(float(w0 @ (dxk - dx)))

        model = gp.Model(f"rg_master_{k + 1}")
        _set_common_gurobi_params(model, method=1)

        pvar = model.addMVar(n, lb=0.0, ub=up, name="p")
        qvar = model.addMVar(n, lb=0.0, ub=um, name="q")
        model.setObjective(cp @ pvar + cm @ qvar, GRB.MINIMIZE)

        for r, row in enumerate(rows_acc):
            model.addConstr(
                gp.quicksum(float(row[i]) * (pvar[i] - qvar[i]) for i in range(n))
                <= float(rhs_acc[r]),
                name=f"cut_{r + 1}",
            )

        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(
                f"Gurobi RG master LP did not solve to optimality at iteration {k + 1}. "
                f"status={model.Status}"
            )

        pc = np.asarray(pvar.X, dtype=float)
        qc = np.asarray(qvar.X, dtype=float)
        wn = w0 + pc - qc

        if np.linalg.norm(wn - wc) < tol:
            wc = wn
            break
        wc = wn

    return float(cp @ pc + cm @ qc), k + 1, time.perf_counter() - t0


def get_targets(A, w0, p):
    x_opt = weiszfeld(A, w0, p)
    d = A.mean(0) - x_opt
    nd = np.linalg.norm(d)
    dr = d / nd if nd > 1e-10 else np.array([1.0, 0.0])
    bbox = np.linalg.norm(A.max(0) - A.min(0))
    return [
        (np.clip(x_opt + f * bbox * dr, A.min(0), A.max(0)), f)
        for f in [0.08, 0.15, 0.25]
    ]


def gstr(val, ref):
    if abs(ref) < 1e-8:
        return "~0"
    return f"{abs(val - ref) / abs(ref) * 100:.4f}"


NS = [100, 200, 500, 1000]
PS = [1, 2, 3, 5, 8]
RG_MAX_N = max(NS)   # Run Row Generation with Gurobi for all n in NS
W = 210


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "church_dsa_lbfgs_gurobi_RG_all.txt")

    with open(out_path, "w", encoding="utf-8") as out:
        banner = (
            "=" * W
            + "\n"
            + "  Church-Drezner-Tamir (2022) Benchmark\n"
            + "  LP:  Gurobi dual-simplex equality LP referee.\n"
            + "  RG:  Fathali (2022) row generation, master LPs solved by Gurobi for all n in NS.\n"
            + "  DSA: maximise g(lam) in R^d via L-BFGS-B. NO LP inside. NO g* required.\n"
            + "       GapC% = |g(lam*) - C*_LP| / C*_LP * 100\n"
            + "=" * W
        )
        print(banner, file=out, flush=True)

        for p_val in PS:
            print(f"\n{'=' * W}", file=out)
            print(f"  ell_{p_val}-norm", file=out)
            print(f"{'=' * W}", file=out)
            hdr = (
                f"{'n':>6}  {'shift':>5}  {'C*_LP':>12}  {'cpu_LP':>8}"
                f"  {'C*_RG':>12}  {'t':>4}  {'cpu_RG':>8}  {'GapC_RG%':>9}"
                f"  {'C*_DSA':>12}  {'evals':>6}  {'cpu_DSA':>9}  {'GapC_DSA%':>10}"
                f"  {'Spd_LP':>7}  {'Spd_RG':>8}"
            )
            print(hdr, file=out)
            print("-" * W, file=out)

            for n in NS:
                A, w0, cp, cm, up, um = make_inst(n)
                do_rg = n <= RG_MAX_N
                targets = get_targets(A, w0, p_val)
                tot_lp = tot_rg = tot_dsa = 0.0

                for xbar, frac in targets:
                    lbl = f"{int(frac * 100)}%"
                    V = char_dir(xbar, A, p_val)
                    bp = -(V.T @ w0)

                    Clp, tlp = lp_ref_gurobi(V, bp, cp, cm, up, um)
                    tot_lp += tlp

                    gK, ev, tdsa = dsa(V, bp, cp, cm, up, um)
                    tot_dsa += tdsa
                    spd_lp = tlp / tdsa if tdsa > 1e-9 else 999.0

                    if do_rg:
                        Crg, t_rg, cpu_rg = rg_fathali_gurobi(
                            A, w0, cp, cm, up, um, xbar, p_val
                        )
                        tot_rg += cpu_rg
                        spd_rg = cpu_rg / tdsa if tdsa > 1e-9 else 999.0
                        s_rg = (
                            f"  {Crg:>12.4f}  {t_rg:>4d}  {cpu_rg:>8.4f}"
                            f"  {gstr(Crg, Clp):>9}"
                        )
                        s_rg_spd = f"  {spd_rg:>8.1f}x"
                    else:
                        s_rg = f"  {'---':>12}  {'':>4}  {'---':>8}  {'---':>9}"
                        s_rg_spd = f"  {'---':>9}"

                    print(
                        f"{n:>6}  {lbl:>5}  {Clp:>12.4f}  {tlp:>8.4f}"
                        f"{s_rg}"
                        f"  {gK:>12.4f}  {ev:>6d}  {tdsa:>9.5f}"
                        f"  {gstr(gK, Clp):>10}"
                        f"  {spd_lp:>7.1f}x{s_rg_spd}",
                        file=out,
                        flush=True,
                    )

                rg_tot = f"{tot_rg:>8.4f}" if do_rg else f"{'---':>8}"
                spd_lp_tot = tot_lp / tot_dsa if tot_dsa > 1e-9 else 999.0
                spd_rg_tot = f"{tot_rg / tot_dsa:.1f}x" if do_rg else "---"
                print(
                    f"{'':>6}  {'Total':>5}  {'':>12}  {tot_lp:>8.4f}"
                    f"  {'':>12}  {'':>4}  {rg_tot}  {'':>9}"
                    f"  {'':>12}  {'':>6}  {tot_dsa:>9.5f}  {'':>10}"
                    f"  {spd_lp_tot:>7.1f}x  {spd_rg_tot:>8}",
                    file=out,
                    flush=True,
                )
                if n != NS[-1]:
                    print(file=out)

        print("\nDone.", file=out, flush=True)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
