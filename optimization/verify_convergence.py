"""Numerical checks for the IRLS solver described in docs/VI3_thuat_toan_toi_uu.md.

Usage:
    python optimization/verify_convergence.py
    python optimization/verify_convergence.py --cases path/to/public_cases.json --mssv 2670383
    python optimization/verify_convergence.py --cases path/to/public_cases.json --all
    python optimization/verify_convergence.py --cases path/to/public_cases.json --params simulation/out/chosen_params.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from huber_laplacian_irls import (  # noqa: E402
    gradient,
    laplacian_from_edges,
    objective,
    solve_huber_laplacian,
)

ROUNDOFF = 1e-14
GRAD_TOL = 1e-8
MATCH_TOL = 1e-6
GAP_RTOL = 1e-10
UNIQUE_MARGIN = 1e-6
LAM_GRID = (0.1, 1.0, 10.0)
DELTA_GRID = (0.1, 0.5, 1.0, 2.0)


def assign_mssv_to_case(student_id: str, cases: dict) -> str:
    sid = str(student_id).strip()
    if sid in cases:
        return sid
    case_ids = sorted(cases, key=lambda c: (0, int(c)) if c.isdecimal() else (1, c))
    if sid.isdecimal():
        index = int(sid) % len(case_ids)
    else:
        index = int.from_bytes(hashlib.sha256(sid.encode("utf-8")).digest(), "big") % len(case_ids)
    return case_ids[index]


def accelerated_gradient(L, y, lam, delta, x0, tol, max_iter=200_000):
    step = 1.0 / (1.0 + lam * np.linalg.eigvalsh(L).max())
    x = z = x0.copy()
    t = 1.0
    for _ in range(max_iter):
        g = gradient(z, y, L, lam, delta)
        x_new = z - step * g
        if np.max(np.abs(gradient(x_new, y, L, lam, delta))) <= tol:
            return x_new
        if g @ (x_new - x) > 0:
            z, t = x_new, 1.0
        else:
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            z = x_new + ((t - 1.0) / t_new) * (x_new - x)
            t = t_new
        x = x_new
    return x


def active_set_polish(L, y, lam, delta, x, max_iter=50):
    """psi(x - y) + lam L x = 0 is piecewise linear: once the clipped residuals are known,
    the minimiser solves a single linear system."""
    for _ in range(max_iter):
        r = x - y
        inner = np.abs(r) <= delta
        if not inner.any():
            return None
        sign = np.sign(r) * ~inner
        x_new = np.linalg.solve(np.diag(inner.astype(float)) + lam * L, inner * y - delta * sign)
        r_new = x_new - y
        if np.array_equal(np.abs(r_new) <= delta, inner) and np.array_equal(np.sign(r_new) * ~inner, sign):
            return x_new
        x = x_new
    return None


def reference_solution(L, y, lam, delta):
    """Independent of IRLS: accelerated gradient with adaptive restart, then exact active-set polish."""
    x = accelerated_gradient(L, y, lam, delta, x0=y, tol=1e-6)
    x_exact = active_set_polish(L, y, lam, delta, x)
    if x_exact is not None and np.max(np.abs(gradient(x_exact, y, L, lam, delta))) <= 1e-9:
        return x_exact, "accelerated-gradient + active-set"
    return accelerated_gradient(L, y, lam, delta, x0=x, tol=1e-11), "accelerated-gradient"


def check(L, y, lam, delta):
    res = solve_huber_laplacian(L, y, lam, delta)
    J = np.asarray(res.objective)
    a = np.abs(res.x)
    magnitude = float(np.abs(J).max() + 0.5 * lam * a @ np.abs(L) @ a)
    increases = np.diff(J) > ROUNDOFF * magnitude
    x_tikhonov = np.linalg.solve(np.eye(y.size) + lam * L, y)
    first = solve_huber_laplacian(L, y, lam, delta, max_iter=1).x
    x_ref, ref_method = reference_solution(L, y, lam, delta)
    J_ref = objective(x_ref, y, L, lam, delta)
    return {
        "result": res,
        "monotone": not increases.any(),
        "grad_norm": res.grad_norm[-1],
        "first_step_is_tikhonov": float(np.max(np.abs(first - x_tikhonov))),
        "max_diff_vs_reference": float(np.max(np.abs(res.x - x_ref))),
        "reference": ref_method,
        "objective_gap": res.objective[-1] - J_ref,
        "gap_tol": GAP_RTOL * max(1.0, abs(J_ref)),
        "unique": bool(np.any(np.abs(res.x - y) < delta * (1.0 - UNIQUE_MARGIN))),
    }


def passed(report) -> bool:
    return (
        report["result"].converged
        and report["monotone"]
        and report["grad_norm"] <= GRAD_TOL
        and report["objective_gap"] <= report["gap_tol"]
        and (report["max_diff_vs_reference"] <= MATCH_TOL or not report["unique"])
        and report["first_step_is_tikhonov"] <= 1e-9
    )


def print_report(title, y, report):
    res = report["result"]
    print(f"== {title}")
    print(f"   converged={res.converged} ({res.stop_reason}) after {res.n_iter} iterations")
    print(f"   J: {res.objective[0]:.6f} -> {res.objective[-1]:.6f} | monotone={report['monotone']}")
    print(f"   ||grad J(x_hat)||_inf = {report['grad_norm']:.2e}")
    print(f"   max|x_irls - x_ref| = {report['max_diff_vs_reference']:.2e} (reference: {report['reference']})")
    print(f"   J(x_irls) - J(x_ref) = {report['objective_gap']:.2e}")
    print(f"   max|x^(1) - x_tikhonov| = {report['first_step_is_tikhonov']:.2e}")
    print(f"   unique minimiser certified: {report['unique']}")
    if y.size <= 8:
        print(f"   x_hat = {np.round(res.x, 6).tolist()}")
    print(f"   PASS={passed(report)}")
    return passed(report)


def readme_example() -> bool:
    y = np.array([20.0, 21.0, 50.0, 22.0, 19.0])
    edges = [(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 4, 1)]
    L = laplacian_from_edges(y.size, edges)
    report = check(L, y, lam=1.0, delta=2.0)
    ok = print_report("README example (lam=1, delta=2)", y, report)
    res = report["result"]
    print("   iteration log:")
    for k, (J, g) in enumerate(zip(res.objective, res.grad_norm)):
        print(f"     k={k:2d}  J={J:.10f}  ||grad||_inf={g:.3e}")
    return ok


def load_case(path: Path, case_id: str):
    db = json.loads(path.read_text(encoding="utf-8"))["cases"]
    case = db[case_id]
    y = np.asarray(case["y"], dtype=float)
    return laplacian_from_edges(y.size, case["edges"]), y


def single_case(path: Path, mssv: str, lam: float, delta: float, expected_case: str | None = None) -> bool:
    db = json.loads(path.read_text(encoding="utf-8"))["cases"]
    case_id = assign_mssv_to_case(mssv, db)
    if expected_case is not None and case_id != expected_case:
        print(f"== MSSV {mssv} maps to case {case_id}, but the parameters were tuned on case {expected_case}")
        return False
    L, y = load_case(path, case_id)
    report = check(L, y, lam, delta)
    return print_report(f"MSSV {mssv} -> case {case_id} (lam={lam}, delta={delta})", y, report)


def all_cases(path: Path) -> bool:
    db = json.loads(path.read_text(encoding="utf-8"))["cases"]
    rows = []
    for case_id, lam, delta in product(sorted(db), LAM_GRID, DELTA_GRID):
        L, y = load_case(path, case_id)
        report = check(L, y, lam, delta)
        rows.append((lam, delta, report))

    print(f"== {len(db)} cases x {len(LAM_GRID)} lam x {len(DELTA_GRID)} delta = {len(rows)} runs")
    print(
        f"   {'lam':>5} {'delta':>5} {'iter_med':>8} {'iter_max':>8} {'max_grad':>9} "
        f"{'max_gap':>9} {'max_diff*':>9} {'non_uniq':>8} {'pass':>9}"
    )
    all_ok = True
    for lam, delta in product(LAM_GRID, DELTA_GRID):
        group = [r for l_, d_, r in rows if l_ == lam and d_ == delta]
        iters = [r["result"].n_iter for r in group]
        ok = sum(passed(r) for r in group)
        all_ok &= ok == len(group)
        unique = [r for r in group if r["unique"]]
        max_diff = max((r["max_diff_vs_reference"] for r in unique), default=0.0)
        print(
            f"   {lam:5g} {delta:5g} {int(np.median(iters)):8d} {max(iters):8d} "
            f"{max(r['grad_norm'] for r in group):9.1e} "
            f"{max(r['objective_gap'] for r in group):9.1e} {max_diff:9.1e} "
            f"{len(group) - len(unique):8d} {ok:>4}/{len(group)}"
        )
    print("   * max_diff is taken over runs whose minimiser is certified unique")
    print(f"   all monotone: {all(r['monotone'] for _, _, r in rows)}")
    print(f"   PASS={all_ok}")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, help="path to public_cases.json")
    parser.add_argument("--mssv", help="representative MSSV")
    parser.add_argument("--all", action="store_true", help="run every case on the lam/delta grid")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--params", type=Path, help="chosen_params.json from TV4 (sets mssv, lam, delta)")
    args = parser.parse_args()

    ok = readme_example()
    if args.cases and args.params:
        params = json.loads(args.params.read_text(encoding="utf-8"))
        mssv = args.mssv or params["mssv"]
        ok &= single_case(args.cases, mssv, params["lam"], params["delta"], expected_case=params["case_id"])
    elif args.cases and args.mssv:
        ok &= single_case(args.cases, args.mssv, args.lam, args.delta)
    if args.cases and args.all:
        ok &= all_cases(args.cases)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
