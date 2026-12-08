"""dữ liệu giả lập (biết trước x_true) và chọn tham số theo RMSE.

Chạy:  python simulation/simulate.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN>
Cần numpy, networkx, matplotlib. Kết quả nằm trong simulation/out/.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

sys.path.insert(0, str(HERE.parent / "optimization"))

from huber_laplacian_irls import laplacian_from_graph, solve_huber_laplacian  # noqa: E402

SIGNAL_KINDS = ("heat", "spatial", "piecewise")
STATS = ("std", "mad", "sigma_edge", "roughness")

# Bank chính: rút kịch bản từ khoảng rộng, chỉ giữ case có thống kê khớp y thật.
PRIOR_SIGMA = (0.4, 1.3)          # σ nhiễu, đơn vị σ̂ đo trên cạnh của y thật
PRIOR_SCALE = (0.5, 1.3)          # biên độ tín hiệu, đơn vị MAD của y thật
PRIOR_OUTLIERS = (0, 1, 2, 3)
PRIOR_SIZE = (2.5, 10.0)          # biên độ outlier, đơn vị σ
MATCH_TOL = 0.2                   # mỗi thống kê lệch tối đa e^±0.2 (khoảng ±20%) so với y thật

# Bank thử độ bền: cố ý nặng hơn y thật, không dùng để chọn tham số chính.
STRESS_NOISE = (0.7, 1.0, 1.3)
STRESS_OUTLIERS = (0, 1, 2, 3)
STRESS_SIZE = (4.0, 10.0)

TUNE_FACTOR = 2                   # bank chọn tham số lớn gấp mấy lần bank báo cáo
NEAR_BEST = 1.01                  # các cặp tham số trong 1% của tốt nhất coi như ngang nhau


# ---------- Đồ thị ----------

def assign_mssv_to_case(student_id, cases):
    """Giống hệt hàm trong notebook (Mục IV)."""
    sid = str(student_id).strip()
    if sid in cases:
        return sid
    case_ids = sorted(cases, key=lambda x: (0, int(x)) if x.isdecimal() else (1, x))
    k = len(case_ids)
    if sid.isdecimal():
        return case_ids[int(sid) % k]
    return case_ids[int.from_bytes(hashlib.sha256(sid.encode()).digest(), "big") % k]


def load_problem(mssv, cases_file):
    cases = json.loads(Path(cases_file).read_text(encoding="utf-8"))["cases"]
    case_id = assign_mssv_to_case(mssv, cases)
    case = cases[case_id]
    G = nx.Graph()
    for i, xy in enumerate(case["positions"]):
        G.add_node(i, pos=tuple(map(float, xy)))
    for u, v, w in case["edges"]:
        G.add_edge(int(u), int(v), weight=float(w))
    return G, np.asarray(case["y"], dtype=float), case_id


def mad_scale(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def estimate_sigma(G, y):
    """Trên cạnh: y_i - y_j ≈ e_i - e_j (phương sai 2σ²), dùng MAD để outlier không kéo lệch.
    Lệch cao so với σ thật vì x_true không phẳng."""
    e = np.array(G.edges())
    return mad_scale(y[e[:, 0]] - y[e[:, 1]]) / np.sqrt(2)


def summary_stats(G, L, v):
    return dict(std=float(v.std()), mad=float(mad_scale(v)), sigma_edge=float(estimate_sigma(G, v)),
                roughness=float(v @ L @ v) / len(v))


# ---------- Sinh tín hiệu thật giả lập ----------

def _standardize(z):
    return (z - z.mean()) / (z.std() + 1e-12)


def gen_heat(rng, L, pos):
    """Nhiễu trắng lọc thông thấp qua đồ thị (heat kernel)."""
    lam, U = np.linalg.eigh(L)
    t = rng.uniform(2.0, 6.0)
    return U @ (np.exp(-t * lam / lam[1:].mean()) * rng.normal(size=len(lam)))


def gen_spatial(rng, L, pos):
    """Hàm mượt theo tọa độ 2D: mặt phẳng nghiêng + một gợn sóng."""
    a, b = rng.normal(size=2)
    w = rng.uniform(2.0, 6.0, size=2)
    ph = rng.uniform(0, 2 * np.pi, size=2)
    c = rng.uniform(0.3, 1.0)
    return a * pos[:, 0] + b * pos[:, 1] + c * np.sin(w[0] * pos[:, 0] + ph[0]) * np.cos(w[1] * pos[:, 1] + ph[1])


def gen_piecewise(rng, L, pos):
    """2–3 vùng mức khác nhau (cắt theo vector Fiedler) + chút biến thiên mượt.
    Kịch bản khó cho làm mượt: kiểm tra mô hình không san phẳng ranh giới quá tay."""
    _, U = np.linalg.eigh(L)
    f = U[:, 1] * rng.choice([-1, 1])
    k = rng.integers(2, 4)
    cuts = np.quantile(f, np.sort(rng.uniform(0.25, 0.75, size=k - 1)))
    levels = rng.normal(size=k) * 1.5
    return levels[np.searchsorted(cuts, f)] + 0.3 * _standardize(gen_heat(rng, L, pos))


GENERATORS = {"heat": gen_heat, "spatial": gen_spatial, "piecewise": gen_piecewise}


def make_case(rng, kind, L, pos, center, scale, sigma, k_out, size_range):
    n = len(pos)
    x = center + scale * _standardize(GENERATORS[kind](rng, L, pos))
    y = x + rng.normal(0, sigma, n)
    mask = np.zeros(n, bool)
    if k_out:
        idx = rng.choice(n, k_out, replace=False)
        mask[idx] = True
        y[idx] += rng.choice([-1, 1], k_out) * rng.uniform(*size_range, k_out) * sigma
    return x, y, mask


def _pack(rows, G, y_real, L, seed, **extra):
    X, Y, O, sig, scl, kinds, kouts = zip(*rows)
    return dict(X=np.array(X), Y=np.array(Y), O=np.array(O), sigma=np.array(sig), scale=np.array(scl),
                kind=np.array(kinds), k_out=np.array(kouts), L=L,
                sigma_hat=estimate_sigma(G, y_real), center=np.median(y_real), seed=seed, **extra)


def build_matched_bank(G, y_real, n_per_kind, seed, tol=MATCH_TOL, max_draws=400000):
    """Chỉ giữ case giả lập mà cả 4 thống kê tóm tắt đều gần y thật (rejection sampling)."""
    L = laplacian_from_graph(G)
    pos = np.array([G.nodes[i]["pos"] for i in range(G.number_of_nodes())])
    center, sh, mad_y = np.median(y_real), estimate_sigma(G, y_real), mad_scale(y_real)
    real = summary_stats(G, L, y_real)
    rng = np.random.default_rng(seed)
    rows, draws = [], 0
    for kind in SIGNAL_KINDS:
        kept = 0
        while kept < n_per_kind:
            draws += 1
            if draws > max_draws:
                raise SystemExit(f"Không sinh đủ case khớp y thật cho kiểu {kind}: nới MATCH_TOL hoặc khoảng PRIOR.")
            sigma = sh * rng.uniform(*PRIOR_SIGMA)
            scale = mad_y * rng.uniform(*PRIOR_SCALE)
            k_out = int(rng.choice(PRIOR_OUTLIERS))
            x, y, mask = make_case(rng, kind, L, pos, center, scale, sigma, k_out, PRIOR_SIZE)
            sim = summary_stats(G, L, y)
            if all(abs(np.log(sim[k] / real[k])) <= tol for k in STATS):
                rows.append((x, y, mask, sigma, scale, kind, k_out))
                kept += 1
    return _pack(rows, G, y_real, L, seed, accept_rate=len(rows) / draws)


def build_stress_bank(G, y_real, sigma0, scale0, n_per_combo, seed):
    """Lưới cố định (kiểu tín hiệu × mức nhiễu × số outlier lớn) quanh mức nhiễu của bank chính."""
    L = laplacian_from_graph(G)
    pos = np.array([G.nodes[i]["pos"] for i in range(G.number_of_nodes())])
    center = np.median(y_real)
    rng = np.random.default_rng(seed)
    rows = []
    for kind in SIGNAL_KINDS:
        for nf in STRESS_NOISE:
            for k_out in STRESS_OUTLIERS:
                for _ in range(n_per_combo):
                    x, y, mask = make_case(rng, kind, L, pos, center, scale0, nf * sigma0, k_out, STRESS_SIZE)
                    rows.append((x, y, mask, nf * sigma0, scale0, kind, k_out))
    return _pack(rows, G, y_real, L, seed)


# ---------- Các phương pháp so sánh ----------
# Chữ ký chung: solver(y, L, **params) -> x_hat

def solve_raw(y, L):
    return y.copy()


def solve_neighbor_mean(y, L):
    W = np.diag(np.diag(L)) - L
    return (y + W @ y) / (1 + W.sum(axis=1))


def solve_neighbor_median(y, L):
    W = np.diag(np.diag(L)) - L
    return np.array([np.median(np.r_[y[i], y[W[i] > 0]]) for i in range(len(y))])


def solve_l2(y, L, lam):
    """min ½‖y − x‖² + (λ/2) xᵀLx."""
    return np.linalg.solve(np.eye(len(y)) + lam * L, y)


def solve_huber_irls(y, L, lam, delta):
    """Mô hình chính của nhóm, giải bằng bộ giải IRLS ở optimization/."""
    return solve_huber_laplacian(L, y, lam, delta).x


def solver_checks(bank, lam, delta):
    """Hai điều kiện Mục VI.3 yêu cầu ghi lại: hội tụ, và nghiệm duy nhất (có đỉnh với |r| < δ)."""
    runs = [solve_huber_laplacian(bank["L"], y, lam, delta) for y in bank["Y"]]
    return dict(all_converged=all(r.converged for r in runs), max_iter=max(r.n_iter for r in runs),
                min_nodes_inside_delta=min(int((np.abs(r.x - y) < delta).sum()) for r, y in zip(runs, bank["Y"])))


# ---------- Đánh giá ----------

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def evaluate(solver, bank, **params):
    """RMSE từng case của bank."""
    L = bank["L"]
    return np.array([rmse(solver(y, L, **params), x) for x, y in zip(bank["X"], bank["Y"])])


def tune(bank, lam_grid, c_grid):
    sh = bank["sigma_hat"]
    l2 = np.array([evaluate(solve_l2, bank, lam=l) for l in lam_grid])               # (nλ, N)
    hub = np.array([[evaluate(solve_huber_irls, bank, lam=l, delta=c * sh) for l in lam_grid]
                    for c in c_grid])                                                # (nc, nλ, N)
    return l2, hub


# ---------- Báo cáo ----------

def scenario_means(r, bank):
    out = {}
    for kind in SIGNAL_KINDS:
        out[kind] = r[bank["kind"] == kind].mean()
    out["no_outlier"] = r[bank["k_out"] == 0].mean()
    out["with_outlier"] = r[bank["k_out"] > 0].mean()
    return out


def save_plots(lam_grid, c_grid, l2, hub, best, baselines, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    a1.semilogx(lam_grid, l2.mean(1), label="L2 smoothing", lw=2)
    for i, c in enumerate(c_grid):
        if c in (0.5, 1.0, 1.5, 2.0, 3.0):
            a1.semilogx(lam_grid, hub[i].mean(1), label=f"Huber δ={c}σ̂", alpha=0.8)
    for name, val in baselines.items():
        a1.axhline(val, ls=":", c="gray")
        a1.text(lam_grid[0], val, f" {name}", va="bottom", fontsize=8, color="gray")
    a1.plot(best["lam"], best["rmse"], "r*", ms=14, label="chọn")
    a1.set_xlabel("λ")
    a1.set_ylabel("RMSE trung bình (bank chọn tham số)")
    a1.legend(fontsize=8)
    a1.set_title("RMSE theo λ trên dữ liệu giả lập")

    im = a2.imshow(hub.mean(2), aspect="auto", origin="lower", cmap="viridis",
                   extent=[np.log10(lam_grid[0]), np.log10(lam_grid[-1]), 0, len(c_grid)])
    a2.set_yticks(np.arange(len(c_grid)) + 0.5, [f"{c}" for c in c_grid])
    a2.set_xlabel("log10 λ")
    a2.set_ylabel("δ / σ̂")
    a2.set_title("Huber-IRLS: RMSE trung bình")
    fig.colorbar(im, ax=a2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True, help="đường dẫn tới public_cases.json")
    ap.add_argument("--mssv", required=True, help="MSSV đại diện")
    ap.add_argument("--per-kind", type=int, default=48, help="số case mỗi kiểu tín hiệu trong bank báo cáo")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    G, y, case_id = load_problem(args.mssv, args.cases)
    if not nx.is_connected(G):
        raise SystemExit("Đồ thị không liên thông: gen_piecewise (vector Fiedler) không còn đúng.")

    # Chọn tham số trên một bank, báo cáo RMSE trên bank khác để con số không bị lạc quan.
    tune_bank = build_matched_bank(G, y, TUNE_FACTOR * args.per_kind, args.seed)
    bank = build_matched_bank(G, y, args.per_kind, args.seed + 1)
    sigma0, scale0 = float(np.median(tune_bank["sigma"])), float(np.median(tune_bank["scale"]))
    stress = build_stress_bank(G, y, sigma0, scale0, n_per_combo=4, seed=args.seed + 2)
    L = bank["L"]
    sh = bank["sigma_hat"]

    bank_file = OUT / f"test_bank_{case_id}.npz"
    stress_file = OUT / f"stress_bank_{case_id}.npz"
    np.savez(bank_file, **bank)
    np.savez(stress_file, **stress)

    lam_grid = np.logspace(-3, 2, 41)
    c_grid = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    l2, hub = tune(tune_bank, lam_grid, c_grid)

    # Tiêu chí chính: RMSE trên bank khớp y thật. Trong các cặp ngang nhau, lấy cặp bền nhất với outlier lớn.
    i_l2 = int(l2.mean(1).argmin())
    M = hub.mean(2)
    near = np.argwhere(M <= NEAR_BEST * M.min())
    stress_rmse = [evaluate(solve_huber_irls, stress, lam=lam_grid[j], delta=c_grid[i] * sh).mean() for i, j in near]
    ic, il = near[int(np.argmin(stress_rmse))]
    jc, jl = np.unravel_index(M.argmin(), M.shape)
    best = dict(lam=lam_grid[il], c=c_grid[ic], delta=c_grid[ic] * sh, rmse=M[ic, il])
    on_edge = il in (0, len(lam_grid) - 1) or jc == 0 or i_l2 in (0, len(lam_grid) - 1)

    stress_of = {(int(i), int(j)): v for (i, j), v in zip(near, stress_rmse)}
    with open(OUT / "tuning_table.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "delta_over_sigma", "delta", "lam", "rmse_tune", "rmse_stress", "near_best", "chosen"])
        for j, lam in enumerate(lam_grid):
            wr.writerow(["L2", "", "", f"{lam:.6g}", f"{l2[j].mean():.4f}", "", "", int(j == i_l2)])
        for i, c in enumerate(c_grid):
            for j, lam in enumerate(lam_grid):
                v = stress_of.get((i, j))
                wr.writerow(["Huber-IRLS", c, f"{c * sh:.4f}", f"{lam:.6g}", f"{M[i, j]:.4f}",
                             "" if v is None else f"{v:.4f}", int(v is not None), int((i, j) == (ic, il))])

    solvers = {
        "raw y": (solve_raw, {}),
        "neighbor mean": (solve_neighbor_mean, {}),
        "neighbor median": (solve_neighbor_median, {}),
        f"L2 (λ={lam_grid[i_l2]:.3g})": (solve_l2, dict(lam=lam_grid[i_l2])),
        f"Huber-IRLS (λ={best['lam']:.3g}, δ={best['c']}σ̂)": (solve_huber_irls, dict(lam=best["lam"], delta=best["delta"])),
    }
    results = {name: (evaluate(f, bank, **kw), evaluate(f, stress, **kw)) for name, (f, kw) in solvers.items()}
    r_huber, r_huber_stress = list(results.values())[-1]

    with open(OUT / "rmse_table.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "rmse_mean", "rmse_std"] + list(SIGNAL_KINDS)
                    + ["stress_mean", "stress_no_outlier", "stress_with_outlier"])
        for name, (r, rs) in results.items():
            sm, ss = scenario_means(r, bank), scenario_means(rs, stress)
            wr.writerow([name, f"{r.mean():.4f}", f"{r.std():.4f}"] + [f"{sm[k]:.4f}" for k in SIGNAL_KINDS]
                        + [f"{rs.mean():.4f}", f"{ss['no_outlier']:.4f}", f"{ss['with_outlier']:.4f}"])

    # Độ nhạy: λ tốt nhất nếu chỉ nhìn từng kiểu tín hiệu
    per_kind = {k: lam_grid[hub[ic][:, tune_bank["kind"] == k].mean(1).argmin()] for k in SIGNAL_KINDS}

    baselines = {"raw y": evaluate(solve_raw, tune_bank).mean(),
                 "neighbor mean": evaluate(solve_neighbor_mean, tune_bank).mean(),
                 "neighbor median": evaluate(solve_neighbor_median, tune_bank).mean()}
    save_plots(lam_grid, c_grid, l2, hub, best, baselines, OUT / "rmse_vs_lambda.png")

    # Thử trên y thật: chỉ để kiểm tra hợp lý, không phải đáp án nộp
    real = solve_huber_laplacian(L, y, best["lam"], best["delta"])
    flagged = np.where(np.abs(y - real.x) > 3 * sh)[0]
    checks = {"y_that": dict(converged=real.converged, n_iter=real.n_iter,
                             nodes_inside_delta=int((np.abs(real.x - y) < best["delta"]).sum())),
              "bank_bao_cao": solver_checks(bank, best["lam"], best["delta"]),
              "bank_thu_do_ben": solver_checks(stress, best["lam"], best["delta"])}

    q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])]
    matched = dict(accept_rate=tune_bank["accept_rate"], sigma_quartiles=q(tune_bank["sigma"]),
                   signal_scale_quartiles=q(tune_bank["scale"]),
                   outlier_count_share={int(k): float(np.mean(tune_bank["k_out"] == k)) for k in PRIOR_OUTLIERS})
    params = dict(mssv=args.mssv, case_id=case_id, sigma_hat=sh, lam=best["lam"],
                  delta_over_sigma=best["c"], delta=best["delta"], l2_lam=lam_grid[i_l2],
                  unconstrained_best=dict(lam=lam_grid[jl], delta_over_sigma=c_grid[jc], rmse_tune=M[jc, jl]),
                  per_kind_best_lam=per_kind, matched_cases=matched, solver_checks=checks,
                  rmse_tune=best["rmse"], rmse_test=r_huber.mean(), rmse_stress=r_huber_stress.mean(),
                  n_tune=len(tune_bank["X"]), n_cases=len(bank["X"]), n_stress=len(stress["X"]),
                  seed_tune=args.seed, seed=args.seed + 1, seed_stress=args.seed + 2)
    (OUT / "chosen_params.json").write_text(json.dumps(params, indent=2, default=float), encoding="utf-8")

    print(f"MSSV {args.mssv} → bộ đề {case_id}, n={len(y)}, σ̂ trên cạnh = {sh:.4f}")
    print(f"Case khớp y thật: giữ {matched['accept_rate']:.1%} số lần rút")
    print("  σ nhiễu (tứ phân vị):", [round(v, 3) for v in matched["sigma_quartiles"]])
    print("  biên độ tín hiệu    :", [round(v, 3) for v in matched["signal_scale_quartiles"]])
    print("  tỉ lệ theo số outlier:", {k: round(v, 2) for k, v in matched["outlier_count_share"].items()})
    print(f"Bank chọn tham số {len(tune_bank['X'])} case, bank báo cáo {len(bank['X'])} case → {bank_file.name}, "
          f"bank thử độ bền {len(stress['X'])} case → {stress_file.name}")
    print("\nRMSE trung bình (bank báo cáo, rồi bank thử độ bền):")
    for name, (r, rs) in results.items():
        print(f"  {name:<38} {r.mean():.4f} ± {r.std():.4f}    {rs.mean():.4f}")
    print(f"\nChọn: λ = {best['lam']:.4g}, δ = {best['c']}·σ̂ = {best['delta']:.4f} "
          f"(RMSE bank chọn tham số {best['rmse']:.4f}, tốt nhất tuyệt đối {M.min():.4f} "
          f"tại λ = {lam_grid[jl]:.4g}, δ = {c_grid[jc]}·σ̂, {len(near)} cặp ngang nhau)")
    if on_edge:
        print("CẢNH BÁO: tham số tốt nhất nằm ở biên lưới, cần mở rộng lưới.")
    print("λ tốt nhất theo từng kiểu tín hiệu:", {k: round(float(v), 4) for k, v in per_kind.items()})
    print(f"\nTrên y thật: IRLS hội tụ sau {real.n_iter} vòng, đỉnh nghi bất thường (|r| > δ): "
          f"{np.where(real.clipped)[0].tolist()}, trong đó vượt 3σ̂: {flagged.tolist()}")
    print("Kiểm tra bộ giải với tham số đã chọn:", checks)
    print(f"Kết quả: {OUT}")


if __name__ == "__main__":
    main()
