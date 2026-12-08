"""TV5: so sánh các phương pháp khôi phục trên dữ liệu giả lập của TV4.

Chạy:
    python comparison/compare_methods.py
    python comparison/compare_methods.py --cases <đường dẫn>/public_cases.json --mssv <MSSV_DAI_DIEN>

Lệnh đầu chỉ dùng các file TV4 đã bàn giao trong simulation/out/. Lệnh thứ hai làm thêm hai việc:
sinh lại bank của TV4 để kiểm tra tái lập, và lặp lại phép so sánh trên các seed mới.
Cần numpy, networkx, matplotlib. Kết quả nằm trong comparison/out/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIM_OUT = ROOT / "simulation" / "out"
OUT = HERE / "out"

sys.path.insert(0, str(ROOT / "simulation"))
sys.path.insert(0, str(ROOT / "optimization"))

import simulate as sim  # noqa: E402  (TV4: sinh dữ liệu và các bộ giải đối chứng)
from huber_laplacian_irls import laplacian_from_edges, solve_huber_laplacian  # noqa: E402

# Lưới giống hệt TV4 (simulation/simulate.py, hàm main), chỉ dùng cho phép chẩn đoán "oracle".
LAM_GRID = np.logspace(-3, 2, 41)
C_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])

BOOT_B = 10_000
BOOT_SEED = 5005
EXTRA_SEED_BASE = (5000, 6000)   # bank kiểu "báo cáo" dùng 5001.., bank kiểu "thử độ bền" dùng 6001..
REBUILD_TOL = 1e-9              # khác máy/phiên bản numpy, bank sinh lại có thể lệch ~1e-13 do làm tròn
HUBER = "huber"


# ---------- Các phương pháp ----------

@dataclass(frozen=True)
class Method:
    key: str
    name: str
    rule: str
    solve: Callable
    params: dict = field(default_factory=dict)
    param_source: str = "không có tham số"
    required: bool = True          # False: phương pháp bổ sung, README không yêu cầu


def build_methods(p: dict) -> list[Method]:
    """Tham số đọc từ chosen_params.json của TV4, không ghi cứng."""
    return [
        Method("raw", "y thô", "x̂ = y", sim.solve_raw),
        Method("mean", "Trung bình láng giềng", "x̂ᵢ = (yᵢ + Σⱼ wᵢⱼ yⱼ) / (1 + dᵢ)", sim.solve_neighbor_mean),
        Method("median", "Trung vị láng giềng", "x̂ᵢ = trung vị{yᵢ, yⱼ : wᵢⱼ > 0}", sim.solve_neighbor_median,
               required=False),
        Method("l2", "Làm mượt L2", "x̂ = (I + λL)⁻¹ y", sim.solve_l2, dict(lam=p["l2_lam"]),
               f"λ = {p['l2_lam']:.4f}, chọn trên bank seed {p['seed_tune']}"),
        Method(HUBER, "Huber–Laplacian", "x̂ = argmin Σ ρ_δ(xᵢ − yᵢ) + (λ/2) xᵀLx, giải bằng IRLS",
               sim.solve_huber_irls, dict(lam=p["lam"], delta=p["delta"]),
               f"λ = {p['lam']:.4f}, δ = {p['delta_over_sigma']}·σ̂ = {p['delta']:.4f}, "
               f"chọn trên bank seed {p['seed_tune']}"),
    ]


def run_bank(bank, methods):
    """x̂ của mọi phương pháp trên mọi case. Trả về dict key -> mảng (số case, n)."""
    L = bank["L"]
    return {m.key: np.array([m.solve(y, L, **m.params) for y in bank["Y"]]) for m in methods}


def rmse_per_case(xhat, X):
    return np.sqrt(np.mean((xhat - X) ** 2, axis=1))


# ---------- Thống kê ----------

def bootstrap_mean_ci(v, B=BOOT_B, seed=BOOT_SEED):
    """Khoảng tin cậy 95% của trung bình, lấy mẫu lại theo case. Cùng seed cho mọi lời gọi,
    nên các phương pháp trên cùng bank dùng chung các mẫu lặp (so sánh ghép cặp nhất quán)."""
    idx = np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))
    return tuple(float(q) for q in np.quantile(v[idx].mean(axis=1), [0.025, 0.975]))


def sign_test(d):
    """Kiểm định dấu hai phía: H0 là mỗi phương pháp thắng ở một nửa số case. Bỏ các case hòa."""
    d = d[d != 0]
    n, k = len(d), int((d < 0).sum())
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(r):
    lo, hi = bootstrap_mean_ci(r)
    return dict(mean=float(r.mean()), std=float(r.std()), median=float(np.median(r)), ci_lo=lo, ci_hi=hi)


def paired(r_huber, r_other):
    """d = RMSE(Huber) − RMSE(phương pháp khác). d < 0 nghĩa là Huber tốt hơn."""
    d = r_huber - r_other
    lo, hi = bootstrap_mean_ci(d)
    return dict(diff=float(d.mean()), median=float(np.median(d)), ci_lo=lo, ci_hi=hi,
                rel=float(d.mean() / r_other.mean()), win=float(np.mean(d < 0)), p_sign=sign_test(d))


# ---------- Phân nhóm kịch bản và nhóm đỉnh ----------

def outlier_group(k):
    return np.where(k == 0, "0", np.where(k == 1, "1", "≥2"))


def noise_group_report(sigma):
    """Chia σ của bank báo cáo thành ba nhóm bằng nhau theo tam phân vị."""
    q1, q2 = np.quantile(sigma, [1 / 3, 2 / 3])
    labels = np.where(sigma <= q1, "thấp", np.where(sigma <= q2, "vừa", "cao"))
    return labels, (float(q1), float(q2))


def noise_factor_stress(sigma, sigma0):
    return np.round(sigma / sigma0, 2)


def node_groups(bank):
    """Ba nhóm đỉnh trong các case có outlier: chính đỉnh outlier, láng giềng của outlier, các đỉnh còn lại."""
    W = np.diag(np.diag(bank["L"])) - bank["L"]
    A = (W > 0).astype(int)
    O = bank["O"]
    nbr = ((O.astype(int) @ A) > 0) & ~O
    has_out = (bank["k_out"] > 0)[:, None]
    rest = ~O & ~nbr
    return {
        "đỉnh outlier": O & has_out,
        "láng giềng của outlier": nbr & has_out,
        "đỉnh còn lại (case có outlier)": rest & has_out,
        "mọi đỉnh (case không outlier)": np.broadcast_to(~has_out, O.shape),
    }


def pooled_rmse(xhat, X, mask):
    return float(np.sqrt(np.mean((xhat - X)[mask] ** 2))) if mask.any() else float("nan")


# ---------- Ví dụ README ----------

def readme_example(methods):
    y = np.array([20.0, 21.0, 50.0, 22.0, 19.0])
    L = laplacian_from_edges(5, [(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, 1), (2, 4, 1), (3, 4, 1)])
    toy = {"l2": dict(lam=1.0), HUBER: dict(lam=1.0, delta=2.0)}   # tham số của ví dụ README, không phải tham số đã chọn
    return y, {m.key: m.solve(y, L, **toy.get(m.key, {})) for m in methods}


# ---------- Kiểm tra ----------

def self_checks(p, methods, banks, xhats, rmses):
    """Bảo đảm TV5 dùng đúng dữ liệu, đúng quy tắc và đúng tham số của TV4."""
    out = []

    # 1. Khớp bảng rmse_table.csv của TV4 (làm tròn 4 chữ số).
    with open(SIM_OUT / "rmse_table.csv", encoding="utf-8") as f:
        tv4 = list(csv.DictReader(f))
    prefix = {"raw": "raw y", "mean": "neighbor mean", "median": "neighbor median", "l2": "L2", HUBER: "Huber"}
    ok = True
    for m in methods:
        row = next(r for r in tv4 if r["method"].startswith(prefix[m.key]))
        ok &= f"{rmses['report'][m.key].mean():.4f}" == row["rmse_mean"]
        ok &= f"{rmses['stress'][m.key].mean():.4f}" == row["stress_mean"]
    out.append(("Khớp RMSE trung bình trong simulation/out/rmse_table.csv của TV4", ok))

    # 2. Trung bình láng giềng = một bước Jacobi của hệ (I + L)x = y, khởi tạo x = y.
    L = banks["report"]["L"]
    W = np.diag(np.diag(L)) - L
    d = W.sum(axis=1)
    Y = banks["report"]["Y"]
    jacobi = (Y + Y @ W.T) / (1 + d)
    out.append(("Trung bình láng giềng = một bước Jacobi cho (I + L)x = y từ x = y",
                bool(np.allclose(jacobi, xhats["report"]["mean"], atol=1e-12))))

    # 3. Bộ giải Huber hội tụ và nghiệm duy nhất trên mọi case (yêu cầu của VI.3).
    for name, bank in banks.items():
        chk = sim.solver_checks(bank, p["lam"], p["delta"])
        out.append((f"Huber–IRLS trên bank {name}: hội tụ hết, ít nhất {chk['min_nodes_inside_delta']} đỉnh có |r| < δ, "
                    f"tối đa {chk['max_iter']} vòng", chk["all_converged"] and chk["min_nodes_inside_delta"] >= 1))

    # 4. Đầu ra hữu hạn, đúng kích thước.
    ok = all(np.all(np.isfinite(v)) and v.shape == banks[b]["X"].shape for b in xhats for v in xhats[b].values())
    out.append(("Mọi x̂ hữu hạn và đúng kích thước", ok))

    # 5. Ví dụ README: Huber khớp nghiệm đúng ở VI.3, Phần B.
    _, toy = readme_example(methods)
    out.append(("Ví dụ README: Huber–IRLS khớp (544, 551, 561, 553, 536)/26",
                bool(np.allclose(toy[HUBER], np.array([544, 551, 561, 553, 536]) / 26, atol=1e-8))))

    # 6. Ảnh hưởng bị chặn: tại đỉnh bị cắt (|r| > δ), x̂ᵢ − (Σⱼ wᵢⱼ x̂ⱼ)/dᵢ = −sign(rᵢ)·δ/(λ dᵢ).
    worst = 0.0
    for b, bank in banks.items():
        xh = xhats[b][HUBER]
        r = xh - bank["Y"]
        gap = xh - xh @ W.T / d
        expected = -np.sign(r) * p["delta"] / (p["lam"] * d)
        clipped = np.abs(r) > p["delta"] * (1 + 1e-6)
        worst = max(worst, float(np.abs(gap - expected)[clipped].max()))
    out.append((f"Đỉnh bị cắt lệch khỏi trung bình láng giềng của x̂ đúng δ/(λdᵢ) (sai khác ≤ {worst:.1e})",
                worst <= 1e-6))
    return out


# ---------- Phân tích cho phương pháp tuyến tính ----------

def linear_operators(L, p):
    """Ma trận H với x̂ = H y của các phương pháp tuyến tính."""
    n = len(L)
    W = np.diag(np.diag(L)) - L
    return {"raw": np.eye(n), "mean": (np.eye(n) + W) / (1 + W.sum(axis=1))[:, None],
            "l2": np.linalg.inv(np.eye(n) + p["l2_lam"] * L)}


def bias_variance(bank, p):
    """Trên case không outlier: E‖Hy − x‖²/n = ‖(H − I)x‖²/n + σ² tr(HᵀH)/n.
    Tính được vì dữ liệu giả lập biết x và σ."""
    clean = bank["k_out"] == 0
    X, sig = bank["X"][clean], bank["sigma"][clean]
    n = X.shape[1]
    out = {}
    for k, H in linear_operators(bank["L"], p).items():
        bias2 = float(np.mean(np.sum(((H - np.eye(n)) @ X.T) ** 2, axis=0) / n))
        var = float(np.mean(sig**2) * np.trace(H.T @ H) / n)
        out[k] = dict(bias2=bias2, var=var, mse=bias2 + var)
    return out


def frequency_response(L, p):
    """Hệ số khuếch đại của từng phương pháp theo vector riêng của L (đường chéo của UᵀHU).
    Với L2 đây đúng là 1/(1 + λμ); với trung bình láng giềng (H không đối xứng) là xấp xỉ."""
    mu, U = np.linalg.eigh(L)
    return mu, {k: np.diag(U.T @ H @ U) for k, H in linear_operators(L, p).items()}


# ---------- Chẩn đoán ----------

def oracle(bank, p):
    """Tham số tốt nhất nếu được chọn trên chính bank báo cáo. Lạc quan, chỉ để chẩn đoán."""
    sh = float(bank["sigma_hat"])
    l2 = np.array([sim.evaluate(sim.solve_l2, bank, lam=l).mean() for l in LAM_GRID])
    hub = np.array([[sim.evaluate(sim.solve_huber_irls, bank, lam=l, delta=c * sh).mean() for l in LAM_GRID]
                    for c in C_GRID])
    ic, il = np.unravel_index(hub.argmin(), hub.shape)
    return dict(l2_lam=float(LAM_GRID[l2.argmin()]), l2_rmse=float(l2.min()),
                huber_lam=float(LAM_GRID[il]), huber_c=float(C_GRID[ic]), huber_rmse=float(hub.min()))


def extra_seed_banks(cases, mssv, p, n_seeds):
    """Bank mới cùng phân phối với TV4 (dùng nguyên hàm sinh của TV4), seed không trùng 2026–2028."""
    G, y, case_id = sim.load_problem(mssv, cases)
    if case_id != p["case_id"]:
        raise SystemExit(f"MSSV {mssv} ứng với bộ đề {case_id}, khác bộ đề {p['case_id']} của TV4.")
    per_kind = p["n_cases"] // len(sim.SIGNAL_KINDS)
    sigma0 = p["matched_cases"]["sigma_quartiles"][1]
    scale0 = p["matched_cases"]["signal_scale_quartiles"][1]
    rebuilt = dict(report=sim.build_matched_bank(G, y, per_kind, p["seed"]),
                   stress=sim.build_stress_bank(G, y, sigma0, scale0, 4, p["seed_stress"]))
    extra = []
    for s in range(1, n_seeds + 1):
        extra.append(("report", EXTRA_SEED_BASE[0] + s, sim.build_matched_bank(G, y, per_kind, EXTRA_SEED_BASE[0] + s)))
        extra.append(("stress", EXTRA_SEED_BASE[1] + s,
                      sim.build_stress_bank(G, y, sigma0, scale0, 4, EXTRA_SEED_BASE[1] + s)))
    return rebuilt, extra


# ---------- Xuất kết quả ----------

def fmt(v, nd=4):
    return f"{v:.{nd}f}"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def scenario_rows(bank_name, factor, labels, levels, rmse, methods):
    rows = []
    for lv in levels:
        sel = labels == lv
        means = {m.key: float(rmse[m.key][sel].mean()) for m in methods}
        best = min(means, key=means.get)
        rows.append([bank_name, factor, lv, int(sel.sum())] + [fmt(means[m.key]) for m in methods]
                    + [next(m.name for m in methods if m.key == best)])
    return rows


def save_figure(methods, rmses, stress, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Bảng màu phân loại cố định (đã kiểm tra mù màu, xem docs/VI5); mỗi phương pháp thêm một kiểu marker
    # riêng để vẫn phân biệt được khi in đen trắng. Màu gắn với phương pháp, không đổi giữa các khung.
    style = {HUBER: ("#257de0", "o"), "l2": ("#f47230", "^"), "mean": ("#00b894", "s"),
             "median": ("#f2a600", "D"), "raw": ("#ee7fac", "v")}
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.titlesize": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    # y thô nằm xa các phương pháp còn lại (0,94 và 1,55) nên để ngoài khung (a), (b) và ghi trong chú thích.
    shown = [m for m in methods if m.key != "raw"]
    vn = lambda v, nd=3: f"{v:.{nd}f}".replace(".", ",")
    raw_note = (f"y thô (ngoài khung): {vn(rmses['report']['raw'].mean(), 2)} và "
                f"{vn(rmses['stress']['raw'].mean(), 2)}")

    # (a) RMSE trung bình và khoảng tin cậy 95% trên hai bank.
    ax = axes[0]
    for j, bank in enumerate(("report", "stress")):
        for i, m in enumerate(shown):
            s = summarize(rmses[bank][m.key])
            c, mk = style[m.key]
            x = j + (i - (len(shown) - 1) / 2) * 0.16
            ax.errorbar(x, s["mean"], yerr=[[s["mean"] - s["ci_lo"]], [s["ci_hi"] - s["mean"]]], fmt=mk, color=c,
                        ms=6, lw=1.2, capsize=2.5, mec="white", mew=0.8, label=m.name if j == 0 else None)
    ax.set_xticks([0, 1], ["Bank báo cáo\n(seed 2027)", "Bank thử độ bền\n(seed 2028)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("RMSE trung bình, khoảng tin cậy 95%")
    ax.set_title("(a) RMSE trung bình theo bank", loc="left")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.text(0.99, 0.02, raw_note, transform=ax.transAxes, ha="right", fontsize=7.5, color=ink2)

    # (b) Bank thử độ bền: RMSE theo số outlier.
    ax = axes[1]
    ks = np.arange(4)
    for m in shown:
        c, mk = style[m.key]
        v = [rmses["stress"][m.key][stress["k_out"] == k].mean() for k in ks]
        ax.plot(ks, v, marker=mk, color=c, ms=6, mec="white", mew=0.8, lw=2.0 if m.key == HUBER else 1.2,
                label=m.name, zorder=3 if m.key == HUBER else 2)
    ax.set_xticks(ks)
    ax.set_xlabel("Số outlier trong case (mỗi outlier lớn 4–10σ)")
    ax.set_ylabel("RMSE trung bình (36 case mỗi điểm)")
    ax.set_title("(b) Bank thử độ bền: RMSE theo số outlier", loc="left")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    raw_k = [rmses["stress"]["raw"][stress["k_out"] == k].mean() for k in ks]
    ax.text(0.99, 0.02, "y thô (ngoài khung): " + " → ".join(vn(v, 2) for v in raw_k), transform=ax.transAxes,
            ha="right", fontsize=7.5, color=ink2)

    # (c) Hiệu ghép cặp Huber − đối chứng trên bank báo cáo, từng case.
    ax = axes[2]
    others = [m for m in methods if m.key in ("mean", "median", "l2")]
    data = [rmses["report"][HUBER] - rmses["report"][m.key] for m in others]
    rng = np.random.default_rng(0)
    ticks = []
    for i, (d, m) in enumerate(zip(data, others), start=1):
        c, mk = style[m.key]
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d, s=9, marker=mk, color=c, alpha=0.55, lw=0)
        lo, hi = bootstrap_mean_ci(d)
        ax.errorbar(i + 0.3, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt="o", color=ink, ms=5,
                    capsize=3, lw=1.2)
        sign = "+" if d.mean() >= 0 else "−"
        ticks.append(m.name.replace(" láng giềng", "\nláng giềng").replace("Làm mượt L2", "Làm mượt\nL2")
                     + f"\nTB {sign}{vn(abs(d.mean()))}\nHuber thắng {100 * np.mean(d < 0):.0f}%")
    ax.axhline(0, color=ink2, lw=0.9, ls="--")
    ax.set_xticks(range(1, len(others) + 1), ticks, fontsize=8)
    ax.set_xlim(0.5, len(others) + 0.6)
    ax.set_ylabel("RMSE(Huber) − RMSE(đối chứng)\n(âm: Huber tốt hơn)")
    ax.set_title("(c) Bank báo cáo: Huber − đối chứng, từng case", loc="left")
    ax.text(0.99, 0.98, "chấm đen: TB và KTC 95%", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            color=ink2)
    ax.grid(axis="y", color=grid, lw=0.8)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


# ---------- Chương trình chính ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, default=SIM_OUT / "chosen_params.json")
    ap.add_argument("--cases", type=Path, help="public_cases.json, để kiểm tra tái lập và chạy thêm seed")
    ap.add_argument("--mssv", help="MSSV đại diện (đi kèm --cases)")
    ap.add_argument("--extra-seeds", type=int, default=10, help="số seed mới cho mỗi loại bank (cần --cases)")
    ap.add_argument("--no-oracle", action="store_true", help="bỏ phép chẩn đoán oracle (tốn khoảng 20 giây)")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    p = json.loads(args.params.read_text(encoding="utf-8"))
    methods = build_methods(p)
    banks = {"report": dict(np.load(SIM_OUT / f"test_bank_{p['case_id']}.npz")),
             "stress": dict(np.load(SIM_OUT / f"stress_bank_{p['case_id']}.npz"))}
    bank_label = {"report": f"báo cáo (seed {int(banks['report']['seed'])})",
                  "stress": f"thử độ bền (seed {int(banks['stress']['seed'])})"}
    sigma0 = p["matched_cases"]["sigma_quartiles"][1]

    xhats = {b: run_bank(banks[b], methods) for b in banks}
    rmses = {b: {k: rmse_per_case(v, banks[b]["X"]) for k, v in xhats[b].items()} for b in banks}

    print(f"Bộ đề {p['case_id']} (MSSV đại diện {p['mssv']}), n = {banks['report']['X'].shape[1]}, "
          f"σ̂ = {p['sigma_hat']:.4f}")

    # Kiểm tra
    print("\n## Kiểm tra")
    checks = self_checks(p, methods, banks, xhats, rmses)
    for msg, ok in checks:
        print(f"- [{'OK' if ok else 'LỖI'}] {msg}")

    # Quy tắc và tham số
    print("\n## Phương pháp")
    print(md_table(["Phương pháp", "Quy tắc", "Tham số"],
                   [[m.name + ("" if m.required else " (bổ sung)"), m.rule, m.param_source] for m in methods]))

    # Ví dụ README
    y_toy, toy = readme_example(methods)
    print("\n## Ví dụ README (λ = 1, δ = 2; đỉnh 2 là outlier)")
    print(md_table(["Phương pháp"] + [f"đỉnh {i}" for i in range(5)],
                   [["y"] + [f"{v:g}" for v in y_toy]]
                   + [[m.name] + [f"{v:.2f}" for v in toy[m.key]] for m in methods if m.key != "raw"]))

    # Bảng chính
    summary_rows, paired_rows = [], []
    for b in banks:
        for m in methods:
            s = summarize(rmses[b][m.key])
            emax = float(np.abs(xhats[b][m.key] - banks[b]["X"]).max(axis=1).mean())
            summary_rows.append([b, m.name, m.param_source, fmt(s["mean"]), fmt(s["std"]), fmt(s["median"]),
                                 fmt(s["ci_lo"]), fmt(s["ci_hi"]), fmt(emax)])
        for m in methods:
            if m.key == HUBER:
                continue
            q = paired(rmses[b][HUBER], rmses[b][m.key])
            paired_rows.append([b, m.name, fmt(q["diff"]), fmt(q["ci_lo"]), fmt(q["ci_hi"]), fmt(q["median"]),
                                f"{100 * q['rel']:.1f}", f"{100 * q['win']:.0f}", f"{q['p_sign']:.2g}"])
    write_csv(OUT / "summary.csv", ["bank", "method", "params", "rmse_mean", "rmse_std", "rmse_median",
                                    "ci95_lo", "ci95_hi", "max_abs_err_mean"], summary_rows)
    write_csv(OUT / "paired_vs_huber.csv", ["bank", "baseline", "mean_diff_huber_minus_baseline", "ci95_lo",
                                            "ci95_hi", "median_diff", "rel_change_pct", "huber_win_rate_pct",
                                            "sign_test_p"],
              paired_rows)
    for b in banks:
        print(f"\n## Bank {bank_label[b]}: RMSE từng phương pháp ({len(banks[b]['X'])} case)")
        print(md_table(["Phương pháp", "TB", "ĐLC", "Trung vị", "KTC 95%", "TB max|x̂−x|"],
                       [[r[1], r[3], r[4], r[5], f"[{r[6]}; {r[7]}]", r[8]] for r in summary_rows if r[0] == b]))
        print(f"\n### Ghép cặp Huber − đối chứng (bank {bank_label[b]})")
        print(md_table(["Đối chứng", "TB hiệu", "KTC 95%", "Trung vị hiệu", "Thay đổi %", "Huber thắng %",
                        "p (kiểm định dấu)"],
                       [[r[1], r[2], f"[{r[3]}; {r[4]}]", r[5], r[6], r[7], r[8]] for r in paired_rows if r[0] == b]))

    # Kịch bản
    rep, st = banks["report"], banks["stress"]
    noise_lbl, (q1, q2) = noise_group_report(rep["sigma"])
    nf = noise_factor_stress(st["sigma"], sigma0)
    scen = []
    scen += scenario_rows("report", "kind", rep["kind"], sim.SIGNAL_KINDS, rmses["report"], methods)
    scen += scenario_rows("report", "outliers", outlier_group(rep["k_out"]), ["0", "1", "≥2"], rmses["report"], methods)
    scen += scenario_rows("report", "noise", noise_lbl, ["thấp", "vừa", "cao"], rmses["report"], methods)
    scen += scenario_rows("stress", "kind", st["kind"], sim.SIGNAL_KINDS, rmses["stress"], methods)
    scen += scenario_rows("stress", "noise_factor", nf, sorted(set(nf)), rmses["stress"], methods)
    scen += scenario_rows("stress", "outliers", st["k_out"], [0, 1, 2, 3], rmses["stress"], methods)
    write_csv(OUT / "scenarios.csv", ["bank", "factor", "level", "n_cases"] + [m.key for m in methods] + ["best"],
              scen)
    print(f"\n## Theo kịch bản (σ của bank báo cáo chia tại {q1:.3f} và {q2:.3f}; "
          f"bank thử độ bền σ = hệ số × {sigma0:.3f})")
    print(md_table(["Bank", "Yếu tố", "Mức", "Số case"] + [m.name for m in methods] + ["Tốt nhất"],
                   [[r[0], r[1], r[2], r[3]] + r[4:] for r in scen]))

    # Lưới (mức nhiễu × số outlier) của bank thử độ bền
    grid_rows = []
    for f_ in sorted(set(nf)):
        for k in range(4):
            sel = (nf == f_) & (st["k_out"] == k)
            means = {m.key: float(rmses["stress"][m.key][sel].mean()) for m in methods}
            rank = sorted(means, key=means.get)
            grid_rows.append([f_, k, int(sel.sum()), next(m.name for m in methods if m.key == rank[0]),
                              fmt(means[rank[0]]), fmt(means[HUBER]), rank.index(HUBER) + 1])
    write_csv(OUT / "stress_grid.csv", ["noise_factor", "k_out", "n_cases", "best", "best_rmse", "huber_rmse",
                                        "huber_rank"], grid_rows)
    print("\n## Bank thử độ bền: phương pháp tốt nhất ở từng ô (mức nhiễu × số outlier)")
    print(md_table(["Hệ số nhiễu", "Số outlier", "Số case", "Tốt nhất", "RMSE tốt nhất", "RMSE Huber",
                    "Hạng Huber"], grid_rows))

    # Thiệt hại so với phương pháp tốt nhất của từng ô (12 ô của bank thử độ bền)
    cells = [((nf == f_) & (st["k_out"] == k)) for f_ in sorted(set(nf)) for k in range(4)]
    cell_mean = {m.key: np.array([rmses["stress"][m.key][c].mean() for c in cells]) for m in methods}
    best_cell = np.min(np.array(list(cell_mean.values())), axis=0)
    regret_rows = []
    for m in methods:
        g = cell_mean[m.key] / best_cell - 1
        regret_rows.append([m.name, int((g == 0).sum()), f"{100 * g.mean():.1f}", f"{100 * g.max():.1f}"])
    write_csv(OUT / "stress_regret.csv", ["method", "cells_won", "mean_gap_pct", "max_gap_pct"], regret_rows)
    print("\n## Bank thử độ bền: RMSE vượt phương pháp tốt nhất của ô bao nhiêu % (12 ô)")
    print(md_table(["Phương pháp", "Số ô thắng", "TB vượt %", "Lớn nhất vượt %"], regret_rows))

    # Nhóm đỉnh
    ng_rows = []
    for b in banks:
        groups = node_groups(banks[b])
        for g, mask in groups.items():
            ng_rows.append([b, g, int(mask.sum())]
                           + [fmt(pooled_rmse(xhats[b][m.key], banks[b]["X"], mask)) for m in methods])
    write_csv(OUT / "node_groups.csv", ["bank", "node_group", "n_nodes"] + [m.key for m in methods], ng_rows)
    print("\n## RMSE gộp theo nhóm đỉnh")
    print(md_table(["Bank", "Nhóm đỉnh", "Số đỉnh"] + [m.name for m in methods], ng_rows))

    # Phương pháp tuyến tính: bias² và phương sai trên case không outlier, đáp ứng tần số
    bv = bias_variance(rep, p)
    names = {m.key: m.name for m in methods}
    bv_rows = [[names[k], fmt(v["bias2"]), fmt(v["var"]), fmt(v["mse"]), fmt(np.sqrt(v["mse"]))] for k, v in bv.items()]
    write_csv(OUT / "bias_variance.csv", ["method", "bias2", "variance", "expected_mse", "sqrt_expected_mse"], bv_rows)
    print(f"\n## Phương pháp tuyến tính trên {int((rep['k_out'] == 0).sum())} case không outlier của bank báo cáo")
    print(md_table(["Phương pháp", "bias²", "Phương sai", "MSE kỳ vọng", "√MSE"], bv_rows))
    mu, resp = frequency_response(rep["L"], p)
    U = np.linalg.eigh(rep["L"])[1]
    energy = np.mean(((rep["X"] - rep["X"].mean(axis=1, keepdims=True)) @ U) ** 2, axis=0)
    share = energy / energy.sum()
    pick = [1, 2, 3, 4, 8, 16, 24, len(mu) - 1]
    fr_rows = [[f"{mu[i]:.2f}", f"{100 * share[i]:.1f}"] + [f"{resp[k][i]:.2f}" for k in ("mean", "l2")] for i in pick]
    write_csv(OUT / "frequency_response.csv", ["mu", "signal_energy_pct", "mean", "l2"],
              [[f"{mu[i]:.4f}", f"{100 * share[i]:.2f}", f"{resp['mean'][i]:.4f}", f"{resp['l2'][i]:.4f}"]
               for i in range(len(mu))])
    print("\n## Hệ số khuếch đại theo tần số đồ thị μ (giá trị riêng của L)")
    print(md_table(["μ", "% năng lượng tín hiệu", "Trung bình láng giềng", "Làm mượt L2"], fr_rows))
    print(f"- {100 * share[1:5].sum():.0f}% năng lượng tín hiệu (bỏ thành phần hằng) nằm ở 4 tần số thấp nhất.")

    # Từng case
    case_rows = []
    for b in banks:
        bk = banks[b]
        for i in range(len(bk["X"])):
            case_rows.append([b, int(bk["seed"]), i, str(bk["kind"][i]), fmt(float(bk["sigma"][i])),
                              int(bk["k_out"][i])] + [fmt(float(rmses[b][m.key][i])) for m in methods])
    write_csv(OUT / "per_case_rmse.csv", ["bank", "seed", "case", "kind", "sigma", "k_out"]
              + [m.key for m in methods], case_rows)

    # Oracle
    if not args.no_oracle:
        o = oracle(banks["report"], p)
        rows = [["Làm mượt L2", f"λ = {p['l2_lam']:.3g}", fmt(rmses['report']['l2'].mean()),
                 f"λ = {o['l2_lam']:.3g}", fmt(o["l2_rmse"])],
                ["Huber–Laplacian", f"λ = {p['lam']:.3g}, δ = {p['delta_over_sigma']}σ̂",
                 fmt(rmses['report'][HUBER].mean()), f"λ = {o['huber_lam']:.3g}, δ = {o['huber_c']}σ̂",
                 fmt(o["huber_rmse"])],
                ["Trung bình láng giềng", "không có", fmt(rmses['report']['mean'].mean()), "không có",
                 fmt(rmses['report']['mean'].mean())]]
        write_csv(OUT / "oracle.csv", ["method", "chosen_params", "rmse_chosen", "oracle_params", "rmse_oracle"], rows)
        print("\n## Chẩn đoán: tham số tốt nhất nếu chọn trên chính bank báo cáo (lạc quan)")
        print(md_table(["Phương pháp", "Tham số TV4", "RMSE", "Tham số oracle", "RMSE oracle"], rows))

    # Seed khác
    if args.cases:
        if not args.mssv:
            raise SystemExit("--cases cần đi kèm --mssv")
        rebuilt, extra = extra_seed_banks(args.cases, args.mssv, p, args.extra_seeds)
        print("\n## Tái lập bank của TV4")
        for b in banks:
            diff = max(float(np.abs(rebuilt[b][k] - banks[b][k]).max()) for k in ("X", "Y"))
            ok = diff <= REBUILD_TOL
            checks.append((f"bank {bank_label[b]} sinh lại khớp file TV4", ok))
            print(f"- [{'OK' if ok else 'LỖI'}] bank {bank_label[b]} sinh lại: max|chênh lệch| = {diff:.1e}")
        seed_rows = []
        for b in banks:
            seed_rows.append([b, int(banks[b]["seed"]), "TV4"] + [fmt(rmses[b][m.key].mean()) for m in methods])
        for b, s, bk in extra:
            r = {k: rmse_per_case(v, bk["X"]).mean() for k, v in run_bank(bk, methods).items()}
            seed_rows.append([b, s, "mới"] + [fmt(r[m.key]) for m in methods])
        for row in seed_rows:
            vals = {m.key: float(v) for m, v in zip(methods, row[3:])}
            rank = sorted(vals, key=vals.get)
            row += [next(m.name for m in methods if m.key == rank[0]), rank.index(HUBER) + 1]
        write_csv(OUT / "seeds.csv", ["bank", "seed", "source"] + [m.key for m in methods]
                  + ["best", "huber_rank"], seed_rows)
        print("\n## RMSE trung bình theo seed")
        print(md_table(["Loại bank", "Seed", "Nguồn"] + [m.name for m in methods] + ["Tốt nhất", "Hạng Huber"],
                       seed_rows))
        for b in banks:
            rows = [r for r in seed_rows if r[0] == b]
            col = {m.key: np.array([float(r[3 + i]) for r in rows]) for i, m in enumerate(methods)}
            wins = {m.name: int((col[HUBER] < col[m.key]).sum()) for m in methods if m.key != HUBER}
            print(f"- Bank kiểu {b}: số seed (trên {len(rows)}) mà Huber có RMSE trung bình thấp hơn: {wins}")

    save_figure(methods, rmses, banks["stress"], OUT / "comparison.png")
    print(f"\nKết quả: {OUT}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
