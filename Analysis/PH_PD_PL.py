# 01_PH_PD_PL_ANALYSIS_FINAL_v2.py
# ------------------------------------------------------------
# 功能：
#   1) 从 component-level persistence 文件构建每个样本的 PD 点集
#      - 你的定义：birth_edge_weight >= death_edge_weight（权重阈值从大到小过滤）
#      - 为了使用标准 PD / Bottleneck / Landscape：做单调变换 f = -w，使 birth_f <= death_f
#   2) 使用 Bottleneck distance (HERA) 计算样本两两距离矩阵
#   3) 基于距离矩阵：
#       - MDS 坐标
#       - PERMANOVA（置换检验）
#       -（可选但推荐）PERMDISP（组内离散度检验）
#   4) 计算 Persistence Landscape (PL) 向量（不依赖外部库）
#   5) 对 PL 做二组置换检验（energy distance）
#   6) 所有结果写入 OUT_DIR
#
# 依赖：
#   pip install numpy pandas scikit-learn scikit-bio gudhi
#
# 注意：
#   - 不使用 gudhi.wasserstein（避免 ot/POT）
#   - Bottleneck distance 使用 gudhi.hera
# ------------------------------------------------------------

import os
import json
import numpy as np
import pandas as pd

from sklearn.manifold import MDS
from skbio.stats.distance import DistanceMatrix, permanova

# =========================
# 配置
# =========================
PERSIST_CSV = r"../results/CRC/original_lifecycle/all_metabolite_lifecycles_younger_survives.csv" #persistence_younger_survives.csv
OUT_DIR     = r"../results/CRC/PH_PD_PL_results_younger"
SEED = 0

N_PERM_PERMANOVA = 2000    # PERMANOVA 置换次数
N_PERM_PL = 2000           # PL energy test 置换次数

# Landscape 参数
PL_K = 1                 # 取前 K 层景观
PL_GRID_N = 200            # t 网格点数

# MDS 参数（更可复现）
MDS_N_INIT = 8
MDS_MAX_ITER = 500


# =========================
# Bottleneck distance（HERA）
# =========================
def get_bottleneck_distance_func():
    """
    优先使用 gudhi.hera.bottleneck_distance（不依赖 ot）。
    """
    try:
        from gudhi.hera import bottleneck_distance as bn
        return bn
    except Exception as e:
        raise ImportError(
            "无法导入 gudhi.hera.bottleneck_distance。\n"
            "你的 gudhi 版本可能不包含 hera 模块。\n\n"
            "解决方案：\n"
            "  1) 升级 gudhi：pip install -U gudhi\n"
            "  2) 或改用 scikit-tda 的 persim：pip install persim\n\n"
            f"原始错误：{repr(e)}"
        )

BN_DISTANCE = get_bottleneck_distance_func()


# =========================
# 工具函数
# =========================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def to_bool(x):
    """兼容 True/False、'TRUE'/'FALSE'、1/0 等。"""
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in ("true", "1", "t", "yes", "y")


def distance_to_diagonal_Linf(points: np.ndarray) -> float:
    """
    对于 L_infty bottleneck，点到对角线的距离为 (death-birth)/2。
    points: (n,2) with birth<=death
    """
    if points.size == 0:
        return 0.0
    pers = points[:, 1] - points[:, 0]
    return float(np.max(pers) / 2.0) if pers.size else 0.0


def safe_bottleneck(d1: np.ndarray, d2: np.ndarray) -> float:
    """
    处理空图的 bottleneck：
      - 空 vs 空：0
      - 空 vs 非空：max distance to diagonal（= max persistence/2）
      - 非空 vs 非空：调用 HERA
    """
    if d1.size == 0 and d2.size == 0:
        return 0.0
    if d1.size == 0:
        return distance_to_diagonal_Linf(d2)
    if d2.size == 0:
        return distance_to_diagonal_Linf(d1)
    return float(BN_DISTANCE(d1, d2))


def load_pd_points(persist_csv: str):
    """
    读取 component-level persistence 文件，构建每个样本的 PD 点集：
      diagrams[sample] = array([[birth_f, death_f], ...])  # 标准 filtration 参数
      labels[sample]   = "H" / "C"

    必需列：
      sample_name, label, birth_edge_weight, death_edge_weight, is_infinite

    关键转换：
      你的定义：birth_w >= death_w（权重阈值从大到小过滤）
      标准 PD 要求：birth_f <= death_f（filtration 从小到大）
      用单调变换：f = -w
        birth_f = -birth_w
        death_f = -death_w
    """
    df = pd.read_csv(persist_csv)

    required = {"sample_name", "label", "birth_edge_weight", "death_edge_weight", "is_infinite"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{persist_csv} 缺少列：{sorted(missing)}")

    # 统一 is_infinite 为 bool
    df["is_infinite"] = df["is_infinite"].apply(to_bool)

    # 只保留 finite 特征（推荐）
    df = df[~df["is_infinite"]].copy()

    # 数值化
    df["birth_edge_weight"] = pd.to_numeric(df["birth_edge_weight"], errors="coerce")
    df["death_edge_weight"] = pd.to_numeric(df["death_edge_weight"], errors="coerce")
    df = df.dropna(subset=["birth_edge_weight", "death_edge_weight"]).copy()

    # 你方法的“合法性”：birth_w >= death_w（若存在反例，过滤掉）
    df = df[df["birth_edge_weight"] >= df["death_edge_weight"]].copy()

    # 关键：映射到标准 filtration（birth_f <= death_f）
    df["birth_f"] = -df["birth_edge_weight"]
    df["death_f"] = -df["death_edge_weight"]

    # 保险过滤（理论上一定成立）
    df = df[df["birth_f"] <= df["death_f"]].copy()

    diagrams = {}
    labels = {}

    # 每个样本 label 应一致；不一致时给出提示
    for s, sub in df.groupby("sample_name"):
        pts = sub[["birth_f", "death_f"]].to_numpy(dtype=float)
        diagrams[s] = pts
        u = sub["label"].astype(str).unique()
        if len(u) != 1:
            raise ValueError(f"样本 {s} 的 label 不唯一：{u}")
        labels[s] = u[0]

    samples = list(diagrams.keys())

    # QC：点数统计
    qc = (
        df.groupby(["sample_name", "label"])
          .size()
          .reset_index(name="n_points_finite")
          .sort_values(["label", "n_points_finite"], ascending=[True, True])
    )

    return diagrams, labels, samples, df, qc


def pairwise_bottleneck_matrix(diagrams: dict, samples: list):
    """
    计算 Bottleneck distance 矩阵（对称）。
    使用 safe_bottleneck 处理空图。
    """
    n = len(samples)
    D = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            d1 = diagrams[samples[i]]
            d2 = diagrams[samples[j]]
            d = safe_bottleneck(d1, d2)
            D[i, j] = D[j, i] = float(d)

    return D


def run_permanova(D: np.ndarray, samples: list, labels: dict, n_perm: int):
    grouping = [labels[s] for s in samples]
    dm = DistanceMatrix(D, ids=samples)
    res = permanova(dm, grouping=grouping, permutations=n_perm)
    return res


def try_run_permdisp(D: np.ndarray, samples: list, labels: dict, n_perm: int):
    """
    可选：PERMDISP（组内离散度检验）。
    skbio 某些版本提供 permdisp。若不可用则跳过。
    """
    try:
        from skbio.stats.distance import permdisp
    except Exception:
        return None

    grouping = [labels[s] for s in samples]
    dm = DistanceMatrix(D, ids=samples)
    res = permdisp(dm, grouping=grouping, permutations=n_perm)
    return res


# =========================
# Persistence Landscape（自实现，无外部依赖）
# =========================
def tent_function(b: float, d: float, t: np.ndarray) -> np.ndarray:
    """
    帐篷函数：phi_{b,d}(t) = max(0, min(t-b, d-t))
    仅在 b <= t <= d 时非零，要求 b <= d
    """
    return np.maximum(0.0, np.minimum(t - b, d - t))


def persistence_landscape(points: np.ndarray, t_grid: np.ndarray, K: int) -> np.ndarray:
    """
    输入 points: (n_points, 2) 的 (birth, death)，满足 birth<=death
    输出： (K, len(t_grid)) 的景观值：lambda_1..lambda_K
    """
    if points.size == 0:
        return np.zeros((K, len(t_grid)), dtype=float)

    T = np.vstack([tent_function(b, d, t_grid) for b, d in points])  # (n_points, grid_n)
    Tt = T.T  # (grid_n, n_points)

    # 每个 t 取 top-K
    Tt.sort(axis=1)      # 升序
    Tt = Tt[:, ::-1]     # 降序

    if Tt.shape[1] < K:
        pad = np.zeros((Tt.shape[0], K - Tt.shape[1]), dtype=float)
        TtK = np.hstack([Tt, pad])
    else:
        TtK = Tt[:, :K]

    return TtK.T  # (K, grid_n)


def build_pl_table(diagrams: dict, labels: dict, samples: list, K: int, grid_n: int):
    """
    为所有样本生成可比较的 PL 向量（统一 t 网格）。
    向量展开顺序：lambda_1(t0..tN), lambda_2(t0..tN), ... lambda_K(...)
    """
    all_pts = np.vstack([diagrams[s] for s in samples if diagrams[s].size > 0])
    if all_pts.size == 0:
        raise ValueError("没有任何 finite PD 点，无法计算 landscape。")

    # 正确范围：t in [min(birth), max(death)]
    t_min = float(np.min(all_pts[:, 0]))
    t_max = float(np.max(all_pts[:, 1]))
    if t_max <= t_min:
        t_max = t_min + 1e-6

    t_grid = np.linspace(t_min, t_max, grid_n)

    rows = []
    for s in samples:
        L = persistence_landscape(diagrams[s], t_grid, K)  # (K, grid_n)
        vec = L.reshape(-1)

        row = {"sample_name": s, "label": labels[s]}
        for i, v in enumerate(vec):
            row[f"pl_{i}"] = float(v)
        rows.append(row)

    pl_df = pd.DataFrame(rows)
    meta = {"t_min": t_min, "t_max": t_max, "grid_n": grid_n, "K": K}
    return pl_df, meta


# =========================
# PL 置换检验（Energy distance）
# =========================
def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    两组向量样本的 energy distance：
      E = 2 E||X-Y|| - E||X-X'|| - E||Y-Y'||
    使用欧氏距离的平均值估计。
    """
    def avg_pair(A, B):
        s = 0.0
        c = 0
        for i in range(A.shape[0]):
            d = np.sqrt(np.sum((B - A[i]) ** 2, axis=1))
            s += float(np.sum(d))
            c += B.shape[0]
        return s / max(c, 1)

    def avg_within(A):
        if A.shape[0] < 2:
            return 0.0
        s = 0.0
        c = 0
        for i in range(A.shape[0]):
            dif = A[i + 1:] - A[i]
            d = np.sqrt(np.sum(dif ** 2, axis=1))
            s += float(np.sum(d))
            c += d.shape[0]
        return s / max(c, 1)

    return 2.0 * avg_pair(X, Y) - avg_within(X) - avg_within(Y)


def permutation_test_energy(V: np.ndarray, g: np.ndarray, n_perm: int, seed: int):
    """
    二组置换检验（energy distance）
    V: (n_samples, p)
    g: 标签数组（例如 H/C）
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    if len(uniq) != 2:
        raise ValueError(f"energy test 仅实现 2 组，目前得到：{uniq}")

    # 为了可复现且不依赖字母顺序，你也可以固定 H 为 group1
    # 这里保持 uniq 顺序
    g1, g2 = uniq[0], uniq[1]

    X = V[g == g1]
    Y = V[g == g2]
    obs = energy_distance(X, Y)

    cnt = 0
    for _ in range(n_perm):
        gp = rng.permutation(g)
        Xp = V[gp == g1]
        Yp = V[gp == g2]
        stat = energy_distance(Xp, Yp)
        if stat >= obs:
            cnt += 1

    p = (cnt + 1) / (n_perm + 1)
    info = {"group1": str(g1), "group2": str(g2), "n1": int(X.shape[0]), "n2": int(Y.shape[0])}
    return obs, p, info


# =========================
# 主流程
# =========================
def main():
    ensure_dir(OUT_DIR)

    # 1) 读取 PD 点集（并做 f=-w 转换为标准 birth<=death）
    diagrams, labels, samples, df_pd, qc_points = load_pd_points(PERSIST_CSV)

    # 保存长表（用于画 PD 示例点云）
    # 额外保留原始 w 和变换后的 f，便于你在图里解释
    df_pd.to_csv(os.path.join(OUT_DIR, "pd_points_long.csv"), index=False)

    # 2) Bottleneck 距离矩阵
    D_b = pairwise_bottleneck_matrix(diagrams, samples)
    pd.DataFrame(D_b, index=samples, columns=samples).to_csv(os.path.join(OUT_DIR, "distance_bottleneck.csv"))

    # 3) MDS 坐标（用于画散点）
    XY_b = MDS(
        n_components=2,
        dissimilarity="precomputed",
        random_state=SEED,
        n_init=MDS_N_INIT,
        max_iter=MDS_MAX_ITER,
    ).fit_transform(D_b)

    pd.DataFrame({
        "sample_name": samples,
        "label": [labels[s] for s in samples],
        "MDS1": XY_b[:, 0],
        "MDS2": XY_b[:, 1],
    }).to_csv(os.path.join(OUT_DIR, "mds_bottleneck.csv"), index=False)

    # 4) PERMANOVA（基于 Bottleneck 距离矩阵）
    res_b = run_permanova(D_b, samples, labels, n_perm=N_PERM_PERMANOVA)
    with open(os.path.join(OUT_DIR, "permanova_bottleneck.txt"), "w", encoding="utf-8") as f:
        f.write(str(res_b) + "\n")

    # 4b) PERMDISP（可选但推荐：检验组内离散度差异）
    res_disp = try_run_permdisp(D_b, samples, labels, n_perm=N_PERM_PERMANOVA)
    if res_disp is not None:
        with open(os.path.join(OUT_DIR, "permdisp_bottleneck.txt"), "w", encoding="utf-8") as f:
            f.write(str(res_disp) + "\n")
    else:
        with open(os.path.join(OUT_DIR, "permdisp_bottleneck.txt"), "w", encoding="utf-8") as f:
            f.write("permdisp not available in your scikit-bio version. Skipped.\n")

    # 5) Persistence Landscape 向量（用于补充分析）
    pl_df, pl_meta = build_pl_table(diagrams, labels, samples, K=PL_K, grid_n=PL_GRID_N)
    pl_df.to_csv(os.path.join(OUT_DIR, "pl_vectors.csv"), index=False)
    with open(os.path.join(OUT_DIR, "pl_meta.json"), "w", encoding="utf-8") as f:
        json.dump(pl_meta, f, indent=2)

    # 6) PL energy distance 置换检验（全局比较）
    pl_cols = [c for c in pl_df.columns if c.startswith("pl_")]
    V = pl_df[pl_cols].to_numpy(float)
    g = pl_df["label"].to_numpy()

    obs, pval, info = permutation_test_energy(V, g, n_perm=N_PERM_PL, seed=SEED)
    with open(os.path.join(OUT_DIR, "pl_group_test.txt"), "w", encoding="utf-8") as f:
        f.write(f"Energy distance test on persistence landscapes (K={PL_K}, grid_n={PL_GRID_N})\n")
        f.write(f"Groups: {info['group1']} (n={info['n1']}) vs {info['group2']} (n={info['n2']})\n")
        f.write(f"Observed energy distance: {obs}\n")
        f.write(f"Permutation p-value: {pval}\n")

    # 7) 保存运行配置
    cfg = {
        "PERSIST_CSV": PERSIST_CSV,
        "OUT_DIR": OUT_DIR,
        "SEED": SEED,
        "N_PERM_PERMANOVA": N_PERM_PERMANOVA,
        "N_PERM_PL": N_PERM_PL,
        "PL_K": PL_K,
        "PL_GRID_N": PL_GRID_N,
        "MDS_N_INIT": MDS_N_INIT,
        "MDS_MAX_ITER": MDS_MAX_ITER,
        "PD_transform": "filtration f = -edge_weight (because weight-threshold decreases, birth_w>=death_w)",
        "Notes_pvalue_correction": (
            "This script outputs two global tests: PERMANOVA and PL energy permutation test. "
            "If treated as a priori primary+secondary, correction is typically not required; "
            "if many variants were tried and cherry-picked, apply FDR/Bonferroni across variants."
        ),
    }
    with open(os.path.join(OUT_DIR, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print("Done. Results saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
