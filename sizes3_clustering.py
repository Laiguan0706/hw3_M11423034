# -*- coding: utf-8 -*-
"""
Data Mining HW3 - Clustering on sizes3(with class label)

使用 K-means、階層式分群、DBSCAN 對 sizes3(with class label) 分成 4 群
並比較：執行時間、SSE、Accuracy、Entropy
以及繪製分群結果與 DBSCAN 不同參數之比較圖形。

注意：最後一欄為 class label，只用來評估，不可放入 clustering 特徵。
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from scipy.optimize import linear_sum_assignment


# ======================
# 0. 共用函式
# ======================

def load_sizes3(filename):
    """
    讀取 sizes3(with class label) 資料集。
    已知 CSV 第一列是標題：x, y, class
    前兩欄當特徵，最後一欄當 class label。
    """
    df = pd.read_csv(filename)          # 有 header，所以不用寫 header=None

    # 特徵欄位：x、y 兩欄
    X = df[['x', 'y']].values.astype(float)

    # 類別欄位：class
    y = df['class'].values.astype(int)  # 若是 0~4 就直接用

    return X, y


def compute_SSE(X, labels):
    """
    計算 SSE (Sum of Squared Errors)
    對每個 cluster 計算點到該 cluster 中心的平方誤差總和。
    (忽略 label = -1 的點，例如 DBSCAN 的 noise)
    """
    SSE = 0.0
    for c in np.unique(labels):
        if c == -1:
            continue  # 忽略 noise
        cluster_points = X[labels == c]
        if cluster_points.shape[0] == 0:
            continue
        center = cluster_points.mean(axis=0)
        SSE += ((cluster_points - center) ** 2).sum()
    return SSE


def cluster_accuracy(true_labels, cluster_labels):
    """
    使用 Hungarian Algorithm 計算 clustering accuracy。
    true_labels, cluster_labels 皆為 1D array。
    若存在 -1 (noise)，呼叫前應先過濾掉。
    """
    true_labels = np.asarray(true_labels, dtype=int)
    cluster_labels = np.asarray(cluster_labels, dtype=int)

    # 重新壓縮 label 範圍至 0 ~ K-1
    true_ids = np.unique(true_labels)
    true_map = {old: i for i, old in enumerate(true_ids)}
    true = np.array([true_map[v] for v in true_labels])

    cluster_ids = np.unique(cluster_labels)
    cluster_map = {old: i for i, old in enumerate(cluster_ids)}
    pred = np.array([cluster_map[v] for v in cluster_labels])

    D = max(true.max(), pred.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(pred.size):
        w[pred[i], true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(-w)
    correct = w[row_ind, col_ind].sum()
    return correct / pred.size


def cluster_entropy(true_labels, cluster_labels):
    """
    計算加權平均 Entropy (base 2)：
    Entropy = Σ (|cluster_c| / N) * H(cluster_c)
    cluster_c 的 H 為其 class 分布的熵。
    忽略 label = -1 (noise)。
    """
    true_labels = np.asarray(true_labels, dtype=int)
    cluster_labels = np.asarray(cluster_labels, dtype=int)

    N = (cluster_labels != -1).sum()
    if N == 0:
        return np.nan

    ent_total = 0.0
    for c in np.unique(cluster_labels):
        if c == -1:
            continue
        idx = np.where(cluster_labels == c)[0]
        if len(idx) == 0:
            continue
        subset = true_labels[idx]
        # 計算各 class 數量
        values, counts = np.unique(subset, return_counts=True)
        p = counts / counts.sum()
        # 避免 log2(0)
        p = p[p > 0]
        H = -(p * np.log2(p)).sum()
        weight = len(idx) / N
        ent_total += weight * H
    return ent_total


def plot_clusters(X, labels, title, filename=None, is_dbscan=False):
    """
    繪製 2D 分群結果。
    - K=4 時，使用 marker = '1','2','3','4'
    - DBSCAN 的 noise(-1) 額外用 'x' 標示
    """
    plt.figure(figsize=(6, 5))

    unique_labels = np.unique(labels)
    markers = ['1', '2', '3', '4', '5', '6', '7', '8']
    # 以文本 marker 的方式顯示群標記
    for idx, lab in enumerate(unique_labels):
        sub = (labels == lab)
        if lab == -1 and is_dbscan:
            # noise
            plt.scatter(X[sub, 0], X[sub, 1], marker='x', label='noise')
        else:
            m_id = idx % len(markers)
            plt.scatter(X[sub, 0], X[sub, 1], marker='$' + markers[m_id] + '$',
                        label=f'cluster {lab}')

    plt.title(title)
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.tight_layout()
    if filename is not None:
        plt.savefig(filename, dpi=300)
    plt.show()


# ======================
# 1. K-means
# ======================

def run_kmeans(X, y, n_clusters=4, random_state=42):
    print("\n==== K-means (k = 4) ====")
    start = time.perf_counter()
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    kmeans.fit(X)
    elapsed = time.perf_counter() - start

    labels = kmeans.labels_

    SSE = kmeans.inertia_  # K-means 內建 SSE
    acc = cluster_accuracy(y, labels)
    ent = cluster_entropy(y, labels)

    print(f"Time     : {elapsed:.6f} sec")
    print(f"SSE      : {SSE:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Entropy  : {ent:.4f}")

    plot_clusters(X, labels, "K-means Clustering (sizes3)", "sizes3_kmeans.png")

    return {
        "method": "K-means",
        "time": elapsed,
        "SSE": SSE,
        "accuracy": acc,
        "entropy": ent,
        "labels": labels
    }


# ======================
# 2. 階層式分群 (Agglomerative)
# ======================

def run_agglomerative(X, y, n_clusters=4):
    print("\n==== Agglomerative Clustering (k = 4) ====")
    start = time.perf_counter()
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = agg.fit_predict(X)
    elapsed = time.perf_counter() - start

    SSE = compute_SSE(X, labels)
    acc = cluster_accuracy(y, labels)
    ent = cluster_entropy(y, labels)

    print(f"Time     : {elapsed:.6f} sec")
    print(f"SSE      : {SSE:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Entropy  : {ent:.4f}")

    plot_clusters(X, labels, "Agglomerative Clustering (sizes3)",
                  "sizes3_agglomerative.png")

    return {
        "method": "Agglomerative",
        "time": elapsed,
        "SSE": SSE,
        "accuracy": acc,
        "entropy": ent,
        "labels": labels
    }


# ======================
# 3. DBSCAN (多組參數比較)
# ======================

def run_dbscan_one_setting(X, y, eps, min_samples):
    """
    執行單組 DBSCAN，回傳各種指標。
    Accuracy / Entropy 僅針對非 noise 的點計算。
    """
    db = DBSCAN(eps=eps, min_samples=min_samples)
    start = time.perf_counter()
    labels = db.fit_predict(X)
    elapsed = time.perf_counter() - start

    # 統計噪音與群數
    n_noise = np.sum(labels == -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # 如果全部都是 noise，無法計算 Accuracy / Entropy
    if n_clusters == 0 or n_noise == len(labels):
        SSE = np.nan
        acc = np.nan
        ent = np.nan
    else:
        SSE = compute_SSE(X, labels)
        valid_idx = (labels != -1)
        acc = cluster_accuracy(y[valid_idx], labels[valid_idx])
        ent = cluster_entropy(y[valid_idx], labels[valid_idx])

    return {
        "eps": eps,
        "min_samples": min_samples,
        "time": elapsed,
        "SSE": SSE,
        "accuracy": acc,
        "entropy": ent,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "labels": labels
    }


def run_dbscan_grid(X, y, eps_list, min_samples_list):
    """
    針對多組 (eps, min_samples) 進行 DBSCAN，
    回傳結果表格，並顯示幾張代表性的圖。
    """
    print("\n==== DBSCAN (多參數比較) ====")
    results = []

    for eps in eps_list:
        for ms in min_samples_list:
            res = run_dbscan_one_setting(X, y, eps, ms)
            results.append(res)
            print(f"eps={eps:.3f}, min_samples={ms} -> "
                  f"time={res['time']:.6f}, "
                  f"#clusters={res['n_clusters']}, noise={res['n_noise']}, "
                  f"SSE={res['SSE']:.4f} "
                  f"acc={res['accuracy']:.4f}, ent={res['entropy']:.4f}")

    # 整理成 DataFrame 方便放進報告
    df_res = pd.DataFrame(results,
                          columns=["eps", "min_samples", "time", "n_clusters",
                                   "n_noise", "SSE", "accuracy", "entropy"])
    print("\n--- DBSCAN 統整表 ---")
    print(df_res)

    # 選幾組結果畫圖（例如：n_clusters 接近 4 的那幾組）
    for res in results:
        if res["n_clusters"] == 4:
            title = (f"DBSCAN (eps={res['eps']}, "
                     f"min_samples={res['min_samples']})")
            plot_clusters(X, res["labels"], title,
                          f"sizes3_dbscan_eps{res['eps']}_ms{res['min_samples']}.png",
                          is_dbscan=True)

    return results, df_res


# ======================
# main()：實際執行
# ======================

def main():
    # 修改這裡為你的檔名
    FILENAME = "sizes3(1).csv"

    print("讀取資料中 ...")
    X, y = load_sizes3(FILENAME)
    print(f"資料筆數: {X.shape[0]}, 特徵數: {X.shape[1]}")
    print(f"類別種類: {np.unique(y)}")

    # 1. K-means
    res_kmeans = run_kmeans(X, y, n_clusters=4)

    # 2. 階層式分群
    res_agg = run_agglomerative(X, y, n_clusters=4)

    # 3. DBSCAN：試幾組 eps / min_samples
    # >>> 這裡的參數要自己微調，依資料尺度而定 <<<
    eps_list = [0.05, 0.1, 0.15, 0.2]    # 可以自行增加/減少
    min_samples_list = [3, 4, 5]

    dbscan_results, dbscan_df = run_dbscan_grid(X, y, eps_list, min_samples_list)

    # 4. 三種方法整體績效比較 (取 DBSCAN 中 "群數=4 且 noise 較少" 的那一組當代表)
    print("\n==== 三種分群方法績效比較（摘要） ====")
    summary_rows = []
    summary_rows.append({
        "method": res_kmeans["method"],
        "time": res_kmeans["time"],
        "SSE": res_kmeans["SSE"],
        "accuracy": res_kmeans["accuracy"],
        "entropy": res_kmeans["entropy"]
    })
    summary_rows.append({
        "method": res_agg["method"],
        "time": res_agg["time"],
        "SSE": res_agg["SSE"],
        "accuracy": res_agg["accuracy"],
        "entropy": res_agg["entropy"]
    })

    # 從 DBSCAN 結果中選一組「群數=4 且 noise 最少」的設定
    candidate = None
    for res in dbscan_results:
        if res["n_clusters"] == 4:
            if candidate is None or res["n_noise"] < candidate["n_noise"]:
                candidate = res

    if candidate is not None:
        summary_rows.append({
            "method": f"DBSCAN (eps={candidate['eps']}, ms={candidate['min_samples']})",
            "time": candidate["time"],
            "SSE": candidate["SSE"],
            "accuracy": candidate["accuracy"],
            "entropy": candidate["entropy"]
        })

    summary_df = pd.DataFrame(summary_rows,
                              columns=["method", "time", "SSE", "accuracy", "entropy"])
    print(summary_df)


if __name__ == "__main__":
    main()
