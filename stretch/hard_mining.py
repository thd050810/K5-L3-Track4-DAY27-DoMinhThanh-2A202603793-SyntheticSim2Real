"""ST2: giữ 50% mẫu tổng hợp gần biên quyết định của det-v1, so với chọn ngẫu nhiên 50% (cùng ngân sách)."""
import numpy as np

from common import ALPHAS, X_tr, y_tr, sweep, synth_pool, train_detector_head

SEEDS = range(20)  # đường ngẫu nhiên là trung bình 20 seed

X, y = synth_pool()
k = len(y) // 2
dist = np.abs(train_detector_head(X_tr, y_tr).predict_proba(X) - 0.5)
hard = np.argsort(dist, kind="stable")[:k]
assert len(hard) == k and dist[hard].max() <= np.delete(dist, hard).min()

hard_rows = sweep(X[hard], y[hard])
random_runs = []
for seed in SEEDS:
    idx = np.random.default_rng(seed).choice(len(y), k, replace=False)
    random_runs.append(sweep(X[idx], y[idx]))

print(f"pool={len(y)} giữ={k} lớp dương: hard={y[hard].mean():.3f} pool={y.mean():.3f}")
print("alpha | random: nr_recall nr_f1 day_f1 | hard: nr_recall nr_f1 day_f1")
for i, a in enumerate(ALPHAS):
    cols = ("night_rain_recall", "night_rain_f1", "day_clear_f1")
    rnd = " ".join(f"{np.mean([run[i][c] for run in random_runs]):.3f}" for c in cols)
    hrd = " ".join(f"{hard_rows[i][c]:.3f}" for c in cols)
    print(f"{a:.2f} | {rnd} | {hrd}")
