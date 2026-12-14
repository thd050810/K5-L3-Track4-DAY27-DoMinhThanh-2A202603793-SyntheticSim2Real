"""Phần dùng chung cho ST1/ST2: nạp gói dữ liệu cá nhân và dựng lại pipeline CP5 của run.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)  # như run.py
MAX_DAY_DROP = 0.04

pack = load_pack(ROOT / "data" / "my_data")
R, G, S = pack.real, pack.gen, pack.sim
_va = R["honest_val_mask"].astype(bool)
X_tr, y_tr = R["emb"][~_va], R["label"][~_va]
X_va, y_va, sl_va = R["emb"][_va], R["label"][_va], R["slice_id"][_va]

_sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
sim_X = sim_adapt.apply_targeted_dr(
    _sim_X, sim_adapt.estimate_real_gap(_sim_X, R["unlabeled_night_rain_emb"]), seed=12)


def synth_pool(**trust_thresholds):
    """gen đã lọc + khử trùng, ghép sim đã Targeted DR."""
    keep, _ = label_trust.filter_label_trust(G, **trust_thresholds)
    keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    return np.vstack([G["emb"][keep], sim_X]), np.concatenate([G["label"][keep], sim_y])


def sweep(synth_X, synth_y):
    rows = []
    for a in ALPHAS:
        head = train_detector_head(*mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, a))
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)["per_slice"]
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["night_rain"]["recall"],
            "night_rain_f1": sm["night_rain"]["f1"],
            "day_clear_recall": sm["day_clear"]["recall"],
            "day_clear_f1": sm["day_clear"]["f1"],
        })
    return rows


def selected_row(rows):
    best = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)["selected_alpha"]
    return next(r for r in rows if r["alpha"] == best)
