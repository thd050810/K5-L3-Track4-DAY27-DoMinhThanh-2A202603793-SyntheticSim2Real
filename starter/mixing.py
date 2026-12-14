"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np
from lib.model import train_detector_head

from starter.audit import slice_metrics
from starter.curation import dedup_and_decontaminate
from starter.label_trust import filter_label_trust
from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(np.sum(m) / n * abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(np.sum(errs))


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """

    if not 0.0 <= alpha <= 0.95:
        raise ValueError(f"alpha phải nằm trong [0, 0.95], nhận {alpha}")
    n_r, n_s = len(real_y), len(synth_y)
    if alpha <= 0.0 or n_s == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_r, dtype=float)
    w = np.concatenate([np.full(n_r, 1.0 - alpha), np.full(n_s, alpha * n_r / n_s)])
    return np.vstack([real_X, synth_X]), np.concatenate([real_y, synth_y]), w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """

    guard = lambda r: r.get("day_clear_f1", r["day_clear_recall"])
    rows = sorted(sweep_rows, key=lambda r: r["alpha"])
    base = rows[0]
    floor_f1 = guard(base) - max_day_drop
    eligible = [r for r in rows if guard(r) + 1e-12 >= floor_f1
                and r["day_clear_recall"] + 1e-12 >= base["day_clear_recall"] - max_day_drop]
    best = eligible[0]
    for r in eligible[1:]:
        if r["night_rain_recall"] > best["night_rain_recall"] + 1e-9:
            best = r
    ok = [r["alpha"] for r in eligible]
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": guard(base),
        "min_allowed_day_clear_f1": floor_f1,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": guard(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": ok,
        "rejected_alphas": [r["alpha"] for r in rows if r["alpha"] not in ok],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """

    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    s = np.asarray(slice_ids).ravel()
    rows = []
    for th in (round(0.15 + 0.05 * i, 2) for i in range(15)):
        pred = p >= th
        nr = s == 3
        tp = int(np.sum(pred & nr & (y == 1)))
        fp = int(np.sum(pred & nr & (y == 0)))
        fn = int(np.sum(~pred & nr & (y == 1)))
        neg = (s == 0) & (y == 0)
        rows.append({
            "threshold": th,
            "night_rain_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "night_rain_recall": tp / (tp + fn) if tp + fn else 0.0,
            "day_clear_fpr": float(pred[neg].mean()) if neg.any() else 0.0,
        })
    ok = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr]
    if not ok:
        low = min(r["day_clear_fpr"] for r in rows)
        ok = [r for r in rows if r["day_clear_fpr"] == low]
    top = max(r["night_rain_f1"] for r in ok)
    return min((r for r in ok if r["night_rain_f1"] >= top - 1e-9), key=lambda r: abs(r["threshold"] - 0.5))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # 1. Dữ liệu AI sinh: cổng tin cậy nhãn, rồi khử trùng và khử rò rỉ so với val thật.
    keep, _ = filter_label_trust(gen_pack)
    keep, _ = dedup_and_decontaminate(gen_pack["emb"], keep, real_val_X)
    gen_X, gen_y = gen_pack["emb"][keep], gen_pack["label"][keep]
    # 2. Sim: bỏ khung hỏng, căn về miền đêm mưa thật bằng Targeted DR.
    sim_X, sim_y, _ = sanitize_sim_pool(sim_embs, sim_labels)
    if len(sim_y):
        sim_X = apply_targeted_dr(sim_X, estimate_real_gap(sim_X, real_unlabeled_nr), seed=0)
    synth_X = np.vstack([gen_X, sim_X])
    synth_y = np.concatenate([gen_y, sim_y])

    # 3. Chọn alpha và ngưỡng trên val thật, theo cùng kiểu phạt: F1 đêm mưa - tụt F1 ban ngày - ECE.
    day = real_val_slices == 0
    best = base_day_f1 = None
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.45, 0.65, 0.85):
        head = train_detector_head(*make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha))
        prob = head.predict_proba(real_val_X)
        cal = calibrate_decision_threshold(real_val_y, prob, real_val_slices)
        day_f1 = slice_metrics(real_val_y[day], prob[day], real_val_slices[day], cal["threshold"])["overall"]["f1"]
        base_day_f1 = day_f1 if base_day_f1 is None else base_day_f1
        score = (cal["night_rain_f1"] - 12.0 * max(0.0, base_day_f1 - 0.025 - day_f1)
                 - 5.0 * max(0.0, expected_calibration_error(real_val_y, prob) - 0.06))
        if best is None or score > best[0] + 1e-9:
            best = (score, head, cal["threshold"])
    return {"w": best[1].w, "b": best[1].b, "threshold": best[2]}
