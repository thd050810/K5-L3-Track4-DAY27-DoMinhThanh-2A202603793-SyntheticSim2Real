"""ST1: quét (min_iou, min_score) trên 60 mẫu kiểm tay, giữ precision >= 0.98 và nhiều mẫu nhất."""
from common import G, label_trust, selected_row, sweep, synth_pool

DEFAULT = (0.60, 0.55)


def evaluate(min_iou, min_score):
    keep, report = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    q = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
    return {"min_iou": min_iou, "min_score": min_score, "kept": report["kept"], **q}


grid = [evaluate(i / 100, s / 100) for i in range(30, 85, 5) for s in range(30, 85, 5)]
ok = [r for r in grid if r["clean_precision_kept"] >= 0.98]
assert ok, "không cặp ngưỡng nào đạt precision 0.98"
# Hoà số mẫu giữ lại: chọn cặp gần mặc định nhất (ít nới lỏng ngoài tập kiểm tay).
best = min(ok, key=lambda r: (-r["kept"], abs(r["min_iou"] - DEFAULT[0]) + abs(r["min_score"] - DEFAULT[1])))
base = evaluate(*DEFAULT)
assert best["clean_precision_kept"] >= 0.98 and best["kept"] >= base["kept"]

for name, cfg in (("mặc định", base), ("hiệu chỉnh", best)):
    row = selected_row(sweep(*synth_pool(min_iou=cfg["min_iou"], min_score=cfg["min_score"])))
    print(name, cfg)
    print("   CP5:", row)
print("số cặp đạt precision:", len(ok), "/", len(grid))
