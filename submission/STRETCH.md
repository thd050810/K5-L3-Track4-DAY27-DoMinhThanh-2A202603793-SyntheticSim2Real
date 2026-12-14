# Stretch · Lab Day 27

Chạy từ gốc repo (sau `python run.py gen-data`): `python stretch/tune_trust.py; python stretch/hard_mining.py`.

## ST1 · Chỉnh ngưỡng Label Trust (`stretch/tune_trust.py`)

Quét lưới `min_iou` và `min_score` từ 0,30 đến 0,80 (bước 0,05) trên tập kiểm tay; chọn cấu hình giữ nhiều mẫu nhất với precision ≥ 0,98.

- Cả 121/121 cặp đều đạt precision ≥ 0,98. Cấu hình chọn trùng mặc định (0,60; 0,55): giữ 461, 43 mẫu kiểm tay được giữ, precision 1,000, recall loại mẫu bẩn 1,000.
- Recall đêm mưa ở CP5 không đổi: 0,967 → 0,967 (α = 0,30).

Kết luận: chỉnh ngưỡng không đem lại gì trên dữ liệu này; lỗi tách biệt rõ nên ngưỡng trong dải quét hầu như không đóng vai trò. Không nên suy ra điều đó cho dữ liệu thật.

## ST2 · Hard mining (`stretch/hard_mining.py`)

Giữ 364/728 mẫu tổng hợp khó nhất theo `|p − 0,5|` của `v1`, so với 50 % ngẫu nhiên (trung bình 20 seed). Tỷ lệ lớp dương: khó 0,503, cả pool 0,486.

| α | Ngẫu nhiên: recall ĐM / F1 ĐM / F1 ngày | Khó: recall ĐM / F1 ĐM / F1 ngày |
|---|---|---|
| 0,00 | 0,667 / 0,690 / 0,967 | 0,667 / 0,690 / 0,967 |
| 0,10 | 0,918 / 0,926 / 0,956 | 0,883 / 0,906 / 0,961 |
| 0,20 | 0,947 / 0,956 / 0,946 | 0,933 / 0,949 / 0,950 |
| 0,30 | 0,967 / 0,970 / 0,935 | 0,950 / 0,958 / 0,945 |
| 0,45 | 0,967 / 0,974 / 0,927 | 0,967 / 0,967 / 0,933 |
| 0,65 | 0,988 / 0,985 / 0,895 | 0,967 / 0,975 / 0,915 |
| 0,85 | 1,000 / 0,992 / 0,846 | 1,000 / 0,992 / 0,876 |

Kết luận: cùng ngân sách, hard mining không hơn chọn ngẫu nhiên ở đêm mưa (hơi thấp hơn khi α 0,1–0,3), nhưng giữ F1 ban ngày tốt hơn ở mọi α > 0.
