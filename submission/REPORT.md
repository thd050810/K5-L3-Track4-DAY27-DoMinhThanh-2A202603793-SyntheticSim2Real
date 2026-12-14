# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603793
- **Họ và tên:** Do Minh Thanh
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa trên kiểm định sẽ tăng ảo: khung cùng cảnh có chung đặc trưng nền nên mô hình nhận ra cảnh đã thấy thay vì học tín hiệu đêm mưa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng ít hoặc thất thường vì nhãn ảo giác, hộp lệch và vật ma làm bẩn lớp dương; ban ngày giảm nhẹ. Mẫu rò rỉ từ kiểm định còn làm số đo đẹp giả. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Bản sao không thêm thông tin; ESS theo Kish nhỏ hơn nhiều so với 360 mẫu độc lập và mô hình dễ học thuộc 24 khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log đêm mưa thật (Targeted DR) tốt hơn; nhiễu rộng 78 % / ±340 % xoá mất tín hiệu lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Recall đêm mưa có thể vẫn cao nhưng precision và F1 `day_clear` trên kiểm định thật giảm (FPR ban ngày tăng); đó là chỉ số cần canh. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,967, đêm mưa `night_rain` = 0,667, `macro_recall` = 0,883.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,955, độ thổi phồng `optimism_gap` = +0,288.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): `overall` (recall 0,905, F1 0,913, n = 612) bị `day_clear` chi phối (360/612 mẫu), nên nhóm đêm mưa (120 mẫu) chỉ đạt recall 0,667, precision 0,714 vẫn bị lấp. Chia theo khung đưa 432/432 khung kiểm định vào cảnh đã có trong tập huấn luyện (216 cảnh dùng chung), mô hình nhận ra nền cảnh cũ nên recall đêm mưa lên 0,955. Cả hai cách nhìn đều che sự cố; phải xem theo lát cắt trên bản chia theo cảnh.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Lô thô, chưa kiểm chứng nhãn. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 179 (thiếu vật 59, lệch hộp 59, vật ma 61); còn 461 (giữ 72,0 %) | Precision mẫu sạch trên tập kiểm tay = 1,000 (43 mẫu kiểm tay được giữ; recall loại mẫu bẩn 1,000; nhiễu còn lại 0) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 140 (rò rỉ val 27, trùng lặp 113); còn 321 | Gần 30 % số mẫu đã qua cổng nhãn vẫn là trùng hoặc rò rỉ. Dưới ngân sách 140, chọn theo độ bất định giữ được 140 mẫu. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,3 | So với số lượt danh nghĩa = 852 lượt, tức chỉ khoảng 25 % (852 mẫu độc lập thì ESS = 852). Lặp khung không thêm thông tin. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,226, khoảng cách chuẩn L2 `mean_l2_gap` = 10,15.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): 

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày | macro_recall |
|---|---|---|---|---|
| `real_only` | 0,667 | 0,967 | 0,967 | 0,883 |
| `raw_sim` | 0,617 | 0,561 | 0,623 | 0,747 |
| `wide_dr` | 0,833 | 0,961 | 0,966 | 0,940 |
| `targeted_dr` | 0,967 | 0,944 | 0,939 | 0,932 |

Sim thô làm hỏng cả hai nhóm; `targeted_dr` cho đêm mưa cao nhất, đổi lại ban ngày giảm khoảng 2–3 điểm.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,30; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,65 và 0,85 (F1 ban ngày 0,899 và 0,852, dưới sàn 0,927 = 0,967 − 0,04) (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,60 (FPR ban ngày = 0,039), sai số hiệu chuẩn `ECE` = 0,044 (tại α*).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = recall 0,667, F1 ban ngày = 0,967.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = recall 0,667, F1 ban ngày = 0,757.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = recall 0,967, F1 ban ngày = 0,934 (ngưỡng 0,5; sau hiệu chuẩn ngưỡng 0,6, `candidate_v2.json` ghi đêm mưa recall 0,950 / F1 0,966, ban ngày precision 0,960 / F1 0,944).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Đường này tăng đều theo α (0,643 → 0,964) vì tập kiểm tra cùng nguồn với dữ liệu trộn vào: nó thưởng cho việc khớp ảnh sinh. Dùng nó sẽ chọn α = 0,85, trong khi trên tập thật F1 ban ngày chỉ còn 0,852.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? 
  - `B1` (`starter/audit.py`, `optimism_gap`): đảo dấu (honest − leaky), rò rỉ hiện thành số âm, trông như vô hại.
  - `B2` (`starter/label_trust.py`, `box_area`): không chặn cạnh âm, hộp suy biến có diện tích âm hoặc dương giả, làm sai IoU và cổng nhãn.
  - `B3` (`starter/sim_adapt.py`, `channel_mean_std`): lấy mean/std toàn ma trận thay vì từng kênh, Targeted DR căn sai thống kê.
  - `B4` (`starter/mixing.py`, `expected_calibration_error`): trung bình các bin không trọng số theo số mẫu, bin vài mẫu chi phối ECE.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): 
  1. Đúng: recall đêm mưa 0,667 → 0,955 khi chia theo khung (gap +0,288).
  2. Lệch: trộn thô α = 0,30 không tăng đêm mưa (vẫn 0,667); F1 ban ngày giảm mạnh 0,967 → 0,757, không phải “giảm nhẹ”.
  3. Đúng: ESS 215 so với 852 lượt danh nghĩa. Số đo cũng cho thấy tập huấn luyện có 12 khung đêm mưa (×15 = 180), không phải 24 như đề bài dự đoán nêu.
  4. Đúng phần xếp hạng (`targeted_dr` 0,967 > `wide_dr` 0,833), sai phần “xoá mất tín hiệu”: nhiễu rộng vẫn tốt hơn `real_only`, ban ngày 0,961.
  5. Đúng: tại α = 0,85, recall đêm mưa 1,000 nhưng F1 ban ngày 0,852.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: (1) đánh giá trên tập đêm mưa thật mới, khác cảnh và khác ngày ghi, chưa dùng để chọn α hay ngưỡng (hiện α và ngưỡng được chọn trên chính tập val nên số đo lạc quan); (2) lặp nhiều seed và khoảng tin cậy bootstrap theo cảnh cho từng lát cắt; (3) theo dõi `night_clear` recall (0,90) và `day_occluded` recall (0,917); (4) chạy shadow mode, đặt cổng: F1 ban ngày không tụt quá 4 %, ECE ≤ 0,06.
