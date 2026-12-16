# Kế hoạch phân tích (soạn trước khi có kết quả E4 mới)

**Trạng thái:** ĐÃ CHỐT ngày 2026-12-16, commit trước khi chạy E4 10 seed. Mọi thay đổi sau ngày này phải ghi vào mục "Lịch sử thay đổi" kèm lý do; không sửa im lặng.

## 1. Câu hỏi

- **H1 — Ranking:** Thêm dữ liệu nguồn (CIC-IDS2017/2018) có giúp mô hình *phân biệt* benign/attack trên IoT tốt hơn chỉ dùng 2K nhãn IoT không?
- **H2 — Điểm hoạt động:** Lợi ích quan sát được ở ngưỡng 0,5 đến từ ranking tốt hơn hay chỉ từ việc đặt điểm hoạt động (ngưỡng) tốt hơn?
- **H3 — Độ bền:** Kết luận H1/H2 có giữ khi thay tỷ lệ tấn công lúc triển khai và tỷ lệ chi phí FP:FN không?
- **H4 — Chọn ngưỡng chỉ bằng ngân sách (tùy chọn, khám phá):** Chính sách ngưỡng dùng ước lượng tỷ lệ tấn công từ dữ liệu chưa gán nhãn có thu hẹp khoảng cách điểm hoạt động của H2 không? Chưa được cài đặt lúc chốt kế hoạch; nếu làm sau khi đã xem kết quả H1–H3 thì chỉ được báo cáo là **phân tích khám phá**, không phải kiểm định đã đăng ký trước.

## 2. Dữ liệu dùng để phân tích

- Kết quả hiện có (3 seed, chỉ mô tả, không kiểm định): E4 `20261004T140140Z_E4_7e2ce101`, E8 `20261004T142914Z_E8_3930da1f` trong `results_colab/`.
- Kết quả chính (sẽ chạy, seed 42–51, K = 10/50/200, nguồn 2017 và 2018):
  - `config/E4_fewshot_10seeds.json`: bản sao `config/E4_fewshot.json`, chỉ đổi seed và tắt TreeSHAP (không ảnh hưởng dự đoán).
  - `config/E8_shallow_10seeds.json`: `target_only` và `weighted_raw` với XGBoost nông (depth 3, 200 cây, learning_rate 0,05, reg_lambda 5 — như E8 cũ), làm baseline đã điều chỉnh.
- Seed 42–44 đã được xem trong lần chạy 3 seed. **Phân tích độ nhạy:** lặp lại so sánh chính chỉ trên seed 45–51 (chưa từng xem).
- Chỉ dùng holdout 40% của IoT DEV. Không đọc SUPPLEMENTARY. Trước khi phân tích, kiểm tra SHA-256 của `predictions.npz` với `manifest.json`.

## 3. Metric

Với ngưỡng t, gọi FPR(t), FNR(t) là tỷ lệ lỗi theo lớp trên holdout. Ở tỷ lệ tấn công π và chi phí c_FP, c_FN:

> **Chi phí kỳ vọng / 1.000 flow** = 1000 · [c_FP · (1 − π) · FPR(t) + c_FN · π · FNR(t)]

FPR/FNR không phụ thuộc tỷ lệ lớp, nên đổi π không cần lấy mẫu lại holdout.

| Nhóm | Metric | Vai trò |
|---|---|---|
| Ranking (H1) | AUROC; FNR tại FPR ≤ 0,1% và ≤ 1%; chi phí ở ngưỡng oracle | Đo khả năng phân biệt, không phụ thuộc ngưỡng phương pháp chọn |
| Điểm hoạt động (H2) | Chi phí ở ngưỡng 0,5; **khoảng cách = chi phí@0,5 − chi phí@oracle** | Phần chi phí mất do đặt ngưỡng |
| Tham chiếu | Chi phí của chính sách hằng (luôn benign / luôn attack); chi phí ở ngưỡng Bayes khi *biết* π | Mốc dưới và mức trần lý thuyết cho H4 |

**Ngưỡng oracle và ngưỡng Bayes-biết-π dùng thông tin holdout; chỉ dùng để chẩn đoán, không bao giờ báo cáo như kết quả của một phương pháp.**

**Metric chính:** chi phí kỳ vọng / 1.000 flow ở π = 0,9765 (tỷ lệ IoT DEV), c_FP:c_FN = 100:1 (giao thức hiện tại).

## 4. Kịch bản (H3)

π ∈ {0,10; 0,50; 0,90; 0,9765} × c_FP:c_FN ∈ {1; 10; 100}. Báo cáo toàn bộ lưới, không chỉ ô có lợi.

## 5. So sánh

- **Chính:** E4 `weighted` so với **hai** baseline: E4 `target_only` (mặc định: depth 6, 500 cây) và E8-nông `target_only` (depth 3, 200 cây), theo từng nguồn × K.
- **Phụ:** `pooled`, `self_training`, `weighted_adaptive`, `weighted_calibrated` so với E4 `target_only`; E8-nông `weighted_raw` so với E8-nông `target_only` (cùng mô hình nông).
- Ghép cặp theo seed: cùng seed thì cùng holdout và cùng nhãn IoT được chọn (kiểm tra `row_id` trùng nhau).

## 6. Thống kê

- Đơn vị độc lập là **seed**. Hiệu = phương pháp − `target_only`, tính trong từng seed.
- **3 seed:** chỉ báo cáo hiệu trung bình và số seed mà phương pháp tốt hơn (ví dụ 2/3). Không báo p-value (Wilcoxon với n = 3 không thể đạt p < 0,05).
- **10 seed:** Wilcoxon signed-rank hai phía; hiệu chỉnh Holm trong họ so sánh chính của mỗi baseline và mỗi metric (2 nguồn × 3 K = 6 phép); kèm khoảng tin cậy bootstrap 95% (percentile, 10.000 lần lấy mẫu lại theo seed) của hiệu trung bình. Mức ý nghĩa 0,05 sau hiệu chỉnh.

## 7. Quy tắc diễn giải (chốt trước)

- Chỉ nói "dữ liệu nguồn cải thiện ranking" khi chi phí@oracle **và** FNR@FPR cải thiện có ý nghĩa sau hiệu chỉnh Holm.
- Chỉ nói "dữ liệu nguồn giúp giảm chi phí" khi `weighted` tốt hơn có ý nghĩa so với **cả hai** baseline `target_only`; nếu chỉ thắng baseline mặc định thì ghi rõ lợi thế có thể do baseline chưa được điều chỉnh.
- Nếu kết luận ở seed 45–51 khác hướng với toàn bộ 10 seed, báo cáo cả hai và không chọn bản thuận lợi.
- Nếu chi phí@0,5 cải thiện nhưng chi phí@oracle không: kết luận "lợi ích nằm ở điểm hoạt động", không phải mô hình phân biệt tốt hơn.
- Nếu `target_only` ngang hoặc tốt hơn: báo cáo như kết quả chính, không bỏ đi.
- Không chọn ngưỡng, α hay siêu tham số theo holdout; không bỏ seed; không đổi metric chính sau khi xem kết quả.

## 8. Giới hạn đã biết

- Split phân tầng theo dòng, không theo thiết bị/phiên/thời gian.
- 7 đặc trưng ghép theo tên lệch ngữ nghĩa (độ dài payload so với độ dài khung gói; `Drate` toàn 0 ở IoT; `Rate` và `Srate` có phân vị giống hệt).
- Chi phí 100:1 là giả định của người làm thí nghiệm.

## Lịch sử thay đổi

- 2026-12-08: bản nháp đầu.
- 2026-12-16 (trước khi chạy, vẫn là bản nháp nên chưa tính là thay đổi sau chốt): thu hẹp phạm vi vì còn khoảng 5 ngày — K = 10/50/200 thay cho 6 mức; thêm baseline `target_only` nông làm so sánh chính; H4 chuyển thành tùy chọn/khám phá; thêm phân tích độ nhạy seed 45–51; Holm còn 6 phép mỗi họ. Chốt kế hoạch.
