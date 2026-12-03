# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- Weight khởi tạo là `yolo26n.pt`, tôi dùng weight này cho baseline và tất cả các vòng train. Config train trong notebook: 50 epoch, ảnh 640, freeze 23.
- Bộ test có 30 ảnh. Số box theo lớp: `car` 77, `truck` 7, `pedestrian` 9.
- Vòng 0 tôi chạy `python3 tools/al.py init --seed 42` rồi giữ nguyên danh sách gợi ý. Mình giữ vậy vì ảnh được chia đều các đoạn ghi và ảnh cùng đoạn cách nhau ít nhất 3 giây, nên dữ liệu đầu vào đỡ bị trùng một chỗ.
- Tôi không đặt quy ước riêng, chỉ làm theo `docs/GUIDELINE.md` cho cả test và train.

## 2. Kết quả từng phase

Bảng này lấy từ `results/summary.md`.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.302 | 0.510 | 0.538 | 0.524 | 0.535 | 0.323 | 0.046 |
| round0 | 20 | 0.225 | 0.405 | 0.366 | 0.384 | 0.299 | 0.252 | 0.125 |
| round1 | 35 | 0.320 | 0.422 | 0.409 | 0.415 | 0.404 | 0.548 | 0.009 |
| round2 | 50 | 0.284 | 0.430 | 0.462 | 0.446 | 0.453 | 0.398 | 0.000 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 55 / 7 / 1 / 11 / 3 | `d19_258.jpg` (uncertainty 0.9305, 7 box conf≥0.05), `d19_008.jpg` (0.9192, 10), `d19_129.jpg` (0.9098, 11). Mấy ảnh này model không chắc vì có nhiều box confidence gần 0.5 trên cảnh nhiều xe; tôi phải xem lại box trùng, sai lớp và box dưới 16 px. |
| round2 | 15/15 | 16 / 23 / 0 / 16 / 8 | `d19_127.jpg` (uncertainty 0.9465, 7 box conf≥0.05), `d19_089.jpg` (0.8833, 9), `d19_271.jpg` (0.8713, 7). Pre-label vẫn còn nhiều box phải sửa; tôi xóa box quá nhỏ và thêm vật bị sót. |

## 4. Phân tích

- Sau round2, mAP50 là 0.284, thấp hơn baseline COCO (0.302) và thấp hơn round1 (0.320). AP50 `car` tăng dần qua các vòng (0.299 → 0.404 → 0.453) nhưng vẫn chưa bằng baseline (0.535). AP50 `truck` tốt nhất ở round1 (0.548) rồi giảm còn 0.398 ở round2. AP50 `pedestrian` tệ nhất: baseline 0.046, round0 0.125, round1 0.009, round2 0.000.
- `truck` là lớp tăng mạnh nhất từ round0 lên round1 nhưng lại giảm ở round2. `pedestrian` là lớp kém nhất và không ổn định. Có lẽ do nhãn train tích lũy nghiêng về `car` (khoảng 151 box `car`, 14 `truck`, 11 `pedestrian`), trong khi test chỉ có 9 box `pedestrian` nên điểm lớp này rất dễ nhảy. Round2 lại thêm nhiều box `car` (50 box) nên model càng quen với xe hơi và bỏ sót người hơn.
- Ví dụ bỏ sót: `d19_266.jpg` model chỉ bắt được một xe `car` bên trái, còn sót cụm `car` ở giữa và mấy `pedestrian` nhỏ bên phải. Có lẽ vì vật ở xa, nhỏ và đứng gần nhau nên model không chắc.
- Ví dụ nhận nhầm/ranh giới: `d19_253.jpg` có box `car` dự đoán conf 0.833 nhưng IoU chỉ khoảng 0.489 (<0.5) nên bị tính cả sót lẫn nhận nhầm; mấy `pedestrian` bị dự đoán lệch xuống dưới, IoU chỉ khoảng 0.23–0.31. Với box nhỏ, lệch vài pixel là đủ rớt ngưỡng 0.5.
- Ảnh model chọn khác ảnh tôi chọn ở vòng 0 ở chỗ: vòng 0 tôi để seed chia đều đoạn ghi, còn từ round1 model chọn ảnh có nhiều box confidence gần 0.5, tức chỗ model đang không chắc, thường là cảnh đông xe hoặc bị che.

## 5. Giới hạn

- Test chỉ có 30 ảnh từ ba đoạn ghi, nên vài ảnh khó có thể làm kết quả nhảy mạnh; chênh mAP50 khoảng 0.02–0.04 giữa các vòng chưa chắc đã có nghĩa. Test cũng ít `pedestrian` (9 box) nên AP50 lớp này dễ biến động.
- Tôi dừng sau round2 vì đã làm đủ hai vòng bắt buộc; round3 tự chọn không cộng điểm. Model đã chọn sẵn 15 ảnh cho round3 (`selections/round3.txt`, `prelabels/round3.xml`) nhưng tôi không train thêm. Nếu có thêm hai giờ, tôi sẽ gán round3 để xem active learning có giúp `pedestrian`/`truck` khá hơn không, rồi báo cáo thẳng cả khi điểm giảm.
