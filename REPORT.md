# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), giữ nguyên cho baseline và mọi vòng train; cấu hình train theo notebook: 50 epoch, `imgsz=640`, `freeze=23`.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh test; `car` 77 box, `truck` 7 box, `pedestrian` 9 box (tổng 93 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: tôi chạy `python3 tools/al.py init --seed 42` và giữ nguyên danh sách gợi ý. Lý do là danh sách này trải đều các đoạn ghi, các ảnh cùng đoạn cách nhau ít nhất 3 giây, nên tập train đầu có nhiều cảnh khác nhau trước khi model bắt đầu chọn theo độ bất định.
- **Quy ước tôi tự thêm khi gán nhãn**: không có quy ước riêng ngoài `docs/GUIDELINE.md`; tôi áp dụng cùng một cách hiểu cho test và mọi vòng train, kể cả các ca khó như pickup/van, người dắt xe và box sát mép ảnh.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.302 | 0.510 | 0.538 | 0.524 | 0.535 | 0.323 | 0.046 |
| round0 | 20 | 0.225 | 0.405 | 0.366 | 0.384 | 0.299 | 0.252 | 0.125 |
| round1 | 35 | 0.320 | 0.422 | 0.409 | 0.415 | 0.404 | 0.548 | 0.009 |
| round2 | 50 | 0.284 | 0.430 | 0.462 | 0.446 | 0.453 | 0.398 | 0.000 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 55 / 7 / 1 / 11 / 3 | `d19_258.jpg` (uncertainty 0.9305, 7 box conf≥0.05), `d19_008.jpg` (0.9192, 10), `d19_129.jpg` (0.9098, 11). Model phân vân vì có nhiều detection confidence gần 0.5 trên cảnh nhiều xe; tôi phải rà lại box trùng, lớp `car`/`truck` và box dưới 16 px. |
| round2 | 15/15 | 16 / 23 / 0 / 16 / 8 | `d19_127.jpg` (uncertainty 0.9465, 7 box conf≥0.05), `d19_089.jpg` (0.8833, 9), `d19_271.jpg` (0.8713, 7). Pre-label vẫn còn nhiều box cần chỉnh, thêm hoặc xóa; tôi xóa các box quá nhỏ và bổ sung vật bị sót. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: sau round2, mAP50 là 0.284, thấp hơn baseline COCO (0.302) và thấp hơn round1 (0.320). AP50 `car` tăng dần qua các vòng train (round0 0.299, round1 0.404, round2 0.453) nhưng vẫn dưới baseline (0.535). AP50 `truck` đạt đỉnh ở round1 (0.548) rồi giảm còn 0.398 ở round2, vẫn cao hơn baseline (0.323). AP50 `pedestrian` giảm mạnh: baseline 0.046, round0 0.125, round1 0.009, round2 0.000.
- Lớp cải thiện nhiều nhất theo từng chặng là `truck` từ round0 lên round1 (0.252 → 0.548), nhưng `truck` giảm lại ở round2. Lớp kém nhất và không ổn định là `pedestrian`: AP50 = 0 ở round2 dù baseline COCO còn 0.046. Một nguyên nhân là nhãn train tích lũy đến round2 lệch hẳn về `car` (khoảng 151 box `car`, 14 `truck`, 11 `pedestrian`), trong khi test chỉ có 9 box `pedestrian` nên AP50 của lớp này rất nhạy; round2 lại thêm nhiều box `car` (50 box) nên model có xu hướng thiên về `car` và bỏ sót người.
- **Lỗi theo ID ảnh**: ví dụ bỏ sót ở `d19_266.jpg` — model chỉ bắt được một xe `car` bên trái, còn bỏ sót cụm `car` ở giữa và 4 `pedestrian` nhỏ ở bên phải; giả thuyết là các vật ở xa, nhỏ và dày đặc nên confidence thấp hoặc box bị lệch/gộp. Ví dụ nhận nhầm/ranh giới ở `d19_253.jpg` — `car` GT có dự đoán `car` conf 0.833 nhưng IoU chỉ khoảng 0.489 (<0.5) nên bị tính cả FN lẫn FP; các `pedestrian` GT rất hẹp bị dự đoán lệch xuống dưới (IoU khoảng 0.23–0.31). Giả thuyết là với box nhỏ, lệch vài pixel đã làm IoU xuống dưới 0.5, nên lỗi localization nhỏ bị phạt kép.
- Ảnh model chọn khác ảnh tôi tự chọn ở vòng 0 ở chỗ: vòng 0 dùng seed 42 để trải đều đoạn ghi, còn từ round1 model chọn theo độ bất định nên tập trung vào ảnh có nhiều box confidence gần 0.5, thường là cảnh đông xe/che khuất; mục tiêu là khai thác lỗi hiện tại hơn là phủ đều không gian dữ liệu.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi, nên kết quả rất nhạy với vài ảnh khó; chênh lệch mAP50 khoảng 0.02–0.04 giữa các vòng có thể không đủ để kết luận chắc chắn. Bộ test cũng mất cân bằng lớp (`pedestrian` chỉ 9 box), khiến AP50 của `pedestrian` biến động mạnh.
- Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc; round3 tự chọn không cộng điểm. Model đã chọn sẵn 15 ảnh cho round3 (`selections/round3.txt`, `prelabels/round3.xml`) nhưng tôi không train thêm. Nếu có thêm hai giờ, tôi sẽ gán round3 để kiểm tra active learning có cứu được `pedestrian`/`truck` hay không, rồi báo cáo trung thực kể cả khi mAP50 giảm.
