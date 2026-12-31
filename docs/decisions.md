# Quyết định và trạng thái dự án

## A. Giao thức thí nghiệm (chép nguyên mục 3 của Kế hoạch hợp nhất v2.0)

## 3. Giao thức đã chốt (D1–D23)

Đây là hợp đồng công bằng giữa mọi thí nghiệm. Giá trị \[KHỞI ĐIỂM\] chỉ được chỉnh ở W2–W3 bằng cs\_val\_tune rồi đóng băng (D23).

### 3.1 Bảng quyết định

| ID | Quyết định | Nội dung |
| --- | --- | --- |
| D1 | Phạm vi, tier \[CHỐT\] | Mã 1.1 là trục chính; P0 luôn làm, P1 mặc định theo đuổi, P2 chỉ khi P0 và P1 đã có bằng chứng (1.5) |
| D2 | Mô hình \[CHỐT\] | Chính: deeplabv3p\_r50 (smp.DeepLabV3Plus resnet50, output stride 16), unet\_r34 (smp.Unet resnet34), segformer\_b1 (HF nvidia/mit-b1). Nhẹ: segformer\_b0 (nvidia/mit-b0), deeplabv3p\_mnv2 (smp mobilenet\_v2). P2: segformer\_b2 |
| D3 | Tách dữ liệu, chống rò rỉ \[CHỐT\] | Cityscapes train chia theo thành phố (không chia ngẫu nhiên theo ảnh vì khung hình cùng thành phố rất giống nhau) thành cs\_train\_core (≈ 90%) và cs\_val\_tune (≥ 9%, seed 42, lưu danh sách). BDD train: bdd\_val\_tune = 500 ảnh ngẫu nhiên (seed 42), bdd\_train\_core = phần còn lại; bdd\_train\_unlab = toàn bộ ảnh train BDD bỏ nhãn. Mọi mô hình báo cáo chỉ huấn luyện trên *\_train\_core. cs\_val và bdd\_val chỉ để đo báo cáo cuối, không dùng chọn gì. Tập test của hai bộ không dùng. Danh sách ảnh ở data/splits/*.txt và được commit |
| D4 | Độ phân giải \[CHỐT\] | Cityscapes 2048×1024 → 1024×512 (×0.5). BDD 1280×720 → 1024×576 (×0.8), giữ tỉ lệ 16:9, không ép về 2:1. Cả hai kích thước chia hết cho 32 nên không cần pad khi đánh giá. Ảnh resize INTER\_AREA, nhãn INTER\_NEAREST, tiền xử lý một lần (4.4). Đánh giá toàn ảnh nền, một tỉ lệ, không lật, nhãn so ở độ phân giải nền (không phải ảnh gốc); vì vậy mIoU không so trực tiếp với bảng xếp hạng chính thức (ghi trong báo cáo). Hệ quả: scale-up >1 khi augmentation lấy từ ảnh đã thu nhỏ nên chi tiết kém ảnh gốc |
| D5 | Augmentation \[CHỐT cấu trúc, KHỞI ĐIỂM tham số\] | Mức nhẹ (mọi baseline): scale ngẫu nhiên 0.5–2.0 → chuẩn hóa → crop 512×512 (pad ảnh 0 sau chuẩn hóa, pad nhãn 255) → lật ngang 0.5 → jitter màu nhẹ (độ sáng, tương phản, bão hòa ±0.2). Mức mạnh (chỉ UDA-P1): jitter ±0.5, gamma 0.6–1.6, blur, nhiễu Gauss, mô phỏng sương/mưa/tối (mỗi loại xác suất 0.2) cộng FDA. Chuẩn hóa mean/std ImageNet; ảnh đọc bằng OpenCV phải đổi BGR→RGB |
| D6 | Hàm mất mát \[CHỐT\] | Cross-entropy, ignore\_index=255, tính trên logit đã upsample bilinear về kích thước ảnh vào, cùng một đường code cho cả 3 mô hình (SegFormer xuất logit 1/4 độ phân giải). Tự tính loss: không truyền labels cho HuggingFace. Dice/OHEM chỉ ở E7 |
| D7 | Tối ưu \[KHỞI ĐIỂM\] | AdamW, weight decay 0.01; lịch poly power 0.9 về gần 0; warm-up tuyến tính 500 iter (5% N nếu N < 10.000); AMP fp16 + GradScaler; clip gradient 1.0; batch hiệu dụng 8 (OOM: batch 4 × tích lũy 2). LR xuất phát: SegFormer encoder 6e-5, decoder 6e-4; CNN encoder 1e-4, decoder 1e-3. Mini-sweep ×0.5, ×1, ×2 trên cs\_val\_tune (≤ 3 mức/mô hình, mỗi mức 4.000 iter hoặc 25% N, lấy giá trị nhỏ hơn). Mọi ngoại lệ LR ghi trong configs và báo cáo |
| D8 | Ngân sách N\_iter \[KHỞI ĐIỂM\] | Một giá trị N\_iter chung cho 3 mô hình chính, mặc định 16.000 (≈ 48 epoch cs\_train\_core ở batch 8); phương án giảm 8.000. Chốt ở W2-08 từ đo thực (7.2). Oracle dùng cùng N; finetune UDA dùng N/2 |
| D9 | Khởi tạo \[CHỐT\] | Encoder khởi tạo ImageNet cho mọi mô hình; decoder/head ngẫu nhiên |
| D10 | Seed \[CHỐT\] | Seed 42 cho mọi run chính. Thêm seed 43, 44 cho segformer\_b0 để ước lượng nhiễu huấn luyện. GPU không hoàn toàn tất định: ghi “seed cố định”, không ghi “tất định” |
| D11 | Chọn checkpoint \[CHỐT\] | Luôn dùng checkpoint cuối (last) của lịch cố định. Không có “best on val”. cs\_val\_tune/bdd\_val\_tune chỉ để theo dõi phân kỳ, chọn LR và chọn mô hình đại diện |
| D12 | Metric \[CHỐT\] | Cộng dồn ma trận nhầm lẫn 19×19 trên cả tập rồi mới tính IoU (không trung bình theo ảnh); bỏ pixel 255. mIoU = trung bình IoU trên các lớp có GT > 0 trong tập đang xét; ghi n\_classes\_present. Vẫn lưu IoU cả 19 lớp (lớp GT = 0 mà bị dự đoán có IoU = 0 và không vào mIoU) để tính biến thể “union > 0” offline nếu cần. Báo cáo thêm per-class IoU, pixel accuracy, mean accuracy. Công thức trong báo cáo phải viết đúng như D12 |
| D13 | Nhóm điều kiện, thống kê \[CHỐT\] | Nhóm theo weather và timeofday của BDD (và tổ hợp nếu đủ ảnh). Nhóm ≥ 100 ảnh: phân tích bình thường; 30–99 ảnh: chỉ tham khảo, bắt buộc kèm CI; < 30 ảnh: chỉ liệt kê số ảnh, không kết luận. Hợp nhất nhóm nhỏ (ví dụ rainy + snowy → adverse) quyết định ở E0, trước khi xem bất kỳ kết quả đánh giá nào, và ghi vào Phụ lục D.4. CI bootstrap 95% theo ảnh (B = 1.000, seed cố định). So sánh hai mô hình/cấu hình trên cùng tập dùng paired bootstrap của hiệu mIoU; khoảng chứa 0 → ghi “chưa phân biệt được”. Chênh lệch giữa hai run một seed còn phải lớn hơn độ lệch chuẩn qua seed đo trên segformer\_b0 (chỉ làm tham chiếu) mới nêu là có ý nghĩa |
| D14 | Quy tắc UDA \[CHỐT\] | Không dùng nhãn BDD (train hay val) để chọn checkpoint, siêu tham số, ngưỡng. Tham số UDA đặt trước (6.6), dùng checkpoint cuối. Quét độ nhạy (β của FDA, tỉ lệ giữ nhãn giả) chỉ là phân tích, không thay số của kết quả chính. Nhãn BDD train chỉ dùng cho Oracle và chẩn đoán kết quả âm (ghi rõ trong báo cáo) |
| D15 | Mô hình đại diện cho UDA \[CHỐT\] | SegFormer-B1 và một CNN: CNN có mIoU cao hơn trên cs\_val\_tune (không phải cs\_val) giữa deeplabv3p\_r50 và unet\_r34; kỳ vọng DeepLabv3+ nhưng phải theo số đo. Ghi vào Phụ lục D.4 |
| D16 | Oracle và Gap closed \[CHỐT\] | Oracle = huấn luyện trên bdd\_train\_core có nhãn, cùng N và công thức như E1, bắt buộc cho 2 mô hình đại diện (P1), mô hình thứ 3 là P2. Hướng ngược BDD → Cityscapes: chỉ zero-shot từ Oracle. Gap closed (%) = (mIoU\_DA − mIoU\_source) / (mIoU\_oracle − mIoU\_source) × 100 trên bdd\_val, cùng mô hình; nếu mẫu số ≤ 0 hoặc < 1 điểm mIoU thì ghi n/a. Gap closed âm là kết quả hợp lệ |
| D17 | Lưu kết quả, sinh bảng \[CHỐT\] | Mỗi lần đánh giá lưu summary.json, per\_image\_confusion (N×19×19) và per\_image\_confusion\_band (ma trận nhầm lẫn chỉ tính pixel trong dải biên 4 px, 5.4); nhóm điều kiện, bootstrap, IoU lớp an toàn, phân tích biên đều tính offline từ đó, không chạy lại suy luận. Mọi bảng/hình cho báo cáo, slide, video do analysis/make\_tables.py và make\_figures.py sinh từ results/master.csv; cấm nhập tay số |
| D18 | Đo hiệu năng \[CHỐT\] | Batch 1, đầu vào (1,3,512,1024), warm-up 50, đo 200 lần, 3 lượt độc lập, torch.cuda.synchronize() trước và sau mỗi lần, báo cáo trung vị và p95, FP32 và FP16; thời gian gồm forward + upsample logit về kích thước đầu vào (cùng cho mọi backend); FLOPs bằng cùng một công cụ; mọi số trong một bảng/đường Pareto đo trên cùng một loại GPU (không trộn Colab và Kaggle); ghi GPU, driver, phiên bản thư viện |
| D19 | Quy ước nhãn \[CHỐT\] | Nhãn sau ánh xạ chỉ gồm {0..18, 255}; test tự động bắt giá trị lạ (giá trị lạ làm hỏng bincount) |
| D20 | Phiên bản phần mềm \[CHỐT\] | Sau lần smoke test thành công đầu tiên, pip freeze vào requirements.txt; ghi phiên bản Python, PyTorch, CUDA, transformers, segmentation\_models\_pytorch, albumentations, onnxruntime vào báo cáo và Phụ lục D.3 |
| D21 | Dữ liệu, giấy phép \[CHỐT\] | Dữ liệu gốc để ngoài repo (biến môi trường CITYSCAPES\_DATASET); chỉ lưu bản đã resize lên Drive riêng tư; không phân phối lại; ghi giấy phép phi thương mại và trích dẫn bài báo bộ dữ liệu; repo private |
| D22 | Kỷ luật run \[CHỐT\] | Mỗi run có configs/\<run\_id>.yaml được commit (git sạch) trước khi chạy; không sửa config giữa chừng (nếu phải sửa, tạo run mới với run\_id mới); lưu git\_commit, loại GPU (nvidia-smi) vào meta.json; chạy evaluate.py và aggregate.py ngay sau run; ghi giờ GPU thật vào Phụ lục D.2 |
| D23 | Đăng ký trước \[CHỐT\] | Mọi tham số \[KHỞI ĐIỂM\] (UDA, nhiễu, ngưỡng, nhóm điều kiện) được ghi vào configs và commit trước khi xem bất kỳ kết quả cross-domain nào; chỉ được tinh chỉnh bằng cs\_val\_tune ở W2–W3; sau đó đóng băng |

### 3.2 Các mâu thuẫn và lỗi đã giải quyết khi hợp nhất

1. **Định nghĩa mIoU:** hai bản khác nhau (lớp có GT > 0 và lớp có TP+FP+FN > 0). Chọn GT > 0 (D12) vì ổn định cho nhóm điều kiện nhỏ; vẫn lưu đủ để tính biến thể kia.
2. **Rò rỉ khi chọn CNN đại diện:** bản cũ chọn bằng Cityscapes val, mâu thuẫn quy tắc chống rò rỉ. Nay chọn bằng cs\_val\_tune (D15).
3. **Độ phân giải BDD:** chọn 1024×576 (chia hết 32, không pad) thay cho 910×512 (phải pad).
4. **Mini-sweep LR:** dùng LR xuất phát theo họ mô hình rồi ×0.5/×1/×2, thay vì một dải chung có thể làm SegFormer mất ổn định.
5. **Chia tập:** dùng cs\_train\_core (≈ 90%) và giữ cs\_val\_tune để theo dõi, chọn LR và mô hình đại diện; chấp nhận mất ≈ 10% ảnh huấn luyện (ghi ở Hạn chế).
6. **Phân tích biên:** ma trận nhầm lẫn dải biên được lưu ngay lần đánh giá đầu (D17) để không phải suy luận lại.
7. **UDA:** thêm đối chứng ngân sách (M0 huấn luyện thêm N/2 chỉ trên nguồn) để tách tác động nhãn giả khỏi tác động huấn luyện thêm; thêm paired bootstrap.
8. **Số Oracle:** 2 mô hình đại diện (P1), mô hình thứ 3 là P2.
9. **Lịch:** lịch gốc (tuần 1 = 18/11) đã trôi; dùng mã tuần W1–W8 và 4 chế độ lịch (mục 8) gắn ngày thật khi biết hạn nộp.
10. **Hạn mức Kaggle “30 giờ”:** chưa chắc, coi là \[XÁC MINH\]; công thức ngân sách dùng số hiển thị trong tài khoản (7.2).
11. **Số trang và video:** báo cáo mục tiêu 16–18 trang, tuyệt đối ≤ 20; video mục tiêu ≤ 2:50, tuyệt đối ≤ 3:00.
12. **Mã khung metric:** bản cũ dùng ép kiểu thiếu .long() có thể tràn; mã chuẩn ở Phụ lục C đã sửa và có test.


## B. Mục [XÁC MINH] và cách kiểm tra

| # | Mục | Cách kiểm tra | Khi nào | Trạng thái 12/12/2026 |
|---|---|---|---|---|
| 1 | Số ảnh, độ phân giải Cityscapes; tên và dung lượng 2 zip | Đếm file sau giải nén, ghi D.4 | W1-03 / W2-02 | chờ số đếm |
| 2 | Tên lệnh csCreateTrainIdLabelImgs | Chỉ cần nếu không dùng LUT 4.3 | W2 | chưa |
| 3 | Thành phố trong train (18) và val (3) | Liệt kê thư mục leftImg8bit | W2-02 | chưa |
| 4 | BDD100K: số ảnh, định dạng, giá trị nhãn | verify_bdd_download.py, sau đó data/check_bdd100k.py | W1-03, W2-02 | chưa |
| 5 | BDD100K: tên file và trường JSON thuộc tính; tỉ lệ khớp tên | extract_bdd_attrs.py + verify_bdd_download.py | W1-03, W2-02 | chưa |
| 6 | Thủ tục ACDC | Chỉ đọc trang đăng ký, không tải (P2) | — | không làm |
| 7 | Hạn mức GPU Kaggle/Colab, phiên tối đa | Đọc số hiển thị trong tài khoản; thực đo | W1-04 | chưa |
| 8 | API smp, transformers theo phiên bản | pytest + `python -m models.factory` | W1-07 | đạt trên CPU, trọng số ngẫu nhiên (torch 2.15.0, smp 0.6.0, transformers 5.27.1); chưa thử trên GPU |
| 9 | Checkpoint nvidia/mit-b0, mit-b1; trọng số ImageNet | Smoke test có pretrained | W1-07 | chưa |
| 10 | Lịch nghỉ Tết 2027 | Thông báo của trường | khi có | chưa |
| 11 | Hạn nộp, số thành viên | Thông tin nhóm chốt ngày 29/12/2026 | W1-09 | Đã chốt: hạn nộp **08/01/2027**; 2 thành viên: Bùi Gia Lộc (`20251085E`), Nguyễn Tuấn Kiệt (`20225203`); GVHD: Nguyễn Thành Hùng; tên nhóm lấy theo đề tài |
| 12 | Trích dẫn Phụ lục A | Đối chiếu trang bài báo | W1-08 | dời sang Session 4 |
| 13 | λ_ent của ADVENT | P2, không làm | — | không làm |
| 14 | ONNX opset; onnxruntime-gpu khớp CUDA/cuDNN | Xuất và chạy thử khi đo E6 | E6 | chưa |
| 15 | Quy cách in | Xác nhận trực tiếp/email GVHD Nguyễn Thành Hùng | Trước 08/01/2027 | **chưa có văn bản xác nhận** (xem mục I / D.1) |

## C. Khác biệt giữa kế hoạch và thực tế (không sửa D1–D23)

- Mục 4.2: trang chính thức BDD100K không dùng được (báo ngày 12/12/2026). Đề xuất dùng mirror Hugging Face (ảnh, mask) và Kaggle (JSON thuộc tính); chờ giảng viên xác nhận.
- Mục 5.6: thêm `__init__.py` trong các thư mục mã để tránh trùng tên với gói đã cài (không đổi tên file nào).
- Mục 5.1: `build(name)` có thêm tham số tùy chọn `pretrained=True` để test không phải tải trọng số.

## D. D.1 Trạng thái hiện tại

| Hạng mục | Giá trị |
| --- | --- |
| Ngày, tuần | 12/12/2026, trước W1 (W1 từ 14/12) |
| Hạn nộp; lịch thuyết trình; chế độ lịch | Hạn nộp **08/01/2027**; lịch thuyết trình cần xác nhận với GVHD (xem mục I) |
| Số thành viên, vai; cách chấm | chưa biết |
| Kết hợp mã đề; quy cách in; GPU khoa | Xem cập nhật mới nhất ở mục I (D.1 ngày 29/12/2026) |
| Cityscapes: đã duyệt / đã tải / thư mục | đã hoàn thành (ghi thêm ngày, thư mục) |
| BDD100K | chưa có |
| ACDC | không làm (P2) |
| Cổng G0–G4 | chưa đạt |
| Tác vụ đã xong | W1-01, W1-02 |
| Tác vụ đang làm | W1-03, W1-04 đến W1-07, W1-09 |
| Run đã xong | chưa có |
| Mục đã cắt hoặc nén | P2; W1-08 dời sang Session 4 |
| Bất thường | trang chính thức BDD100K không dùng được |
| Đang vướng | lấy dữ liệu BDD100K |

## E. Session 1 - số liệu chốt (13/12/2026, thay cho bảng D.1 ở mục D)

### D.1 Trạng thái

| Hạng mục | Giá trị |
| --- | --- |
| Cổng G0 | ĐẠT (13/12/2026) |
| Email giảng viên | gửi 12/12; đồng ý dùng mirror BDD100K; hạn nộp, số thành viên: chưa biết |
| Cityscapes | đăng ký 10/12; đã tải, D:\datasets\cityscapes |
| BDD100K | đã tải từ mirror, D:\datasets\bdd100k |
| Git | 37c377a khóa phiên bản; eb60994 khung repo |

### D.2 và D.3

| Mục | Giá trị |
| --- | --- |
| Colab | Tesla T4 15360 MiB, driver 580.82.07, CUDA 13.0 |
| Kaggle | 2x Tesla T4, driver 580.178.04, CUDA 13.0; hạn mức giờ: chưa ghi |
| torch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| smp / transformers / albumentations | 0.6.0 / 5.24.1 / 2.0.8 |
| opencv / numpy / fvcore | 5.1.0.95 / 2.4.6 / 0.1.5.post20221221 |
| onnx / onnxruntime-gpu | 1.23.2 / 1.32.0 |
| Python trên Colab | `3.13.18` (xem mục G, D.3) |

### D.4 Dữ liệu thực tế

| Mục | Giá trị |
| --- | --- |
| Cityscapes train / val / test (ảnh = nhãn) | 2975 / 500 / 1525 |
| BDD100K train / val; kích thước | 7000 / 1000; 1280×720 |
| BDD100K giá trị nhãn (train, val) | {0..18, 255} |
| BDD100K revision mirror | 233ec2560094bc5fa8f3b52c05becee98a1cbbd0 |
| Khớp thuộc tính | train 3426/7000 = 48.94%; val 0/1000 |
| Ảnh gốc dọc đã xoay (ccw: điểm biên ủng hộ) | train 3d581db5-2564fb7e, 52e3fd10-c205dec2, 78ac84ba-07bd30c2 |
| Ảnh đã xoay, chiều CHƯA XÁC NHẬN | train 781756b0-61e0a182 (cw); val 80a9e37d-e4548ac1, 9342e334-33d167eb (ccw) |

### D.5 Thay đổi

| Ngày | Mục | Nội dung | Lý do | Bị ảnh hưởng |
| --- | --- | --- | --- | --- |
| 12/12/2026 | 4.2 | Nguồn BDD: mirror Hugging Face, thuộc tính từ Kaggle | trang chính thức HTTP 403 | mọi run dùng BDD |
| 12/12/2026 | 4.2 | Xoay 6 ảnh dọc về 1280×720 | khớp chiều mask | phải lặp lại trên Colab |
| chờ E0 | 4.6, D13, E2 | bdd_val không có weather/timeofday gốc | khớp 0/1000 | E2, E4 theo điều kiện |


## F. Session 2 - số liệu chốt (13/12/2026)

### F.1 Trạng thái
| Hạng mục | Giá trị |
| --- | --- |
| Cổng G1 | CHƯA ĐẠT: còn W2-07, W2-08, xem overlay bằng mắt |
| Xong (mã + test) | W2-01..06, W2-09; pytest 29/29 |
| Git | 0d67a59 splits; c1fc8c2 thuộc tính; 9bbd2ba Dataset+E0 (decisions.md trong commit này sai, đã thay bằng mục F) |

### F.4 Dữ liệu thực tế
| Mục | Giá trị |
| --- | --- |
| Cityscapes train / val / test | 2975 / 500 / 1525, ghép 1-1, 18 / 3 / 6 thành phố, nhãn 1024x2048 |
| Cityscapes nhãn sau ánh xạ | ⊆ {0..18, 255}, đủ 19 lớp; pixel 255: train 11,47%, val 12,55% |
| BDD thô -> hợp lệ | 7000 -> 6999 (train), 1000 -> 998 (val); nhãn ⊆ {0..18, 255}, đủ 19 lớp |
| BDD pixel 255 (1280x720) | train 18,72%, val 13,66% |
| Xoay ccw (data/rotation_fixes.csv) | 3d581db5-2564fb7e, 52e3fd10-c205dec2, 78ac84ba-07bd30c2 |
| Loại | train 781756b0-61e0a182; val 80a9e37d-e4548ac1, 9342e334-33d167eb |
| Kích thước chuẩn; gói | CS 1024x512, BDD 1024x576; D:\datasets\data_proc.zip 1803,06 MB |
| cs_train_core / cs_val_tune / cs_val | 2414 (16 thành phố) / 561 (strasbourg, stuttgart; 18,86%) / 500 |
| bdd_train_core / val_tune / train_unlab / val | 6499 / 500 / 6999 / 998 |
| Khớp thuộc tính | train 3426/6999 = 48,95% (JSON train 2972, JSON val 454); val 0/998; attributes.csv 79.863 hàng |
| Nhãn timeofday của 3426 ảnh khớp | night 137; dawn/dusk 379; daytime 2902; undefined 8 |
| Proxy L* | tau_L = 26,0 (L*_mean < 26,0 là night_proxy); Youden 0,947; TP 132, FN 5, FP 54, TN 3227; precision night 0,710 |
| day / night proxy | bdd_train 6649/350; bdd_val_tune 476/24; bdd_val 950/48 |
| L* trung bình ± độ lệch chuẩn | cs_train_core 32,68±4,56; cs_val 34,24±4,23; bdd_train_core 42,65±10,48; bdd_val 41,41±10,45 |
| D13 nhóm cuối (chỉ dựa số ảnh) | bdd_val_all 998; bdd_val_day_proxy 950; bdd_val_night_proxy 48 |
| Ghi chú D13 | night_proxy 48 ảnh thuộc dải 30-99: chỉ tham khảo + CI; GT thiếu rider, bus, train, motorcycle, bicycle. bdd_val_tune_night_proxy 24 ảnh (< 30): chỉ liệt kê. Không có nhóm weather trên bdd_val |

### F.5 Thay đổi
| Ngày | Mục | Nội dung | Lý do | Bị ảnh hưởng |
| --- | --- | --- | --- | --- |
| 13/12/2026 | 4.2 | Loại 781756b0-61e0a182 (train), 80a9e37d-e4548ac1, 9342e334-33d167eb (val); giữ ccw 3 ảnh | không xác nhận được chiều xoay, mask không khớp | bdd_train 6999, bdd_val 998 |
| 13/12/2026 | 4.6, D13 | bdd_val không có thuộc tính gốc; dùng proxy L*, tau_L = 26,0 hiệu chuẩn trên bdd_train khớp | khớp val 0/998 | E2, E4 chỉ theo day/night proxy |
| 13/12/2026 | D3 | cs_val_tune = strasbourg + stuttgart (18,86%); cs_train_core 81,1% | tách theo thành phố, seed 42 | ghi vào Hạn chế |
| 13/12/2026 | D5 | CHỜ QUYẾT ĐỊNH: aug lệch D5 (scale 0,8-1,2; jitter ±0,12/±0,15; crop cả ảnh) | phát hiện khi đối chiếu log | mọi run huấn luyện |

## G. Session 3 - số liệu chốt W2-07, W2-08 và Cổng G1 (16/12/2026)

### D.1 Trạng thái tiến độ
| Hạng mục | Giá trị |
| --- | --- |
| Cổng G1 | **ĐẠT** (16/12/2026) |
| W2-07a / W2-07b | Xong (`33c25fc` / `39fcd05`), `38 passed` trên Windows & Colab |
| W2-07c (Sanity 5.8) | Đạt cả 5 mục trên Tesla T4: DBG 50 ảnh (`mIoU=0.3345`), OVF 20 ảnh (`loss 2.2905->0.06809, pAcc=0.9771, mIoU=0.7500`), GT->GT (`mIoU=1.000000`), tổng `per_image_confusion` khớp `summary.json`, resume `--stop_at 100` -> `200` liền tục |
| W2-08 (Chốt ngân sách) | Chốt **`N_iter = 16.000`** (Oracle `16.000`, UDA/M0 `8.000`); **`batch_size = 8, accum = 1, amp = true`** cho cả 3 mô hình chính |
| Tác vụ tiếp theo | `W3-01`: Mini-sweep LR `T01–T09` (`4.000 iter`/run) chọn LR trên `cs_val_tune` |

### D.2 Bảng đo tốc độ & bộ nhớ thực tế (Tesla T4, 1024×512, crop 512, batch 8×1, AMP fp16, aug=light)
| Mô hình | B×A | sec/iter | sec/1k iter | VRAM đỉnh (MB) | eval ms/ảnh | Thời gian 8k | Thời gian 16k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deeplabv3p_r50` | 8×1 | 0.3368 | 336.8 | 3414 | 318.7 | 44.9 ph | 89.8 ph (1.50 h) |
| `unet_r34` | 8×1 | 0.3134 | 313.4 | 3104 | 303.2 | 41.8 ph | 83.6 ph (1.39 h) |
| `segformer_b1` | 8×1 | 0.3030 | 303.0 | 3399 | 308.6 | 40.4 ph | 80.8 ph (1.35 h) |

### D.3 Ghi chú môi trường bổ sung
* Colab runtime: `Python 3.13.18`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `segmentation-models-pytorch 0.6.0`, `transformers 5.24.1`, `numpy 2.4.6`, GPU `Tesla T4` (`39fcd05`).
* Kaggle runtime chạy `E6/E7` (`results/e6/env_info_e6_e7.json`, `repo_head 9c2ebad`): `Python 3.13.16`, `torch 2.11.0+cu130`, `transformers 5.20.2`, `segmentation-models-pytorch 0.6.0`, `opencv 4.14.0`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `2× Tesla T4`.
* `albumentations==2.0.8` có trong `requirements-env-lock.txt`; trong mã nguồn chỉ xuất hiện ở danh sách ghi phiên bản của `evaluate.py`, không dùng khi huấn luyện.

## H. Session 4 - chốt Sweep LR W3-01, E1 chính thức và cấu hình E2/E3/E4 (16–17/12/2026)

### Kết quả Mini-sweep LR W3-01 (`cs_val_tune`, n=561, 4.000 iter)
| Run ID | Mô hình | Hệ số LR | `lr_enc` | `lr_dec` | `mIoU` | 95% CI | `pAcc` | Quyết định |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `T01-deeplabv3p_r50-cs-src-s42` | `deeplabv3p_r50` | ×0.5 | 5.0e-5 | 5.0e-4 | 0.6417 | [0.6212, 0.6571] | 0.9400 | — |
| `T02-deeplabv3p_r50-cs-src-s42` | `deeplabv3p_r50` | ×1.0 | 1.0e-4 | 1.0e-3 | **0.6434** | [0.6189, 0.6632] | 0.9414 | **CHỐT cho E1/E3/E4** |
| `T03-deeplabv3p_r50-cs-src-s42` | `deeplabv3p_r50` | ×2.0 | 2.0e-4 | 2.0e-3 | 0.6362 | [0.6160, 0.6507] | 0.9416 | — |
| `T04-unet_r34-cs-src-s42` | `unet_r34` | ×0.5 | 5.0e-5 | 5.0e-4 | **0.5949** | [0.5811, 0.6062] | 0.9375 | **CHỐT cho E1/E3/E4** |
| `T05-unet_r34-cs-src-s42` | `unet_r34` | ×1.0 | 1.0e-4 | 1.0e-3 | 0.5909 | [0.5744, 0.6048] | 0.9384 | — |
| `T06-unet_r34-cs-src-s42` | `unet_r34` | ×2.0 | 2.0e-4 | 2.0e-3 | 0.5277 | [0.5155, 0.5385] | 0.9354 | — |
| `T07-segformer_b1-cs-src-s42` | `segformer_b1` | ×0.5 | 3.0e-5 | 3.0e-4 | 0.6195 | [0.5994, 0.6346] | 0.9337 | — |
| `T08-segformer_b1-cs-src-s42` | `segformer_b1` | ×1.0 | 6.0e-5 | 6.0e-4 | 0.6394 | [0.6177, 0.6567] | 0.9383 | — |
| `T09-segformer_b1-cs-src-s42` | `segformer_b1` | ×2.0 | 1.2e-4 | 1.2e-3 | **0.6427** | [0.6194, 0.6640] | 0.9408 | **CHỐT cho E1/E3/E4** |

* Mô hình nhẹ (`segformer_b0`: `6.0e-5 / 6.0e-4`; `deeplabv3p_mnv2`: `1.0e-4 / 1.0e-3`) dùng mức khởi điểm D7.
* Mọi run E1 huấn luyện `16.000 iter` (`warmup_iters = 500`), đánh giá checkpoint cuối (`last.pt`) trên `cs_val_tune`, `cs_val` và `bdd_val`.

### Kết quả E1 chính thức (phiên Commit có checkpoint, 16.000 iter, 17/12/2026)
| Run ID | `cs_val_tune` mIoU | `cs_val` mIoU | `bdd_val` mIoU | `bdd_val` pAcc | `Δ mIoU` (`bdd − cs`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E1-deeplabv3p_mnv2-cs-src-s42` | 0.6493 | 0.6558 | 0.3864 | 0.8505 | -0.2694 |
| `E1-deeplabv3p_r50-cs-src-s42` | 0.6916 | **0.7076** | 0.4095 | 0.8291 | -0.2981 |
| `E1-unet_r34-cs-src-s42` | 0.6655 | 0.6875 | 0.4172 | 0.8752 | -0.2703 |
| `E1-segformer_b0-cs-src-s42` | 0.6434 | 0.6600 | 0.4247 | 0.8656 | -0.2353 |
| `E1-segformer_b0-cs-src-s43` | 0.6453 | 0.6493 | 0.4234 | 0.8648 | -0.2259 |
| `E1-segformer_b0-cs-src-s44` | 0.6432 | 0.6446 | 0.4235 | 0.8686 | -0.2211 |
| `E1-segformer_b1-cs-src-s42` | **0.6976** | 0.7047 | **0.4503** | **0.8788** | -0.2544 |

* **Nhiễu huấn luyện D13 (`segformer_b0`, seeds 42/43/44):** `cs_val_tune` = `0.6440 ± 0.0012` (spread `0.0022`); `cs_val` = `0.6513 ± 0.0079` (spread `0.0154`); `bdd_val` = `0.4239 ± 0.0007` (spread `0.0013`).
* **Chốt mô hình đại diện D15:** Trên `cs_val_tune`, `deeplabv3p_r50` (`0.6916`) vượt `unet_r34` (`0.6655`) là `+0.0261` mIoU. Cặp đại diện P1 cho **E3 Oracle** và **E4 UDA** là **`segformer_b1`** và **`deeplabv3p_r50`**.
* **Artifact đánh giá:** `evaluate.py` xuất bộ 3 tệp `meta.json`, `summary.json`, `per_image_confusion.npz` (chứa cả `conf` và `conf_band` 4px); đủ 21/21 lượt E1 + 9/9 lượt T01–T09 trong `results/master.csv` UTF-8 không BOM.
* **E3 Oracle (`d0cad4f`):** `N_iter = 16.000`, `warmup = 500`, `batch = 8×1`, `amp = true`, LR khóa từ W3-01 (`T02`, `T09`), dùng `base_hw = [576, 1024]` và `crop = 512` đúng tỷ lệ gốc `bdd100k_1024x576`.
* **Đăng ký trước E2 & E4 (D14, D23):**
  * **E2 (`configs/corruptions.yaml`):** 6 họ nhiễu (`gaussian_noise`, `defocus_blur`, `motion_blur`, `fog`, `rain`, `low_light`), đánh giá mặc định `cs_val` ở mức `[1, 3, 5]` trên cặp đại diện D15.
  * **E4 (`configs/uda.yaml`):** Fine-tune `N_iter/2 = 8.000` (`warmup = 400`, `lr = 0.2 × LR_E1`), monitor chỉ dùng `cs_val_tune`, target chỉ đọc ảnh `bdd_train_unlab` (không mở nhãn); FDA (`beta=0.05, prob=0.5`), aug mạnh D5, EMA (`decay=0.999`), CBST (`keep_ratio=0.5, min_conf=0.60, max_thresh=0.95, thresh_ema=0.9, lambda_tgt=0.5`).
### Kết quả E3 Oracle và phân tích T1–T7 (17/12/2026)
| Run ID | `cs_val` (BDD→CS) | `bdd_val` (Oracle) | `bdd_val` 95% CI | `bdd_val` `band_4px` | `bdd_val_tune` | Mẫu số Gap (`E3−E1`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `E3-deeplabv3p_r50-bdd-orc-s42` | 0.5141 | 0.5535 | `[0.5333, 0.5686]` | 0.3873 | 0.5077 | **+0.1440** |
| `E3-segformer_b1-bdd-orc-s42` | 0.5200 | **0.5702** | `[0.5478, 0.5872]` | **0.3928** | 0.4999 | **+0.1199** |

* **Dịch chuyển hai chiều (D16):** `CS→BDD` rớt `-0.2981` (`deeplabv3p_r50`) và `-0.2544` (`segformer_b1`), trong khi `BDD→CS` chỉ rớt `-0.0394` và `-0.0502`. Hai mẫu số Gap closed (`+0.1440`, `+0.1199`) đều vượt xa ngưỡng 0.01 mIoU.
* **Kiểm định paired bootstrap (`B=1000, seed=0`, D13):**
  * `D15` (`deeplabv3p_r50` vs `unet_r34` trên `cs_val_tune`): `Δ=+0.0261 [+0.0054, +0.0458]` — có ý nghĩa.
  * `E1 zero-shot bdd_val`: `segformer_b1` > `deeplabv3p_r50` (`Δ=+0.0409 [+0.0286, +0.0534]`) và > `unet_r34` (`Δ=+0.0331 [+0.0210, +0.0437]`); `unet_r34` vs `deeplabv3p_r50` chưa phân biệt được (`Δ=+0.0078 [-0.0015, +0.0183]`).
  * `E3 Oracle bdd_val`: `segformer_b1` > `deeplabv3p_r50` (`Δ=+0.0167 [+0.0048, +0.0268]`) — có ý nghĩa khi ghép cặp theo ảnh.
  * Chưa phân biệt được giữa `segformer_b1` và `deeplabv3p_r50`: `E1 cs_val` (`-0.0029`), `E3 cs_val` (`+0.0059`), và `E3 bdd_val band_4px` (`+0.0056`).
* **Giải trình nhiễu `σ_b0` trên `cs_val` (`0.0079` vs `0.0007` trên `bdd_val`):** Tập trung ở các lớp hiếm/diện tích nhỏ: `wall` (`spread=0.0976`), `truck` (`0.0935`), `bus` (`0.0395`), `train` (`0.0323`). `σ_b0` chỉ là mốc nhiễu tham chiếu lấy từ `segformer_b0`.
* **Lưu ý dữ liệu `bdd_attr_val.csv`:** Tỷ lệ khớp ID đạt `998/998` nhưng `matched=0/998` (`weather`/`timeofday` gốc đều `unknown`). Phân tích ngày/đêm trên `bdd_val` dựa trên `timeofday_proxy` theo độ sáng `L*` (`day_proxy=950`, `night_proxy=48` — mức tham khảo + CI theo D13).
* **Phân tích lớp bất thường E1 `bdd_val`:** `deeplabv3p_r50` tụt `pAcc` (`0.8291`) chủ yếu do `sky` (`0.6367` vs `0.8708`/`0.8897`) và `building` (`0.5965` vs `0.7566`/`0.7400`); ngược lại `deeplabv3p_r50` giữ `bus` (`0.3913` vs `0.2121`), kéo nhóm `Vehicles (4)` vượt `segformer_b1`. Lớp `train` có `IoU=0.0000` ở cả E1 và E3 trên `bdd_val`.

### D24 - Ma trận hình học 2×2 (R18a/R18b/R18c) và ghép loss cho SegFormer-B1 (R19) (19/12/2026)
* **Mục tiêu:** Tách bạch hiệu ứng tỷ lệ khung (`1:1 -> 2:1`), FOV (`56.25% -> 100%`) và mật độ pixel (`0.75× -> 1.00×`), đồng thời kiểm chứng `ce_dice` và `ohem_ce_dice` trên kiến trúc mạnh nhất `segformer_b1`.
* **Thiết kế:**
  * `R18a` (`E7-segformer_b1-cs-768x384-s42`): `cityscapes_1024x512`, `crop=[384, 768]`, `bs=8×1`, `ce` (2:1, FOV 56.25%, mật độ 1.00×).
  * `R18b` (`E7-segformer_b1-cs-resize768x384-s42`): `cityscapes_768x384` (lấy mẫu thẳng từ gốc `2048×1024` bằng `INTER_AREA`/`INTER_NEAREST`, tránh nội suy kép), `base_hw=crop=[384, 768]`, `bs=8×1`, `ce` (2:1, FOV 100%, mật độ 0.75×). Đánh giá kép: chuẩn (`cs_val`, `cs_val_tune`, `bdd_val`) và cùng mật độ `0.75×` (`cs_val_s075`, `cs_val_tune_s075`, `bdd_val_s075`; `bdd100k_768x432` từ gốc `1280×720`, pad replicate `+16px` dưới thành `448×768`, crop logits về `432×768` rồi nội suy bilinear về GT gốc `576×1024`).
  * `R18c` (`E7-segformer_b1-cs-full1024x512-s42`): `cityscapes_1024x512`, `base_hw=crop=[512, 1024]`, `bs=4×2` (effective batch = `8`, số phần tử BN stride 4 = `131,072` như E1; tổng pixel/iter = `2×` E1).
  * `R19-base` (`E7-segformer_b1-cs-ce_dice-s42`): `512×512`, `bs=8×1`, `ce_dice` (khép kín ma trận `b0/b1 × ce/ce_dice`).
  * `R19a` / `R19b`: `segformer_b1` + hình học thắng của R18 (mặc định YAML là `full1024x512`; đổi 3 dòng nếu R18a/R18b thắng) + `ce_dice` / `ohem_ce_dice` (`ohem_weight=1.0, dice_weight=1.0, smooth=1.0, thresh=0.7, min_kept_ratio=0.0625`).
* **Lưu ý phương pháp:**
  * Giữ nguyên `aug.preset: light` (`D5`, scale `0.5–2.0`) ở cả R18a/b/c để không trộn biến augmentation; khi `crop_hw == base_hw` (R18b/R18c), tỷ lệ ignore pad ở `scale=0.5` là `75%` (so với `50%` ở E1).
  * Với `bs=4, accum=2` trên `ce_dice`/`ohem_ce_dice`, thành phần Dice được tính theo micro-batch 4 ảnh thay vì 8 ảnh (khác biệt nhẹ ở lớp hiếm).
### D25 - Kết quả R18b/R18c/R19 trên SegFormer-B1 và kiểm định paired bootstrap (20/12/2026)
* **Thực thi & tái lập:** 5/5 train + 18/18 eval hoàn tất sạch trên Kaggle `2× Tesla T4` (`6.74h`, `git_commit=cf2aaa3`, `git_dirty=False`, `torch=2.11.0+cu130`, `smp=0.6.0`, `transformers=5.20.2`, `numpy=2.1.3`). Bundle `r18_r19_results_bundle.zip` (`4.77 MB`, `104` tệp, `CRC=OK`, SHA-256 `f76bae5ff02b216fdc9a624768ee64ba4b031faa931a43d80456f43fb850faac`) lưu tại `results/raw/E7-segformer_b1-*` (`4.59 MB`) và `results/logs_r18_r19/`. `R18a` (`384×768` crop) chưa chạy trong đợt này.
* **Xác nhận checkpoint `last.pt`:** Theo `monitor.csv`, cả 5/5 run đều đạt đỉnh tại `iter=16000` (vẫn tăng đều qua chặng `12k→16k`), không overfit: `R19-base=0.70103`, `R18c=0.70355`, `R19a=0.70624`, `R19b=0.71181`, `R18b=0.67154` (trên `s075`).
* **Tổng hợp `results/master.csv` (`--n_boot 1000 --seed 0`, chuẩn D13):** `333 -> 387` dòng (`+54` dòng mới, `0` dòng cũ thay đổi). Tốc độ & VRAM từ `log.csv`:

| Run | Cấu hình | `mean s/iter` (`est`) | Peak VRAM | `cs_val_tune` | `cs_val` | `bdd_val` (`band_4px`) | Gap closed (`vs E1→E3`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `E1` *(mốc)* | `512×512`, `ce` | — | — | `0.6976` | `0.7047` | `0.4503` (`0.3478`) | `0.00%` |
| `R18b` (`1.0×`) | `384×768`, `ce`, `8×1` | `0.2914` (`1.30h`) | `3822 MB` | `0.6828` | `0.6941` | `0.4322` (`0.3383`) | `-15.17%` |
| `R18b` (`s075`) | *(eval cùng mật độ `0.75×`)* | — | — | `0.6717` | `0.6812` | `0.4468` (`0.3335`) | `-2.97%` |
| `R19-base` | `512×512`, `ce_dice`, `8×1` | `0.3569` (`1.59h`) | `3402 MB` | `0.7011` | `0.6964` | `0.4582` (`0.3553`) | `+6.54%` |
| `R18c` | `512×1024`, `ce`, `4×2` | `0.5288` (`2.35h`) | `3402 MB` | `0.7036` | `0.7100` | `0.4633` (`0.3567`) | `+10.81%` |
| `R19a` | `512×1024`, `ce_dice`, `4×2` | `0.6478` (`2.88h`) | `3402 MB` | `0.7063` | **`0.7154`** | **`0.4679`** (`0.3614`) | **`+14.67%`** |
| `R19b` | `512×1024`, `ohem_ce_dice`, `4×2` | `0.6600` (`2.93h`) | `3402 MB` | **`0.7119`** | `0.7105` | `0.4678` (`0.3613`) | **`+14.53%`** |

* **Kiểm định paired bootstrap (`B=1000, seed=0`, D13; mẫu số `E3-E1 = 0.570211 - 0.450342 = 0.119869`):**
  * **Tổ hợp thắng vs `E1`:** `R19a` đạt `bdd_val +0.0176 [+0.0080, +0.0257]`\*, `cs_val +0.0107 [+0.0005, +0.0200]`\*, `cs_val_tune +0.0087 [-0.0003, +0.0183]`; `R19b` đạt `bdd_val +0.0174 [+0.0079, +0.0259]`\*, `cs_val_tune +0.0143 [+0.0087, +0.0195]`\*, `cs_val +0.0058 [-0.0009, +0.0122]`. Cả hai đều vượt `E1` có ý nghĩa trên `band_4px` ở cả 3 tập (`+0.0125` đến `+0.0163`).
  * **`R19b` vs `R19a`:** chưa phân biệt được thống kê trên mọi thước đo (`bdd_val -0.0002 [-0.0053, +0.0052]`, `band_4px -0.0001 [-0.0035, +0.0036]`, `cs_val_tune +0.0056 [-0.0016, +0.0138]`, `cs_val -0.0049 [-0.0132, +0.0051]`).
  * **Đóng góp hình học full-frame `1024×512`:** `R18c vs E1` đạt `bdd_val +0.0130 [+0.0049, +0.0210]`\* (`+10.81%`). `R19a vs R19-base` (cùng `ce_dice`) đạt `cs_val +0.0190 [+0.0080, +0.0294]`\* và `bdd_val +0.0098 [+0.0019, +0.0170]`\*. `R18c vs R18b` vượt trội ở mọi phép so (`+0.0208` `cs_val_tune`, `+0.0159` `cs_val`, `+0.0311` `bdd_val` `1.0×`, và `+0.0165 [+0.0085, +0.0249]`\* so với `bdd_val_s075`).
  * **Đóng góp riêng của loss:** `R19-base vs E1` (`512×512`) chưa vượt 95% (`bdd_val +0.0078 [-0.0007, +0.0151]`, `cs_val -0.0083 [-0.0199, +0.0027]`). Trên `1024×512`, `R19a vs R18c` dương nhẹ nhưng CI cắt 0 (`bdd_val +0.0046 [-0.0038, +0.0119]`), còn `R19b vs R18c` có ý nghĩa ở `cs_val_tune +0.0083 [+0.0007, +0.0145]`\* và `bdd_val band_4px +0.0046 [+0.0009, +0.0081]`\*.
  * **Đánh đổi scale ở `R18b` (`0.75×` vs `1.0×`):** lệch scale `1.0×` rớt `-0.0182 [-0.0263, -0.0093]`\* so với `E1` trên `bdd_val`, trong khi eval khớp `s075` xóa gần hết độ tụt (`-0.0036 [-0.0125, +0.0046]`). Chuyển `1.0× → 0.75×` kéo `bdd_val` ALL tăng `+0.0146 [+0.0079, +0.0199]`\* (`rider +0.079`, `bus +0.049`, `truck +0.046`, `wall +0.042`, `mbike +0.039`) nhưng làm `band_4px` giảm `-0.0048 [-0.0080, -0.0018]`\*; trên `cs_val`, cả ALL (`-0.0129 [-0.0209, -0.0050]`\*) lẫn `band_4px` (`-0.0397 [-0.0435, -0.0359]`\*) đều giảm do các lớp mảnh (`pole`, `tsign`, `person`, `tlight`, `rider`) mất chi tiết ở `0.75×`.
* **Per-class (`R19a` vs `E1`, `bdd_val`):** tăng mạnh nhất ở `mbike (+0.088)`, `person (+0.048)`, `truck (+0.040)`, `fence (+0.037)`, `pole (+0.033)`; giảm nhẹ ở `building (-0.012)`, `wall (-0.008)`, `car (-0.004)`; `train` giữ `0.000`.
* **Lưu ý dữ liệu:** 5 run mới vẫn có `weather`/`timeofday`/`combo = unknown` (`n=998`, trùng dòng `all`) theo `bdd_attr_val.csv` hiện tại. Kết quả dựa trên single-seed (`s42`); cần xác nhận thêm multi-seed trước khi kết luận chênh lệch nhỏ giữa `R19a`, `R19b` và `R18c`.

### D26 — R19a/R19b multi-seed (`n=3`) & R18a `768×384` crop (2026-12-20)
- **Nguồn:** Phiên Kaggle `8ee1257` (`2×T4`, `7.74h` wall-clock, `train=5/5`, `eval=15/15`, `all_passed=True`), bundle `r19ms_r18a_results_bundle.zip` (`SHA-256`: `f7124a913118377683fc839ec9a62a3e566103a49a3129e4eecb7dae53eb0297`).
- **Hợp nhất:** Vá `parse_run_id()` trong `results/aggregate.py` để hỗ trợ run ID 6 phần tử (`method = "-".join(parts[3:-1])`, `seed = parts[-1]`); `results/master.csv` tăng từ `387 → 432` dòng (`126 → 141` lượt eval, `37 → 42` run duy nhất). Log lưu tại `results/logs_r19ms_r18a/`; `pytest -q`: `55 passed`.
- **Tổng hợp `SegFormer-B1` (`full1024×512`, `n=3`, `s42–s44`):**
  - `R19a (ce_dice)`: `cs_val_tune = 0.7032±0.0030`, `cs_val = 0.7160±0.0030`, `bdd_val = 0.4698±0.0091` (`s42=0.4679, s43=0.4618, s44=0.4797`).
  - `R19b (ohem_ce_dice)`: `cs_val_tune = 0.7081±0.0033`, `cs_val = 0.7174±0.0065`, `bdd_val = 0.4720±0.0042` (`s42=0.4678, s43=0.4719, s44=0.4762`).
- **Paired bootstrap (`B=1000`, `seed=0`, bảng `results/tables/T10_d26_r19ms_r18a_bootstrap.{csv,md}`; Oracle `E3=0.5702`, `E1=0.4503`, `gap=0.1199`):**
  - `R19a(mean3) vs E1` trên `bdd_val`: `+0.0195 [+0.0106, +0.0265]`, `p<0.001` (`16.2%` gap); `cs_val`: `+0.0112`, `p=0.014`.
  - `R19b(mean3) vs E1` trên `bdd_val`: `+0.0216 [+0.0124, +0.0288]`, `p<0.001` (`18.0%` gap); `cs_val`: `+0.0127`, `p=0.006`.
  - `R19b(mean3) vs R18c`: `bdd_val = +0.0087 [+0.0019, +0.0150]`, `p=0.016`; `R19a(mean3) vs R18c`: `bdd_val = +0.0065 [-0.0011, +0.0134]`, `p=0.100`.
  - `R19b(mean3) vs R19a(mean3)`: `bdd_val = +0.0022 [-0.0016, +0.0061]`, `p=0.284` (không ý nghĩa; `s42: -0.0002`, `s43: +0.0101`, `s44: -0.0035`), nhưng `R19b` có SD trên `bdd_val` thấp hơn một nửa (`0.0042` vs `0.0091`) và thắng `3/3` seed trên `cs_val_tune`.
  - Ma trận hình học `2×2` (`s42`, CE): `R18a (crop 768×384)` vs `R18b (resize 768×384)` = **`+0.0289 [+0.0200, +0.0357]`, `p<0.001`** (`bdd_val`); `R18a vs E1` = `+0.0107 [+0.0029, +0.0174]`, `p=0.006` (`8.9%` gap, ~`82%` lợi ích `R18c` ở `1.125×` pixel / `1.11h`); `R18c vs R18a` = `+0.0023 [-0.0041, +0.0091]`, `p=0.438`; `R18b vs E1` = `-0.0182 [-0.0263, -0.0093]`, `p<0.001`.
- **Giới hạn diễn giải:** Bootstrap ghép cặp theo ảnh trên trung bình 3 seed không gộp phương sai huấn luyện giữa các seed; `R18a/R18b/R18c` là `n=1` (`s42`). Chốt dừng huấn luyện GPU; phần còn lại là `freeze-v1` + gói nộp.

### D27 — Đóng băng số liệu `freeze-v1` (E6 parity, H7 Pareto, H9 confusion, T12) (2026-12-20)
- **Tái lập bảng & hình mới:**
  - `results/tables/T9_e6_parity_check.csv`: ONNX vs PyTorch trên `cs_val_tune` đạt `|Δ mIoU| < 1e-6` trên cả `5/5` kiến trúc (`max_abs_diff` từ `7.15e-6` ở `segformer_b0` đến `1.39e-4` ở `deeplabv3p_mnv2`).
  - `results/figures/fig7_pareto_miou_fps.{pdf,png}` (`H7`, `results/raw/latency.csv`, `Tesla T4`, `512×1024`): `segformer_b0` cân bằng tốt nhất (`42.47%` `bdd_val`, `37.15 FPS` FP32 / `29.42 FPS` ORT); `segformer_b1` đạt `45.03%` và `39.06 FPS` ở AMP FP16.
  - `results/figures/fig9_confusion_bdd_val.{pdf,png}` & `results/tables/T11_top10_confusions_bdd_val.csv` (`H9`, `E1-segformer_b1-cs-src-s42__bdd_val`, `508,444,560` pixel hợp lệ): top-10 cặp nhầm chiếm `32.19M` px (`~52.2%` lỗi); lớp an toàn/nhỏ mất nặng nhất: `truck→car` (`40.50%`), `pole→building` (`32.21%`), `sidewalk→road` (`23.84%`, `2.88M` px).
  - `results/tables/T12_e7_r18_r19_summary.{csv,md}`: gom toàn bộ run `E7` (`R18/R19`) đối chiếu `E1/E3` (giữ nguyên `T1_main_results.*` của `D12`).
- **Môi trường & vệ sinh repo:** Tách `requirements.txt` tối giản (UTF-8 không BOM) và giữ snapshot đầy đủ ở `requirements-env-lock.txt`; thêm guard UTF-8 stdout cho `results/aggregate.py`; chốt `git tag freeze-v1` (mọi số liệu trong báo cáo/slide/video chỉ lấy từ tag này trở đi).

### D28 — Bổ sung Colab `E2-unet_r34` & ảnh định tính `H3/H5/H8/fig8` + biên dịch báo cáo (2026-12-21)
- **Nguồn:** Phiên Colab (`1×T4`, `torch 2.14.1+cu130`, `segmentation_models_pytorch 0.6.0`), bundle `colab_fig8_e2_unet_bundle.zip` (`65` tệp, `16.43 MB`); giữ nguyên `git tag freeze-v1` ở `34f4565`.
- **E2 đủ 3 mô hình (`54/54` `summary.json`, `cs_val`, `500` ảnh):** Kiểm chứng sạch `E1-unet_r34-cs-src-s42` đạt `0.6875` (`diff = -0.0000` so với Kaggle). Tổng hợp `results/tables/T8_e2_3models_summary.{csv,md}` và `results/figures/fig6_e2_corruptions_3models.{pdf,png}`: `segformer_b1` đạt `mPC = 0.4419` (`rPC = 62.71%`), `deeplabv3p_r50` đạt `0.3886` (`54.92%`), `unet_r34` đạt `0.3806` (`55.36%` theo số làm tròn, `55.37%` theo giá trị gốc; dẫn đầu `defocus_blur` TB `0.4440`, `motion_blur` TB `0.4926`, `gaussian_noise s1 = 0.3377`, yếu nhất ở `fog` TB `0.4294`).
- **Ảnh định tính (`H3/H5/H8/fig8`):** Xuất `fig_h3_failure_cases.{pdf,png}`, `fig_h5_oracle_gain.{pdf,png}`, `fig_h8_adaptation_compare.{pdf,png}` và `fig8_qualitative_overlays.{pdf,png}`; `results/tables/qualitative_verification.json` khớp `7/7` điểm mIoU (`L1 = 0.0000`) theo quy ước `gt_present`.
- **Báo cáo & sửa mã hóa UTF-8:** Vá `analysis/make_h7_h9_extra.py` (xuất lại `fig7`, `fig9`), khôi phục UTF-8 `D26/D27`, tách sạch baseline `B0`/`B1` trong `T12_e7_r18_r19_summary.md`, biên dịch `report/main.pdf` (`14` trang, `latexmk` exit `0`).

### freeze-v2 (2026-12-24) — Đồng bộ E2-unet_r34
- Chạy lại `results/aggregate.py` để nạp đủ 18 lượt đánh giá thô `E2-unet_r34` (`6` loại nhiễu × `s1/s3/s5`, chạy trên Colab) vào `results/master.csv` (`159` lượt đánh giá -> `468` dòng; tổng `108` dòng E2, khớp `36` dòng/mô hình với `deeplabv3p_r50` và `segformer_b1`).
- Cập nhật `configs/corruptions.yaml` thêm `unet_r34` kèm chú thích mở rộng sau tiền đăng ký D23.
- Giữ nguyên toàn bộ số liệu `E1/E3/E4/E6/E7` từ mốc `freeze-v1` (`34f4565`); `E2-unet_r34` khớp `T8_e2_3models_summary.csv` (`mPC = 0.3806`, `rPC = 55.36%` (giá trị gốc `55.37%`), clean `0.6875`). Bộ kiểm thử đạt `55 passed`.

## I. Chốt thông tin nhóm, trạng thái nộp và tổng hợp lệch giao thức (29/12/2026)

### D.1 Thông tin nhóm và trạng thái xác nhận với giảng viên

| Hạng mục | Giá trị |
| --- | --- |
| Ngày cập nhật | 31/12/2026 |
| Học phần | **ME5533** |
| Tên nhóm | Lấy theo tên đề tài (*không đặt tên nhóm riêng*): **Phân tích và giảm thiểu dịch chuyển miền trong phân đoạn ngữ nghĩa cảnh giao thông: Cityscapes → BDD100K** (`seg-domain-shift`) |
| Mã đề tài dự kiến | Gộp mã đề **1.1** (so sánh DeepLabv3+, U-Net, SegFormer về độ chính xác và tốc độ) và **3.5** (thích ứng miền Cityscapes → BDD100K) — **cần xác nhận bằng văn bản của GVHD (B8.19)** |
| Thành viên 1 | **Bùi Gia Lộc** — MSSV: **`20251085E`** |
| Thành viên 2 | **Nguyễn Tuấn Kiệt** — MSSV: **`20225203`** |
| Giảng viên hướng dẫn | **Nguyễn Thành Hùng** |
| Hạn nộp | **08/01/2027** |
| Dùng mirror BDD100K | Theo ghi nhận ngày 13/12/2026 (mục E/D.1), giảng viên đã đồng ý qua email ngày 12/12/2026; cần lưu bản chụp email minh chứng cùng hồ sơ nộp |
| Quy cách in bản cứng | **Cần xác nhận với GVHD** (chưa có văn bản trong repo) |
| Cách nộp video / slide / link repo | **Cần xác nhận với GVHD** (chưa có văn bản trong repo) |
| Lịch thuyết trình | **Cần xác nhận với GVHD** |
| Mốc số liệu hiện hành | `freeze-v2` (`9cb0d1e`), `results/master.csv`: `43` run duy nhất, `159` lượt đánh giá, `468` dòng |
| Báo cáo hiện hành | `report/main.pdf` (`18` trang kể cả bìa, từ `report/main_v2_khung.tex`, `report-v3` = `adf2842`) |

> **Ghi chú:** Mục này thay thế các dòng thông tin chung còn trống ở mục D và E. Các quyết định lịch sử `D1–D23` (mục A) và lịch sử git được giữ nguyên tuyệt đối để bảo toàn dấu vết nghiên cứu.

### D.5 Tổng hợp các điểm lệch so với kế hoạch gốc (B4.1)

| Mục | Ngày / Commit | Nội dung lệch so với kế hoạch gốc | Lý do | Bảng / hình / mục báo cáo bị ảnh hưởng |
| --- | --- | --- | --- | --- |
| **(a)** | 17/12/2026 (`62cd3ee`) | Tham số UDA trong `configs/uda.yaml` được commit **sau** khi đã có kết quả E1 trên `bdd_val` (`d0cad4f`), và khác giá trị `[KHỞI ĐIỂM]` mục 6.6: FDA `beta = 0.05` (kế hoạch `0.01`); CBST `keep_ratio = 0.5` (kế hoạch `p_1 = 0.2`), `min_conf = 0.60` (kế hoạch `0.5`); `lambda_tgt = 0.5` (kế hoạch `1.0`); `lr_scale_from_e1 = 0.2×` (kế hoạch `0.5×`); `warmup = 400` (kế hoạch `100`); bổ sung **EMA (`decay = 0.999`)**. Không chỉnh theo kết quả E4 sau khi commit `62cd3ee`. | Thiết lập lại cho fine-tune ổn định hơn trên 8.000 iter trước khi chạy E4 | `T4`, `T5`, `fig_h8`, `fig8`, Mục 3, Mục 5, Hạn chế (B4.2) |
| **(b)** | 24/12/2026 (`9cb0d1e`) | `configs/corruptions.yaml` bổ sung `unet_r34` vào danh sách `models` sau khi đóng băng tiền đăng ký D23 (`freeze-v2`). | Hoàn thiện so sánh độ bền nhiễu đủ 3 kiến trúc chính (`segformer_b1`, `deeplabv3p_r50`, `unet_r34`) trên Colab | `T8_e2_3models`, `fig6_e2_corruptions_3models`, Mục 5 |
| **(c)** | 17–18/12/2026 (`62cd3ee`, `32a46e3`) | Thí nghiệm nhiễu nhân tạo đánh mã **E2** thay vì **E5**, chạy **6 họ × mức `[1, 3, 5]`** (`gaussian_noise`, `defocus_blur`, `motion_blur`, `fog`, `rain`, `low_light`) thay vì 5 họ × 5 mức ở bảng 6.7 (`Gaussian blur` tách thành `defocus_blur` + `motion_blur`; công thức/tham số `gaussian_noise`, `fog`, `rain`, `low_light` khác bảng 6.7). | Giảm chi phí suy luận trên `cs_val` đồng thời bao quát thêm mờ chuyển động và quang học | `T8`, `fig6`, bảng ánh xạ RQ3/RQ5, Mục 3, 4, 5 |
| **(d)** | 19/12/2026 (`9dba6b7`, `118f39d`) | E4 bổ sung hai cấu hình ablation `cbst_saug` và `cbst_fda` (ma trận `2×2`), ngoài kế hoạch gốc mục 6.6 (`ctrl`, `cbst`, `p1`). | Tách riêng đóng góp của augmentation mạnh và FDA khi kết hợp CBST | `T4`, `T5`, Mục 3, Mục 5 |
| **(e)** | 17–19/12/2026 | Tên run E4 dùng hậu tố `ctrl` / `cbst` / `cbst_saug` / `cbst_fda` / `p1` thay cho mã kế hoạch `R08–R13`. | Quy ước đặt tên tự mô tả trong `configs/exp/` | `master.csv`, `T4`, `T5`, bảng ánh xạ mã ở Phụ lục |
| **(f)** | 13/12/2026 (`c1fc8c2`, `9bbd2ba`), chốt B2.3 29/12/2026 | `bdd_val` còn **998 ảnh** hợp lệ (thay vì 1.000) và `bdd_train` còn **6.999 ảnh** (thay vì 7.000) sau khi loại 3 ảnh dọc không xác nhận được chiều xoay. `D:\datasets\bdd100k\attributes.csv` có đủ `79.863` dòng (`train=69.863`, `val=10.000`): sau khi bỏ đuôi `.jpg`, `bdd_attr_train.csv` khớp `3.426/6.999 (48,95%)`, xác nhận `data/attributes.py` đúng; riêng `bdd_attr_val.csv` khớp **`0/998`** mã ảnh đầy đủ (chỉ trùng tiền tố 8 ký tự khác frame ở `298/708` tiền tố = `42,09%`, tương ứng `342/998` ảnh = `34,27%`; `656/998` ảnh = `65,73%` không trùng tiền tố nào) → không suy diễn nhãn thời tiết từ tiền tố, chỉ dùng proxy độ sáng `L*` (`tau_L = 26,0`: `day_proxy=950`, `night_proxy=48`). | Đảm bảo ảnh khớp mask pixel và không gán nhãn sai từ frame khác | Toàn bộ bảng `bdd_val`, `T6`, `fig4`, Mục 4, Mục 5, Hạn chế (B2.3, B2.4, B4.5) |
| **(g)** | 12–13/12/2026 (`eb60994`) | Dữ liệu BDD100K tải qua mirror Hugging Face (`dronefreak/BDD100K-Semantic-Segmentation`, rev `233ec2560094bc5fa8f3b52c05becee98a1cbbd0`) và JSON thuộc tính từ Kaggle. | Trang chính thức BDD100K trả HTTP 403 | Toàn bộ run BDD100K, `README.md`, D.4, Mục 4 |
| **(h)** | 19/12/2026 (`9c2ebad`) | E6 đo với **`warmup=30`, `iters=200`, `1` lượt**, **chưa có FLOPs**, chưa ghi `run_idx`/driver/CUDA/ORT FP16 vào `latency.csv` so với D18/mục 6.8. Phiên bản thật **`Python 3.13.16`, `torch 2.11.0+cu130`, `onnx 1.23.2`, `onnxruntime 1.32.0`** nằm tại `results/e6/env_info_e6_e7.json`. *(Ghi ngoại lệ nếu không chạy lại B5.3.)* | Tận dụng gói benchmark E6 đã chạy cùng phiên E7 trên Kaggle `Tesla T4` | `T9_e6_latency`, `fig7` Pareto, `README.md`, Hạn chế |
| **(i)** | 16–20/12/2026 (`33c25fc`, `cf2aaa3`, `8ee1257`) | Mở rộng thực nghiệm **E7** (`R18a/b/c`, `R19-base`, `R19a/b` đa seed trên `segformer_b1`) để khảo sát ma trận hình học `2×2` và `ce_dice`/`ohem_ce_dice`. Ghi chú F.5 về `aug` lệch D5 (dòng 178) đã được xử lý trong `train.py` commit `33c25fc` (`aug đúng D5`). | Phân tích tác động của giữ mật độ điểm ảnh khi crop và hàm mất mát biên/mẫu khó | `T10`, `T12`, Mục 5, Kết luận |
| **(j)** | 29–31/12/2026 (`4822cb8`, `adf2842`) | Báo cáo chính thức chuyển từ `report/main.tex` sang `report/main_v2_khung.tex` → `report/main.pdf` (`18` trang kể cả bìa). | Hoàn thiện cấu trúc báo cáo, biên dịch thuần pdfLaTeX | `report/`, `README.md` |