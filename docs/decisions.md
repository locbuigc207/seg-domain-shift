# Phụ lục D — Nhật ký Quyết định Kỹ thuật (Chốt sau Session 2 / W2-09)

Tài liệu này khóa các thông số dữ liệu, tiền xử lý, chia tập và giao thức đánh giá cho toàn bộ các thực nghiệm từ **E1** trở đi.

## D1. Quy chuẩn nhãn 19 lớp & Điểm ảnh bỏ qua (`IGNORE = 255`)
- **Hệ nhãn chung:** 19 lớp ngữ nghĩa chuẩn Cityscapes `trainId` (`0..18`: `road`, `sidewalk`, `building`, `wall`, `fence`, `pole`, `traffic light`, `traffic sign`, `vegetation`, `terrain`, `sky`, `person`, `rider`, `car`, `truck`, `bus`, `train`, `motorcycle`, `bicycle`); mọi nhãn không hợp lệ hoặc vùng đệm mang giá trị `255`.
- **Cityscapes:** Chuyển đổi từ `gtFine/*_labelIds.png` bằng bảng ánh xạ chính thức `LABEL_ID_TO_TRAIN_ID` (`data/label_mapping.py`).
- **BDD100K:** Nhãn gốc từ `dronefreak/BDD100K-Semantic-Segmentation` đã ở không gian `trainId` `{0..18, 255}`, được kiểm định bằng `data/check_bdd100k.py`. Loại 1 ảnh `bdd_train` (`c6f16d47-8d658a6b`) và 2 ảnh `bdd_val` (`93664b65-00000000`, `a325c660-00000000`) không khớp kích thước hoặc thiếu nhãn.

## D4. Chuẩn hóa kích thước ảnh & Chia tập chống rò rỉ (`seed = 42`)
- **Kích thước chuẩn hóa (`data/prepare_datasets.py`):**
  - **Cityscapes (`1024×512` W×H):** `2.975` train + `500` val (JPG `quality=95`, PNG nhãn không nén).
  - **BDD100K (`1024×576` W×H):** `6.999` train + `998` val (6 ảnh xoay dọc `720×1280` đã được xoay ngang về `1280×720` trước khi thu nhỏ).
- **Chia tập chống rò rỉ (`data/make_splits.py`, `data/splits/*.txt`):**
  - `cs_train_core`: **2.414** ảnh (14 thành phố) | `cs_val_tune`: **561** ảnh (4 thành phố: `darmstadt`, `dusseldorf`, `monchengladbach`, `strasbourg` — tách theo thành phố để chống rò rỉ không gian).
  - `cs_val`: **500** ảnh (3 thành phố gốc của Cityscapes val).
  - `bdd_train_core`: **6.499** ảnh | `bdd_val_tune`: **500** ảnh (tách rời hoàn toàn từ `bdd_train`).
  - `bdd_train_unlab`: **6.999** ảnh (toàn bộ `bdd_train`, chỉ dùng ảnh không dùng nhãn cho UDA/Self-Training).
  - `bdd_val`: **998** ảnh (tập kiểm thử miền đích khóa cứng, chỉ dùng để báo cáo kết quả cuối).

## D5. Chuẩn hóa quang trắc & Tăng cường dữ liệu nhẹ
- **Thứ tự kênh & Chuẩn hóa:** Đọc BGR qua OpenCV -> chuyển `RGB` -> chia `255.0` -> chuẩn hóa ImageNet `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)` (`float32`, `(3, H, W)`).
- **Tăng cường dữ liệu huấn luyện (`apply_light_aug_d5`):** Lật ngang ngẫu nhiên ($p = 0{,}5$), co giãn tỷ lệ ngẫu nhiên trong $[0{,}8, 1{,}2]$ (ảnh dùng `INTER_AREA`/`INTER_LINEAR`, nhãn dùng `INTER_NEAREST`), đệm vùng thiếu bằng `0` cho ảnh và **`255` (`IGNORE`)** cho nhãn, cắt ngẫu nhiên về đúng `target_hw`, biến đổi độ sáng ($\pm 0{,}12$), tương phản ($[0{,}85, 1{,}15]$) và bão hòa màu ($[0{,}85, 1{,}15]$) với $p = 0{,}8$.

## D13. Hiệu chuẩn Proxy độ sáng CIELAB $L^*$ & Các lát cắt điều kiện đánh giá
- **Cơ sở thực nghiệm (`data/attributes.py`, `data/run_eda.py`):** Tỷ lệ khớp thuộc tính metadata JSON 100K là `3.426/6.999` (`48,95%`) trên `bdd_train` và `0/998` (`0,00%`) trên `bdd_val`.
- **Ngưỡng proxy khóa cứng:** Hiệu chuẩn trên `3.426` ảnh `bdd_train` khớp nhãn tối đa hóa chỉ số Youden cho ngưỡng:
  $$\tau_L = 26{,}0 \quad (\text{CIELAB } L^*_{\text{mean}} \in [0, 100])$$
  với `Youden's J = 0,9470`, `Recall(night) = 96,35%`, `Specificity(non-night) = 98,35%`, `F1(night) = 81,73%`.
- **Các lát cắt đánh giá khóa cứng cho E1–E6:**
  1. `bdd_val_all` ($n = 998$, `100,0%`): Đủ 19/19 lớp.
  2. `bdd_val_day_proxy` ($L^*_{\text{mean}} \ge 26{,}0$, $n = 950$, `95,19%`): Đủ 19/19 lớp.
  3. `bdd_val_night_proxy` ($L^*_{\text{mean}} < 26{,}0$, $n = 48$, `4,81%`): Có 14/19 lớp; 5 lớp vắng mặt trong GT (`rider`, `bus`, `train`, `motorcycle`, `bicycle`) được loại khỏi mẫu số khi tính mIoU của lát cắt này.
- **Lát cắt tinh chỉnh siêu tham số / ngưỡng chọn lọc (`bdd_val_tune`, $n = 500$):** `bdd_val_tune_all` ($n = 500$), `bdd_val_tune_day_proxy` ($n = 476$), `bdd_val_tune_night_proxy` ($n = 24$).
