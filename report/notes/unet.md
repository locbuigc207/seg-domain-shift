# U-Net — Ronneberger et al. (MICCAI 2015)

**Khóa BibTeX:** `ronneberger2015unet` — *U-Net: Convolutional Networks for Biomedical Image Segmentation* (LNCS 9351, tr. 234–241).

## 1. Bài toán & giả định
Phân đoạn ngữ nghĩa chính xác đến ranh giới chi tiết trong điều kiện tập dữ liệu huấn luyện hạn chế (ban đầu là ảnh y sinh), dựa trên giả định rằng thông tin định vị độ phân giải cao ở tầng nông có thể bổ trợ trực tiếp cho ngữ cảnh trừu tượng ở tầng sâu.

## 2. Ý chính (có thể vẽ lại)

    Encoder (down): E1 ---(skip)---> D1 -> Head 1x1
                     \              /
                      E2 -(skip)-> D2
                       \          /
                        Bottleneck

- **Nhánh co (contracting):** trích xuất đặc trưng đa mức qua tích chập và giảm mẫu.
- **Nhánh nở đối xứng (expanding):** nâng mẫu và **ghép kênh (concat)** với bản đồ đặc trưng tương ứng qua kết nối tắt (*skip connection*).

## 3. Công thức / độ phức tạp cốt lõi
Không gian đầu ra mỗi tầng decoder nối $F_{\text{dec}}^{(l)} = \mathrm{Conv}\!\bigl([\mathrm{Up}(F_{\text{dec}}^{(l+1)});\,F_{\text{enc}}^{(l)}]\bigr)$. Trong đề tài, nhánh encoder thay bằng `ResNet-34` tiền huấn luyện ImageNet (`smp.Unet`, ~24.44M tham số).

## 4. Kết quả tác giả (chỉ để tham chiếu)
U-Net dẫn đầu các bài toán phân đoạn tế bào/y sinh quy mô nhỏ nhờ bảo toàn biên và tăng cường biến dạng đàn hồi *[đối chiếu bảng gốc PDF nếu trích số]*. Không so trực tiếp với bài toán cảnh giao thông 19 lớp của đề tài.

## 5. Điểm yếu / giả thuyết cần kiểm chứng trong đề tài
- Vùng tiếp nhận toàn cục phụ thuộc độ sâu tích chập nên dễ thua kiến trúc có ASPP hoặc tự chú ý ở ngữ cảnh lớn.
- Giả thuyết cần kiểm: trên `Cityscapes`, `unet_r34` bám biên tương đối tốt nhưng kém `deeplabv3p_r50` nội miền (`0.6875` vs `0.7076`); ở nhiễu mờ (`defocus_blur`, `motion_blur`), kết nối tắt giúp giữ ổn định như thế nào so với Transformer.