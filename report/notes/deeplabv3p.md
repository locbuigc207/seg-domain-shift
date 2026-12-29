# DeepLabV3+ — Chen et al. (ECCV 2018)

**Khóa BibTeX:** `chen2018deeplabv3p` — *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*.

## 1. Bài toán & giả định
Cân bằng hai mục tiêu mâu thuẫn trong phân đoạn ngữ nghĩa: giữ độ phân giải không gian đủ cao cho ranh giới sắc nét và mở rộng vùng tiếp nhận (*receptive field*) để nắm bắt ngữ cảnh đa tỉ lệ trên ảnh đường phố. Giả định mạng xương sống tiền huấn luyện ImageNet cung cấp đặc trưng phân cấp giàu ngữ nghĩa.

## 2. Ý chính (có thể vẽ lại)

    Input -> Backbone (output stride 16)
      |-- [tầng thấp 1/4] -> Conv 1x1 ---------+
      '-- [tầng sâu 1/16] -> ASPP đa tỉ lệ ----+-> Concat -> Conv 3x3 -> Upsample
                           (1x1, atrous r1/r2/r3, Image Pool)

- **Encoder:** tích chập giãn (*atrous convolution*) mở rộng vùng tiếp nhận mà không giảm kích thước bản đồ đặc trưng; **ASPP** song song bắt ngữ cảnh nhiều tỉ lệ.
- **Decoder:** ghép đặc trưng mức cao (đã upsample 4x) với đặc trưng mức thấp độ phân giải $1/4$ để khôi phục biên.
- **Depthwise separable convolution:** tách lọc không gian và trộn kênh $1 \times 1$ để hạ chi phí tính toán.

## 3. Công thức / độ phức tạp cốt lõi
Tích chập giãn 1D/2D: $y[i] = \sum_k x[i + r \cdot k]\,w[k]$ (hệ số giãn $r$). Độ phức tạp phép tích chập tách biệt giảm xấp xỉ theo tỉ lệ $1/C_{\text{out}} + 1/K^2$ so với tích chập tiêu chuẩn.

## 4. Kết quả tác giả (chỉ để tham chiếu)
Bài báo gốc báo cáo cải thiện rõ so với DeepLabV3 trên PASCAL VOC 2012 và Cityscapes (đặc biệt sắc nét vùng biên khi thêm nhánh decoder) *[đối chiếu số cụ thể ở bảng gốc trong PDF trước khi trích số]*. Không so trực tiếp với mIoU độ phân giải giảm ($1024 \times 512$ / $1024 \times 576$) của đề tài.

## 5. Điểm yếu / giả thuyết cần kiểm chứng trong đề tài
- Nhạy với lệch phân phối ánh sáng/phong cách khi chuyển `Cityscapes -> BDD100K` (thực tế: `deeplabv3p_r50` đạt cao nhất nội miền `0.7076` nhưng rớt mạnh nhất về `0.4095`, `pAcc=0.8291` do lỗi `sky`/`building`).
- Biến thể xương sống lớn tốn bộ nhớ và độ trễ hơn trên GPU đơn; cần đối chiếu với `MobileNetV2` và `SegFormer-B0/B1` trên biên Pareto.