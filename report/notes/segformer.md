# SegFormer — Xie et al. (NeurIPS 2021)

**Khóa BibTeX:** `xie2021segformer` — *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers* (vol. 34, tr. 12077–12090).

## 1. Bài toán & giả định
Xây dựng kiến trúc Transformer phân đoạn ngữ nghĩa vừa mạnh mẽ về ngữ cảnh toàn cục, vừa gọn nhẹ và bền vững trước thay đổi độ phân giải kiểm thử, khắc phục hai hạn chế của ViT/SETR: chỉ xuất một tỉ lệ và dùng mã hóa vị trí (*positional encoding*) cố định.

## 2. Ý chính (có thể vẽ lại)

    Input -> MiT Stage 1 (1/4)  -> Linear + Up(1x) --+
          -> MiT Stage 2 (1/8)  -> Linear + Up(2x) --+-> Concat -> MLP -> Logits (1/4)
          -> MiT Stage 3 (1/16) -> Linear + Up(4x) --+
          -> MiT Stage 4 (1/32) -> Linear + Up(8x) --+
      (Mỗi block MiT: Overlap Patch Embed -> Efficient SA -> Mix-FFN có DWConv 3x3)

- **Loại bỏ positional encoding cố định:** thay bằng **Mix-FFN** chứa tích chập chiều sâu $3 \times 3$ tự học thông tin vị trí cục bộ.
- **All-MLP decoder:** nhẹ, không cần tích chập nặng ở tầng giải mã; xuất logit ở độ phân giải $1/4$ rồi nội suy bilinear về kích thước gốc.

## 3. Công thức / độ phức tạp cốt lõi
Efficient Self-Attention rút gọn $K, V$ từ $N = H_i W_i$ về $N/R^2$ trước khi tính:
$$\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_{\text{head}}}}\right)V$$
Hạ độ phức tạp từ $O(N^2)$ xuống $O(N^2 / R^2)$. Mix-FFN: $\mathbf{x}_{\text{out}} = \mathrm{MLP}(\mathrm{GELU}(\mathrm{Conv}_{3\times 3}(\mathrm{MLP}(\mathbf{x}_{\text{in}})))) + \mathbf{x}_{\text{in}}$.

## 4. Kết quả tác giả (chỉ để tham chiếu)
Bài báo gốc ghi nhận các biến thể MiT-B0..B5 đạt tỉ lệ chính xác/hiệu năng vượt trội trên ADE20K, Cityscapes và kiểm thử bền vững Cityscapes-C *[đối chiếu số cụ thể ở bảng gốc PDF trước khi in]*. Không so trực tiếp với độ phân giải giảm của đề tài.

## 5. Điểm yếu / giả thuyết cần kiểm chứng trong đề tài
- Giải mã MLP ở $1/4$ độ phân giải có thể làm mềm ranh giới các lớp mảnh (`pole`, `traffic light`, `person`).
- Kiểm chứng trong đề tài: `segformer_b1` (13.68M) vượt CNN mạnh khi zero-shot `BDD100K` (`0.4503` vs `0.4095`), giữ bền nhất trước 6 họ nhiễu (`rPC=62.71%`), và tăng thêm mạnh khi huấn luyện toàn khung `1024×512` kết hợp `CE+Dice`/`OHEM`.