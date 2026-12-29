# FDA (Fourier Domain Adaptation) — Yang & Soatto (CVPR 2020)

**Khóa BibTeX:** `yang2020fda` — *FDA: Fourier Domain Adaptation for Semantic Segmentation* (tr. 4085–4095).

## 1. Bài toán & giả định
Thích ứng miền không giám sát từ miền nguồn có nhãn sang miền đích không nhãn mà không cần huấn luyện mạng đối kháng (GAN). Giả định cốt lõi: thông tin **phong cách cấp thấp** (chiếu sáng, tông màu, tương phản) tập trung ở **biên độ tần số thấp** của phổ Fourier 2D, còn **cấu trúc ngữ nghĩa** gắn với **thành phần pha**.

## 2. Ý chính (có thể vẽ lại)

    Ảnh nguồn xs --FFT--> (As, Ps) --[thay ô vuông tâm beta từ At]--> (A_mix, Ps) --IFFT--> x_{s->t}
    Ảnh đích  xt --FFT--> (At, Pt)                                                      (giữ nhãn ys)

- Thực hiện từng kênh màu trên ảnh dải $[0, 1]$ trước chuẩn hóa ImageNet.
- Không tốn tham số học thêm, ổn định và dễ chèn trực tiếp vào pipeline tăng cường dữ liệu.

## 3. Công thức / độ phức tạp cốt lõi
Với mặt nạ nhị phân $M_\beta = 1$ ở khối vuông trung tâm nửa cạnh $b = \lfloor \beta \cdot \min(H, W) \rfloor$:
$$x_{s \rightarrow t} = \operatorname{clip}_{[0,1]}\!\left(\operatorname{Re}\!\left[\mathcal{F}^{-1}\!\left((M_\beta \odot \mathcal{A}_t + (1-M_\beta)\odot \mathcal{A}_s)\,e^{j\mathcal{P}_s}\right)\right]\right)$$
Độ phức tạp $O(HW \log(HW))$ nhờ FFT 2D.

## 4. Kết quả tác giả (chỉ để tham chiếu)
Bài báo gốc báo cáo FDA đạt hiệu quả thích ứng cạnh tranh trên GTA5/SYNTHIA -> Cityscapes khi kết hợp huấn luyện đa tỉ lệ $\beta$ và tự huấn luyện theo entropy *[đối chiếu số cụ thể ở bảng gốc PDF trước khi in]*.

## 5. Điểm yếu / giả thuyết cần kiểm chứng trong đề tài
- Khi $\beta$ lớn có thể sinh tạo tác gợn sáng/viền màu nhân tạo hoặc đổi màu sai ở vật thể gần nền sáng.
- Đề tài dùng $\beta = 0.05$ (`prob = 0.5`), chốt ngày `17/12/2026` (`62cd3ee`, sau kết quả zero-shot `d0cad4f`) thay vì mức khởi điểm `0.01`. Cần tách riêng đóng góp của FDA so với tăng cường mạnh qua ma trận `2×2` (`cbst`, `cbst_saug`, `cbst_fda`, `p1`).