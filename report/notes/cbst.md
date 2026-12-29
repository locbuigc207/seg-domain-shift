# CBST (Class-Balanced Self-Training) — Zou et al. (ECCV 2018)

**Khóa BibTeX:** `zou2018cbst` — *Unsupervised Domain Adaptation for Semantic Segmentation via Class-Balanced Self-Training* (tr. 289–305).

## 1. Bài toán & giả định
Tự huấn luyện lặp (*self-training*) trên miền đích không nhãn gặp thiên vị nghiêm trọng: dùng một ngưỡng tin cậy chung cho mọi lớp khiến mô hình chủ yếu giữ nhãn giả của lớp dễ/diện tích lớn (`road`, `sky`, `building`) và bỏ rơi lớp hiếm (`rider`, `traffic sign`, `bicycle`). CBST giả định độ tin cậy của mỗi lớp nên được chuẩn hóa riêng theo phân vị.

## 2. Ý chính (có thể vẽ lại)

    EMA teacher (alpha <= 0.999) -> Lô xt (tgt_batch_size=8) -> Phân phối xác suất max theo lớp c
                                                    |
                                        Chọn ngưỡng tau_c theo phân vị (1 - p_keep)
                                                    v
                                        Nhãn giả (prob >= tau_c; còn lại -> ignore 255)
                                                    |
                                        Tinh chỉnh M0 với L = L_src + lambda_tgt * L_tgt

Phiên bản gốc còn tích hợp **tiên nghiệm không gian (*spatial prior*)** và lặp nhiều vòng tăng dần tỉ lệ giữ nhãn giả.

## 3. Công thức / độ phức tạp cốt lõi
Tối ưu xen kẽ giữa sinh nhãn giả và cập nhật trọng số. Ngưỡng thích nghi dạng rút gọn dùng trong đề tài:
$$\tau_c = \mathrm{clip}_{[\tau_{\min},\,\tau_{\max}]}\!\left(Q_{1 - p_{\text{keep}}}(P_c)\right)$$
với $p_{\text{keep}} = 0.5$, $\tau_{\min} = 0.60$, $\tau_{\max} = 0.95$, làm mượt EMA ngưỡng hệ số $0.9$, $\lambda_{\text{tgt}} = 0.5$, EMA trọng số `0.999`.

## 4. Kết quả tác giả (chỉ để tham chiếu)
Bài báo gốc cho thấy CBST cải thiện rõ trên GTA5/SYNTHIA -> Cityscapes so với self-training ngưỡng cố định, đặc biệt ở các lớp ít xuất hiện *[đối chiếu số cụ thể ở bảng gốc PDF trước khi in]*.

## 5. Điểm yếu / giả thuyết cần kiểm chứng trong đề tài
- Nhạy với sai số xác suất vòng đầu: nếu mô hình nguồn tự tin sai trên ảnh tối/mưa, nhãn giả sai sẽ khuếch đại lỗi (thực tế: `deeplabv3p_r50` chỉ có CBST đơn lẻ rớt nặng ở `night_proxy` xuống `0.2284`, trong khi thêm FDA tăng lên `0.3798`).
- Phiên bản của đề tài **bỏ qua spatial prior** và **chạy 1 giai đoạn self-training trực tuyến với EMA teacher (tối đa 100k mẫu/lớp khi tính quantile)** (ghi rõ vào mục Hạn chế); đồng thời cần đối chứng ngân sách huấn luyện thêm `8.000` iter chỉ trên nguồn để tách lợi ích thật của nhãn giả.