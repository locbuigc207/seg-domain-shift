# Đóng góp của thành viên

| Ngày | Người làm | Mã tác vụ | Việc đã làm | Git commit |
| --- | --- | --- | --- | --- |
| 2026-12-12 | Bùi Gia Lộc | W1-01 | Gửi email giảng viên | — |
| 2026-12-12 | Bùi Gia Lộc | W1-02 | Chuẩn bị dữ liệu Cityscapes | — |
| 2026-12-13 | Bùi Gia Lộc | W1-05..09 | Dựng khung repo, mIoU + test, factory; khóa phiên bản (D20) và chốt Session 1 | `eb60994`, `37c377a`, `8084fe9` |
| 2026-12-13 | Bùi Gia Lộc | W2-04..09 | Tạo/kiểm chứng splits; bảng thuộc tính BDD100K và proxy độ sáng kênh L*; hoàn tất Dataset, EDA E0, chốt D13; khôi phục `docs/decisions.md` + mục F và test | `0d67a59`, `c1fc8c2`, `9bbd2ba`, `d5d078e` |
| 2026-12-16 | Bùi Gia Lộc | W2-07a/b | Cài đặt `train.py` (resume, aug đúng D5), `boundary`, `evaluate`, `aggregate` và 15 test; sửa `sys.path`, đọc/ghi UTF-8 không BOM cho JSON/`master.csv` (`38 passed`) | `33c25fc`, `ffab67d`, `6a4aaf2`, `6cee04f`, `f041944`, `39fcd05` |
| 2026-12-16 | Bùi Gia Lộc | W2-08, W3-01..02 | Chốt `N_iter=16000`, cổng G1, 9 config LR sweep (`T01–T09`); chốt LR và sinh 7 config E1 | `0e84c3d`, `efaa74f` |
| 2026-12-17 | Bùi Gia Lộc | W3-02..03, E1–E4 | Ghi kết quả E1 chính thức, D13/D15, sinh 2 config E3 Oracle; khôi phục UTF-8 docs, cài E2 corruptions và E4 UDA (`FDA+CBST+EMA`); xuất bảng T1–T7, biểu đồ và failure cases | `d0cad4f`, `62cd3ee`, `1cf05ab` |
| 2026-12-18 | Bùi Gia Lộc | E2, E4-core | Gộp 36 lượt E2 vào `master.csv`, xuất T8 (`mPC/rPC`) và `fig6`; gộp 12 lượt E4 core (`ctrl+p1`) và bổ sung 6 kiểm định paired bootstrap | `32a46e3`, `21935b1`, `13a2973`, `67f018d` |
| 2026-12-19 | Bùi Gia Lộc | E4-ablation | Gộp 6 lượt `cbst` ablation, thêm config `cbst_fda`/`cbst_saug` và kiểm định T5; chốt ablation E4 `2×2`, cập nhật T1–T8 và phân rã nhóm an toàn | `065e4cb`, `9dba6b7`, `118f39d` |
| 2026-12-19 | Bùi Gia Lộc | E6, E7 (D24) | Cài `ce_dice`, `ohem_ce`, rect crop, xuất ONNX và đo độ trễ; xuất T9, parity checks, R16/R17 và cập nhật `master.csv`; thêm config D24 (`R18b`, `R18c`, `R19`); siết `.gitignore` và lưu log huấn luyện E6/E7 (`segformer_b0`) | `9c2ebad`, `79ff386`, `d3e8ba0`, `5565105`, `cf2aaa3` |
| 2026-12-20 | Bùi Gia Lộc | E7 (D25–D27), `freeze-v1` | Tích hợp kết quả `R18b/R18c/R19`, paired bootstrap và lưu log `segformer_b1`; thêm config đa seed `s43/s44` cho `R19a/R19b`; chốt `freeze-v1` (D26/D27, parity T9, H7/H9, T11/T12) | `f41a749`, `fbed560`, `8ee1257`, `34f4565` |
| 2026-12-21 | Bùi Gia Lộc | E2-UNet, `report-v1` | Thêm kết quả Colab `E2-unet_r34` cùng `H3/H5/H8/fig8`, khôi phục UTF-8 (`D26–D27`, `T12`, `H7–H9`); biên dịch `report-v1` PDF 14 trang (tóm tắt E2 3 mô hình và ảnh chồng định tính) | `d419800`, `35117d2` |
| 2026-12-24 | Bùi Gia Lộc | `freeze-v2` | Đồng bộ `E2-unet_r34` vào `results/master.csv` (`468` dòng) và `configs/corruptions.yaml`, cập nhật `docs/decisions.md` (`55 passed`) | `9cb0d1e` |
| 2026-12-25 | Bùi Gia Lộc | `report-v2` | Cập nhật README/CONTRIBUTIONS, sửa `refs.bib`, T9, T5 (D15); biên dịch PDF 14 trang; dọn định dạng README | `a27db66`, `6f0ef1f` |
| 2026-12-29 | Bùi Gia Lộc | B2.3, D.5 | Sửa mã hóa UTF-8, ghi điểm lệch D.5, bổ sung log E1, `.mailmap` và test bootstrap; chuyển báo cáo sang thuần pdfLaTeX; chốt chẩn đoán khớp thuộc tính `bdd_val` | `1c9c13f`, `4822cb8`, `cdabd4c` |
| 2026-12-30 | Bùi Gia Lộc | W1-08 | Thêm ghi chú đọc bài báo, hoàn thiện mục 1–3 của báo cáo | `0734770` |
| 2026-12-31 | Bùi Gia Lộc | `report-v3` | Hoàn thiện `report/main.pdf` (18 trang); đối chiếu 43 run / 159 lượt đánh giá / 468 dòng | `adf2842` |

> **Ghi chú:** Dòng `submission` sẽ được bổ sung khi nộp.

## Thành viên nhóm & thống nhất định danh Git (`.mailmap`)

| Thành viên | MSSV | Git author gốc | Tên chuẩn | Trạng thái commit |
| --- | --- | --- | --- | --- |
| Bùi Gia Lộc | `20251085E` | `nightmare2207` (`darkrising2207@gmail.com`; trước đây ghi `Builoc`) | `Bùi Gia Lộc` | Đã chuẩn hóa qua `.mailmap` |
| Nguyễn Tuấn Kiệt | `20225203` | — | `Nguyễn Tuấn Kiệt` | Chưa có commit trên repo |

### Kiểm chứng `.mailmap`
```powershell
git shortlog -sne --all
```