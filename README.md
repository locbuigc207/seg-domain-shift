# seg-domain-shift

Đánh giá dịch chuyển miền (*domain shift*), độ bền vững trước nhiễu nhân tạo, thích nghi miền không giám sát (UDA) và hiệu năng suy luận cho bài toán phân đoạn ngữ nghĩa cảnh đường phố trên **Cityscapes** (`cs_val`) và **BDD100K** (`bdd_val`).

- **Trạng thái:** Đã hoàn tất thực nghiệm E1 / E2 / E3 / E4 / E6 / E7 (mốc `freeze-v2`, đồng bộ `E2-unet_r34` vào `results/master.csv` với 159 lượt đánh giá / 468 dòng, `55 passed`).
- **Tài liệu quyết định:** `docs/decisions.md` (giao thức đánh giá, các quyết định thực nghiệm và nhật ký thay đổi).

## Tóm tắt kết quả chính (`subset_key=all`)

### E1 / E3 — Baseline in-domain, zero-shot & Oracle (`mIoU`)

| Mô hình | Params (M) | `cs_val` (E1) | `bdd_val` (E1) | `bdd_val` 95% CI | `bdd_val` (E3 Oracle) | `cs_val` (E3 reverse) | Gap E3−E1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `deeplabv3p_mnv2` | 4.38 | 0.6558 | 0.3864 | [0.3708, 0.4004] | — | — | — |
| `deeplabv3p_r50` | 26.68 | 0.7076 | 0.4095 | [0.3913, 0.4249] | 0.5535 | 0.5141 | 0.1440 |
| `segformer_b0` (s42/s43/s44) | 3.72 | 0.6600 / 0.6493 / 0.6446 | 0.4247 / 0.4234 / 0.4235 | [0.4066, 0.4366] (s42) | — | — | — |
| `segformer_b1` | 13.68 | 0.7047 | 0.4503 | [0.4318, 0.4642] | 0.5702 | 0.5200 | 0.1199 |
| `unet_r34` | 24.44 | 0.6875 | 0.4172 | [0.4028, 0.4294] | — | — | — |

### E4 — Thích nghi miền `CS -> BDD` (`mIoU`, `bdd_val`)

| Mô hình | `ctrl` | `cbst` | `cbst_saug` | `cbst_fda` | `p1` | Gap closed `p1` (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deeplabv3p_r50` | 0.4096 | 0.4256 | 0.4965 | 0.5025 | 0.5158 | 73.81% |
| `segformer_b1` | 0.4468 | 0.4995 | 0.5150 | 0.5202 | 0.5174 | 55.97% |

### E2 — Độ bền vững nhiễu nhân tạo (`cs_val`, 6 nhiễu × s1/s3/s5)

| Mô hình | `E1` sạch | `mPC` (18 lượt) | `rPC` (`mPC / clean`) |
| --- | ---: | ---: | ---: |
| `segformer_b1` | 0.7047 | 0.4419 | 62.71% |
| `deeplabv3p_r50` | 0.7076 | 0.3886 | 54.92% |
| `unet_r34` | 0.6875 | 0.3806 | 55.36% |

### E6 — Độ trễ suy luận (`512×1024`, Tesla T4, PyTorch `2.11.0+cu130`, `warmup=30`, `iters=200`)

| Mô hình | `pt_fp32` (ms / FPS) | `pt_amp_fp16` (ms / FPS) | `onnx_rt` (ms / FPS) | ONNX (MB) |
| --- | --- | --- | --- | ---: |
| `deeplabv3p_mnv2` | 17.57 / 56.91 | 10.34 / 96.73 | 24.55 / 40.73 | 16.70 |
| `deeplabv3p_r50` | 60.63 / 16.49 | 20.18 / 49.55 | 67.19 / 14.88 | 101.71 |
| `segformer_b0` | 26.92 / 37.15 | 18.97 / 52.71 | 33.99 / 29.42 | 14.35 |
| `segformer_b1` | 43.89 / 22.78 | 25.60 / 39.06 | 50.74 / 19.71 | 52.35 |
| `unet_r34` | 80.30 / 12.45 | 22.81 / 43.85 | 80.97 / 12.35 | 93.22 |

> Ghi chú: Cả 5 đồ thị ONNX xuất FP32 với `opset 17`; `e6_benchmark.log` chạy với `CUDAExecutionProvider;CPUExecutionProvider` (không lưu số phiên bản `onnxruntime`).

### E7 — Độ phân giải & hàm mất mát trên `segformer_b1` (`bdd_val`)

- `R18a` (`768×384` crop): `0.4610` (`+0.0107` vs `E1`, `p = 0.0060`)
- `R18b` (`resize768×384`): `0.4322` (`-0.0182` vs `E1`, `p = 0.0000`)
- `R18c` (`full1024×512`): `0.4633` (`+0.0130` vs `E1`, `p = 0.0000`)
- `R19a` (`full1024×512`, `ce_dice`, `n=3`): `0.4698 ± 0.0091` (`+0.0195` vs `E1`, `16.2%` gap)
- `R19b` (`full1024×512`, `ohem_ce_dice`, `n=3`): `0.4720 ± 0.0042` (`+0.0216` vs `E1`, `18.0%` gap; `p = 0.0160` vs `R18c`, `p = 0.2840` vs `R19a`)

## Cài đặt & Kiểm thử (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision segmentation-models-pytorch transformers numpy pyyaml pytest
.\.venv\Scripts\python.exe -m pytest -q


if (-not $FreezeV2Hash) { $FreezeV2Hash = (git rev-parse --short 'freeze-v2^{commit}').Trim() }
$Fence = ([string][char]96) * 3

$ReadmeTemplate = @'
# seg-domain-shift

Đánh giá dịch chuyển miền (*domain shift*), độ bền vững trước nhiễu nhân tạo, thích nghi miền không giám sát (UDA) và hiệu năng suy luận cho bài toán phân đoạn ngữ nghĩa cảnh đường phố trên **Cityscapes** (`cs_val`) và **BDD100K** (`bdd_val`).

- **Trạng thái:** Đã hoàn tất thực nghiệm E1 / E2 / E3 / E4 / E6 / E7 (mốc `freeze-v2`, đồng bộ `E2-unet_r34` vào `results/master.csv` với 159 lượt đánh giá / 468 dòng, `55 passed`).
- **Tài liệu quyết định:** `docs/decisions.md` (giao thức đánh giá, các quyết định thực nghiệm và nhật ký thay đổi).

## Tóm tắt kết quả chính (`subset_key=all`)

### E1 / E3 — Baseline in-domain, zero-shot & Oracle (`mIoU`)

| Mô hình | Params (M) | `cs_val` (E1) | `bdd_val` (E1) | `bdd_val` 95% CI | `bdd_val` (E3 Oracle) | `cs_val` (E3 reverse) | Gap E3−E1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `deeplabv3p_mnv2` | 4.38 | 0.6558 | 0.3864 | [0.3708, 0.4004] | — | — | — |
| `deeplabv3p_r50` | 26.68 | 0.7076 | 0.4095 | [0.3913, 0.4249] | 0.5535 | 0.5141 | 0.1440 |
| `segformer_b0` (s42/s43/s44) | 3.72 | 0.6600 / 0.6493 / 0.6446 | 0.4247 / 0.4234 / 0.4235 | [0.4066, 0.4366] (s42) | — | — | — |
| `segformer_b1` | 13.68 | 0.7047 | 0.4503 | [0.4318, 0.4642] | 0.5702 | 0.5200 | 0.1199 |
| `unet_r34` | 24.44 | 0.6875 | 0.4172 | [0.4028, 0.4294] | — | — | — |

### E4 — Thích nghi miền `CS -> BDD` (`mIoU`, `bdd_val`)

| Mô hình | `ctrl` | `cbst` | `cbst_saug` | `cbst_fda` | `p1` | Gap closed `p1` (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deeplabv3p_r50` | 0.4096 | 0.4256 | 0.4965 | 0.5025 | 0.5158 | 73.81% |
| `segformer_b1` | 0.4468 | 0.4995 | 0.5150 | 0.5202 | 0.5174 | 55.97% |

### E2 — Độ bền vững nhiễu nhân tạo (`cs_val`, 6 nhiễu × s1/s3/s5)

| Mô hình | `E1` sạch | `mPC` (18 lượt) | `rPC` (`mPC / clean`) |
| --- | ---: | ---: | ---: |
| `segformer_b1` | 0.7047 | 0.4419 | 62.71% |
| `deeplabv3p_r50` | 0.7076 | 0.3886 | 54.92% |
| `unet_r34` | 0.6875 | 0.3806 | 55.36% |

### E6 — Độ trễ suy luận (`512×1024`, Tesla T4, PyTorch `2.11.0+cu130`, `warmup=30`, `iters=200`)

| Mô hình | `pt_fp32` (ms / FPS) | `pt_amp_fp16` (ms / FPS) | `onnx_rt` (ms / FPS) | ONNX (MB) |
| --- | --- | --- | --- | ---: |
| `deeplabv3p_mnv2` | 17.57 / 56.91 | 10.34 / 96.73 | 24.55 / 40.73 | 16.70 |
| `deeplabv3p_r50` | 60.63 / 16.49 | 20.18 / 49.55 | 67.19 / 14.88 | 101.71 |
| `segformer_b0` | 26.92 / 37.15 | 18.97 / 52.71 | 33.99 / 29.42 | 14.35 |
| `segformer_b1` | 43.89 / 22.78 | 25.60 / 39.06 | 50.74 / 19.71 | 52.35 |
| `unet_r34` | 80.30 / 12.45 | 22.81 / 43.85 | 80.97 / 12.35 | 93.22 |

> Ghi chú: Cả 5 đồ thị ONNX xuất FP32 với `opset 17`; `e6_benchmark.log` chạy với `CUDAExecutionProvider;CPUExecutionProvider` (không lưu số phiên bản `onnxruntime`).

### E7 — Độ phân giải & hàm mất mát trên `segformer_b1` (`bdd_val`)

- `R18a` (`768×384` crop): `0.4610` (`+0.0107` vs `E1`, `p = 0.0060`)
- `R18b` (`resize768×384`): `0.4322` (`-0.0182` vs `E1`, `p = 0.0000`)
- `R18c` (`full1024×512`): `0.4633` (`+0.0130` vs `E1`, `p = 0.0000`)
- `R19a` (`full1024×512`, `ce_dice`, `n=3`): `0.4698 ± 0.0091` (`+0.0195` vs `E1`, `16.2%` gap)
- `R19b` (`full1024×512`, `ohem_ce_dice`, `n=3`): `0.4720 ± 0.0042` (`+0.0216` vs `E1`, `18.0%` gap; `p = 0.0160` vs `R18c`, `p = 0.2840` vs `R19a`)

## Cài đặt & Kiểm thử (Windows PowerShell)

__PS_FENCE__
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision segmentation-models-pytorch transformers numpy pyyaml pytest
.\.venv\Scripts\python.exe -m pytest -q
__END_FENCE__

## Chạy thực nghiệm & Báo cáo

- Huấn luyện / suy luận GPU: `notebooks/colab_run.ipynb` (Colab T4 và Kaggle T4; lưu ý chênh lệch phiên bản PyTorch giữa Colab `2.14.1+cu130` và benchmark `latency.csv` dùng `2.11.0+cu130`).
- Tổng hợp dữ liệu: `.\.venv\Scripts\python.exe results/aggregate.py` -> `results/master.csv`.
- Dữ liệu: Không đưa dữ liệu vào repo. Các script trong `data/*.py` dùng mặc định Windows `D:\datasets\...` và có thể ghi đè qua cờ CLI (`--proc-dir`, `--cs-root`, `--bdd-root`, ...); `evaluate.py` tự dò `/content/data_proc`, `D:\datasets\data_proc` và `data_proc`.
- Báo cáo LaTeX: mã nguồn tại `report/` (`main.tex`, `refs.bib`, `generated_tables/`). Các bảng chính gồm `body_T1.tex`, `body_T4.tex`, `body_T5_key.tex`, `body_T6_proxy.tex`, `body_T8_e2_3models.tex`, `body_T9_lat.tex`, `body_T10_key.tex`, `body_T12_clean.tex`.