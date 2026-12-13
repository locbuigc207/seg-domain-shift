# seg-domain-shift

Phân đoạn ngữ nghĩa cảnh đường phố (DeepLabv3+, U-Net, SegFormer) trên Cityscapes và BDD100K, đánh giá chuyển miền.
Trạng thái: Session 1 (hạ tầng). Chưa có kết quả thực nghiệm.

## Cài trên máy (Windows PowerShell, chỉ viết mã và test nhỏ)
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch torchvision segmentation-models-pytorch transformers numpy pyyaml pytest
    .\.venv\Scripts\python.exe -m pytest -q

## Chạy trên Colab / Kaggle
Mở `notebooks/colab_run.ipynb`.

## Dữ liệu
Không đưa dữ liệu vào repo (D21). Cityscapes: đặt biến môi trường `CITYSCAPES_DATASET`.

## Tài liệu
`docs/decisions.md`: giao thức D1–D23, mục [XÁC MINH], trạng thái.
