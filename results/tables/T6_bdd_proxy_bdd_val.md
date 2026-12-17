## T6. Kết quả trên bdd_val theo timeofday_proxy (độ sáng L*, n=998)

| Run ID | Nhóm proxy | n ảnh | Quy tắc D13 | mIoU | 95% CI |
| --- | --- | --- | --- | --- | --- |
| E1-deeplabv3p_r50-cs-src-s42 | day_proxy | 950 | phân tích (>=100) | 0.4181 | [0.3999, 0.4339] |
| E1-deeplabv3p_r50-cs-src-s42 | night_proxy | 48 | tham khảo + CI (30-99) | 0.3269 | [0.2788, 0.3643] |
| E1-segformer_b1-cs-src-s42 | day_proxy | 950 | phân tích (>=100) | 0.4626 | [0.4428, 0.4750] |
| E1-segformer_b1-cs-src-s42 | night_proxy | 48 | tham khảo + CI (30-99) | 0.3134 | [0.2686, 0.3546] |
| E3-deeplabv3p_r50-bdd-orc-s42 | day_proxy | 950 | phân tích (>=100) | 0.5586 | [0.5383, 0.5734] |
| E3-deeplabv3p_r50-bdd-orc-s42 | night_proxy | 48 | tham khảo + CI (30-99) | 0.4952 | [0.4343, 0.5314] |
| E3-segformer_b1-bdd-orc-s42 | day_proxy | 950 | phân tích (>=100) | 0.5744 | [0.5517, 0.5917] |
| E3-segformer_b1-bdd-orc-s42 | night_proxy | 48 | tham khảo + CI (30-99) | 0.4870 | [0.4195, 0.5304] |
