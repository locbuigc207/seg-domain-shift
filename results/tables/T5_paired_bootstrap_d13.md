## T5. Kiểm định paired bootstrap (B=1000, seed=0, D13)

| So sánh | Tập | Vùng | Δ (A−B) | 95% CI | σ_b0 | Kết luận D13 |
| --- | --- | --- | --- | --- | --- | --- |
| D15 chọn CNN đại diện | cs_val_tune | conf | +0.0261 | [+0.0054, +0.0458] | 0.0012 | có ý nghĩa |
| E1 in-domain SegB1 vs DLv3+ | cs_val | conf | -0.0029 | [-0.0131, +0.0062] | 0.0079 | chưa phân biệt được |
| E1 zero-shot SegB1 vs DLv3+ | bdd_val | conf | +0.0409 | [+0.0286, +0.0534] | 0.0007 | có ý nghĩa |
| E1 zero-shot SegB1 vs UNet | bdd_val | conf | +0.0331 | [+0.0210, +0.0437] | 0.0007 | có ý nghĩa |
| E1 zero-shot UNet vs DLv3+ | bdd_val | conf | +0.0078 | [-0.0015, +0.0183] | 0.0007 | chưa phân biệt được |
| E3 Oracle SegB1 vs DLv3+ | bdd_val | conf | +0.0167 | [+0.0048, +0.0268] | 0.0007 | có ý nghĩa |
| E3 reverse BDD->CS SegB1 vs DLv3+ | cs_val | conf | +0.0059 | [-0.0041, +0.0163] | 0.0079 | chưa phân biệt được |
| Oracle gain DLv3+ | bdd_val | conf | +0.1440 | [+0.1249, +0.1614] | 0.0007 | có ý nghĩa |
| Oracle gain SegB1 | bdd_val | conf | +0.1199 | [+0.0991, +0.1389] | 0.0007 | có ý nghĩa |
| Dải biên 4px E1 SegB1 vs DLv3+ | bdd_val | conf_band | +0.0339 | [+0.0279, +0.0402] | 0.0007 | có ý nghĩa |
| Dải biên 4px E3 SegB1 vs DLv3+ | bdd_val | conf_band | +0.0056 | [-0.0010, +0.0118] | 0.0007 | chưa phân biệt được |
| E4 p1 vs E1 (deeplabv3p_r50) | bdd_val | conf | +0.1063 | [+0.0925, +0.1181] | 0.0007 | có ý nghĩa |
| E4 p1 vs ctrl (deeplabv3p_r50) | bdd_val | conf | +0.1062 | [+0.0919, +0.1179] | 0.0007 | có ý nghĩa |
| E4 p1 vs cbst (deeplabv3p_r50) | bdd_val | conf | +0.0902 | [+0.0753, +0.1046] | 0.0007 | có ý nghĩa |
| E4 cbst vs ctrl (deeplabv3p_r50) | bdd_val | conf | +0.0160 | [+0.0058, +0.0245] | 0.0007 | có ý nghĩa |
| E4 cbst_fda vs cbst (deeplabv3p_r50) | bdd_val | conf | +0.0769 | [+0.0648, +0.0885] | 0.0007 | có ý nghĩa |
| E4 cbst_saug vs cbst (deeplabv3p_r50) | bdd_val | conf | +0.0709 | [+0.0588, +0.0819] | 0.0007 | có ý nghĩa |
| E4 p1 vs cbst_fda (deeplabv3p_r50) | bdd_val | conf | +0.0133 | [+0.0043, +0.0221] | 0.0007 | có ý nghĩa |
| E4 p1 vs cbst_saug (deeplabv3p_r50) | bdd_val | conf | +0.0193 | [+0.0115, +0.0270] | 0.0007 | có ý nghĩa |
| E4 cbst_fda vs cbst_saug (deeplabv3p_r50) | bdd_val | conf | +0.0060 | [-0.0034, +0.0148] | 0.0007 | chưa phân biệt được |
| E4 cbst vs E1 cs_val (deeplabv3p_r50) | cs_val | conf | -0.0111 | [-0.0179, -0.0038] | 0.0079 | có ý nghĩa |
| E4 cbst_fda vs E1 cs_val (deeplabv3p_r50) | cs_val | conf | -0.0044 | [-0.0133, +0.0042] | 0.0079 | chưa phân biệt được |
| E4 cbst_saug vs E1 cs_val (deeplabv3p_r50) | cs_val | conf | -0.0032 | [-0.0139, +0.0086] | 0.0079 | chưa phân biệt được |
| E4 ctrl vs E1 (deeplabv3p_r50) | bdd_val | conf | +0.0001 | [-0.0046, +0.0049] | 0.0007 | chưa phân biệt được |
| E4 p1 vs E1 (segformer_b1) | bdd_val | conf | +0.0671 | [+0.0556, +0.0776] | 0.0007 | có ý nghĩa |
| E4 p1 vs ctrl (segformer_b1) | bdd_val | conf | +0.0706 | [+0.0583, +0.0816] | 0.0007 | có ý nghĩa |
| E4 p1 vs cbst (segformer_b1) | bdd_val | conf | +0.0179 | [+0.0065, +0.0278] | 0.0007 | có ý nghĩa |
| E4 cbst vs ctrl (segformer_b1) | bdd_val | conf | +0.0527 | [+0.0420, +0.0642] | 0.0007 | có ý nghĩa |
| E4 cbst_fda vs cbst (segformer_b1) | bdd_val | conf | +0.0207 | [+0.0107, +0.0305] | 0.0007 | có ý nghĩa |
| E4 cbst_saug vs cbst (segformer_b1) | bdd_val | conf | +0.0154 | [+0.0049, +0.0247] | 0.0007 | có ý nghĩa |
| E4 p1 vs cbst_fda (segformer_b1) | bdd_val | conf | -0.0028 | [-0.0109, +0.0043] | 0.0007 | chưa phân biệt được |
| E4 p1 vs cbst_saug (segformer_b1) | bdd_val | conf | +0.0025 | [-0.0030, +0.0080] | 0.0007 | chưa phân biệt được |
| E4 cbst_fda vs cbst_saug (segformer_b1) | bdd_val | conf | +0.0053 | [-0.0047, +0.0158] | 0.0007 | chưa phân biệt được |
| E4 cbst vs E1 cs_val (segformer_b1) | cs_val | conf | -0.0013 | [-0.0090, +0.0060] | 0.0079 | chưa phân biệt được |
| E4 cbst_fda vs E1 cs_val (segformer_b1) | cs_val | conf | -0.0015 | [-0.0112, +0.0080] | 0.0079 | chưa phân biệt được |
| E4 cbst_saug vs E1 cs_val (segformer_b1) | cs_val | conf | +0.0001 | [-0.0095, +0.0069] | 0.0079 | chưa phân biệt được |
| E4 ctrl vs E1 (segformer_b1) | bdd_val | conf | -0.0035 | [-0.0081, +0.0008] | 0.0007 | chưa phân biệt được |
| E4 p1 SegB1 vs DLv3+ | bdd_val | conf | +0.0017 | [-0.0123, +0.0170] | 0.0007 | chưa phân biệt được |
| Dải biên 4px E4 p1 SegB1 vs DLv3+ | bdd_val | conf_band | +0.0031 | [-0.0038, +0.0091] | 0.0007 | chưa phân biệt được |
| E4 p1 vs E3 Oracle (deeplabv3p_r50) | bdd_val | conf | -0.0377 | [-0.0561, -0.0203] | 0.0007 | có ý nghĩa |
| E4 p1 vs E3 Oracle (segformer_b1) | bdd_val | conf | -0.0528 | [-0.0724, -0.0326] | 0.0007 | có ý nghĩa |
| E4 p1 vs E1 cs_val (deeplabv3p_r50) | cs_val | conf | -0.0074 | [-0.0169, +0.0022] | 0.0079 | chưa phân biệt được |
| E4 p1 vs E1 cs_val (segformer_b1) | cs_val | conf | +0.0017 | [-0.0084, +0.0091] | 0.0079 | chưa phân biệt được |
| E4 cbst SegB1 vs DLv3+ | bdd_val | conf | +0.0740 | [+0.0599, +0.0879] | 0.0007 | có ý nghĩa |
| Dải biên 4px E4 cbst SegB1 vs DLv3+ | bdd_val | conf_band | +0.0346 | [+0.0280, +0.0415] | 0.0007 | có ý nghĩa |
| E4 cbst_fda SegB1 vs DLv3+ | bdd_val | conf | +0.0177 | [+0.0047, +0.0322] | 0.0007 | có ý nghĩa |
| Dải biên 4px E4 cbst_fda SegB1 vs DLv3+ | bdd_val | conf_band | +0.0066 | [-0.0005, +0.0130] | 0.0007 | chưa phân biệt được |
| E4 cbst_saug SegB1 vs DLv3+ | bdd_val | conf | +0.0185 | [+0.0065, +0.0312] | 0.0007 | có ý nghĩa |
| Dải biên 4px E4 cbst_saug SegB1 vs DLv3+ | bdd_val | conf_band | +0.0121 | [+0.0055, +0.0186] | 0.0007 | có ý nghĩa |
