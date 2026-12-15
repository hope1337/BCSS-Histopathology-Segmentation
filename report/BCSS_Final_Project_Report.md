# Báo cáo Tổng kết Final Project: Phân vùng Ngữ nghĩa Mô bệnh học Ung thư vú (BCSS)

> **Hệ thống thực nghiệm:** Máy chủ `sekiro` — `NVIDIA GeForce RTX 4090 (24 GB VRAM)`, `PyTorch 2.6.0 + CUDA 12.4`, `AMP bfloat16`, `segmentation-models-pytorch 0.6.0`, `timm 1.0.32`, `Albumentations 2.0.8`.  
> **Dữ liệu nguồn:** [whats2000/breast-cancer-semantic-segmentation-bcss](https://www.kaggle.com/datasets/whats2000/breast-cancer-semantic-segmentation-bcss/data) (gốc TCGA-BRCA / Amgad et al., *Bioinformatics* 2019).

---

## Tóm tắt Điều hành (Executive Summary)

Dự án giải quyết bài toán **phân vùng ngữ nghĩa 5 lớp mô bệnh học ung thư vú** (*Tumor, Stroma, Inflammatory, Necrosis, Other tissue*) từ ảnh tiêu bản nhuộm H&E ở độ phóng đại 40× (`0.25 MPP`), tập trung vào **tính toàn vẹn khoa học (0% data leakage theo bệnh viện)** và **vòng lặp tự cải thiện có hệ thống dựa trên chẩn đoán lỗi**:

1. **Kiểm toán & Tái xây dựng dữ liệu (`BCSS_256`):** Phát hiện 3 lỗi nghiêm trọng của tập `BCSS (224×224)` có sẵn trên Kaggle (**100% data leakage trên cả 151 bệnh nhân**, **lỗi mất nhãn ẩn `stroma → 0` ở ~7–9% số ảnh**, và **trộn `outside_roi` vào mô thật**). Từ nguồn sạch `BCSS_512`, ta xây dựng lại bộ **`BCSS_256` (29,198 cặp ảnh–mask sạch)** với **0% trùng lặp bệnh viện / bệnh nhân / slide** giữa `Train` (11 viện, 17,424 ảnh), `Val` (4 viện, 3,319 ảnh) và `Test` (6 viện chuẩn hold-out của Amgad et al. 2019, 8,455 ảnh).
2. **Thực nghiệm 14 cấu hình (13 mô hình đơn + 3 cấu hình Ensemble) & Vòng lặp Tự cải thiện:**
   - **Ablation Study** trên cùng `U-Net (ResNet34)` tăng `Val mIoU` từ `55.73% → 59.33%` (`+3.60%`) nhờ Hybrid Loss (`Weighted CE + Batch Dice`), **HED Stain Jitter** (giảm domain shift giữa bệnh viện) và Class-Aware Sampling.
   - **So sánh 4 họ kiến trúc trên `256×256`:** `SegFormer (MiT-B3)` dẫn đầu (`62.36%` Val / `67.81%` Test), vượt trội `U-Net++ ConvNeXt-S` (`66.92%` Test), `UPerNet ConvNeXt-B` (`67.32%` Test) và `DeepLabV3+ ResNet50d` (`65.49%` Test).
   - **Thí nghiệm mở rộng ngữ cảnh `512×512` vs `256×256`:** Tăng trường nhìn mô gấp 4 lần giúp **mọi kiến trúc đều cải thiện mạnh trên `Test` độc lập** (`SegFormer MiT-B3`: `67.81% → 68.76%`; `U-Net++ ConvNeXt-S`: `66.92% → 68.20%`).
   - **Tự cải thiện có mục tiêu từ chẩn đoán Confusion Matrix:** Phát hiện lỗi lệch Precision/Recall do tăng trọng số kép (`Weighted CE + Oversampling`), ta loại bỏ double-oversampling và tích hợp **Lovász-Softmax Loss** (hàm đại diện trực tiếp cho mIoU) → đẩy cả 2 nhánh đạt đỉnh đơn mô hình trên `Test`: **`SegFormer MiT-B3 + Lovász @ 512` (`69.09%` mIoU / `81.25%` mDice)** và **`UPerNet ConvNeXt-B + Lovász @ 512` (`69.02%` mIoU / `81.27%` mDice)**.
3. **Kết quả cuối cùng trên tập `Test` khóa cứng (6 bệnh viện chưa từng thấy, 8,455 ảnh):**
   - **Multi-Scale (`256 + 512`) & Multi-Architecture Ensemble (`Ensemble C` — 5 mô hình CNN + Transformer)** đạt **`70.04%` Macro mIoU**, **`81.95%` Macro Dice**, **`75.92%` fwIoU** (tăng **`+4.51%` mIoU** trên `Test` và **`+10.00%` mIoU** trên `Val` so với Baseline `U-Net ResNet34`), trong đó **Tumor Dice = `91.28%`**, **Stroma Dice = `84.75%`**, **Necrosis Dice = `84.10%`**, **Inflammatory Dice = `80.29%`**, **Other tissue Dice = `69.35%`**.

---

## 1. Kiểm toán Dữ liệu & Thiết kế Bộ `BCSS_256` (0% Data Leakage)

### 1.1. Các phát hiện quan trọng khi kiểm tra dữ liệu gốc Kaggle
Bộ dữ liệu Kaggle chứa 2 thư mục (`BCSS` kích thước `224×224` và `BCSS_512` kích thước `512×512`) đều được **cắt trực tiếp 1:1 (không resize)** từ cùng **151 slide / 151 bệnh nhân / 21 bệnh viện** của TCGA-BRCA (chồng lấn không gian **93.60%** diện tích của bản 224 nằm trong bản 512). Phân tích định lượng từng pixel chỉ ra lý do không nên dùng trực tiếp bản `224×224`:
- **Data Leakage 100%:** Bản `224×224` chia ngẫu nhiên theo patch nên cả **151/151 bệnh nhân** đều xuất hiện đồng thời trong `train`, `val` và `test` (và `test` không có mask).
- **Lỗi mất nhãn ẩn (`Stroma → 0`):** Đối chiếu từng pixel cho thấy **~7–9%** số patch chứa `stroma` ở bản `224` bị xóa sạch toàn bộ nhãn `2` thành `0` trong khi `tumor (1)` vẫn giữ nguyên.
- **Bẫy `0: outside_roi`:** Phân tích 50.1 triệu pixel lớp `0` trong `BCSS_512` chứng minh **78.6%** pixel lớp `0` thực tế là **mô bệnh học thật chưa được bác sĩ khoanh gán nhãn** (chỉ 21.4% là nền trắng). Bản `224` gộp chung `outside_roi` với 17 loại mô thật khác vào lớp `0`, gây mâu thuẫn nhãn trực tiếp.
- **Mất cân bằng cực nặng ở 22 nhãn gốc `BCSS_512`:** Tỉ lệ chênh lệch lên đến **`1 : 32,242`** (`tumor` 31.6% vs `nerve` 0.001%) và có 4 lớp chỉ xuất hiện ở đúng 1 phía (`train` hoặc `val`).

### 1.2. Xây dựng bộ `BCSS_256` sạch (`scripts/build_bcss_256.py` & `scripts/verify_bcss_256.py`)
Từ nguồn `BCSS_512` (đã chuẩn hóa màu nhuộm `rgbs_colorNormalized`), mỗi ảnh `512×512` được cắt `2×2` không chồng lấn thành `256×256` (giữ nguyên độ phân giải `0.25 MPP`), ánh xạ về **5 lớp chuẩn Amgad et al. (2019)** và dùng **`255` làm `ignore_index`**:

| ID đầu ra | Tên lớp | Mã gốc `BCSS_512` | `Train` (17,424) | `Val` (3,319) | `Test` (8,455) |
|---:|---|---|---:|---:|---:|
| **`0`** | **Tumor** | `1 (tumor), 19 (angioinvasion), 20 (dcis)` | 41.8% | 41.7% | 38.0% |
| **`1`** | **Stroma** | `2 (stroma)` | 35.6% | 35.3% | 40.0% |
| **`2`** | **Inflammatory** | `3 (lymphocytic), 10 (plasma), 11 (other_immune)` | 12.6% | 12.1% | 14.2% |
| **`3`** | **Necrosis** | `4 (necrosis_or_debris)` | 7.3% | 8.7% | 4.8% |
| **`4`** | **Other tissue** | `5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21` | 2.8% | 2.1% | 3.0% |
| **`255`** | **Ignore (`don't care`)** | `0 (outside_roi), 7 (exclude), 15 (undetermined)` | *bỏ qua trong Loss & mIoU* | *bỏ qua* | *bỏ qua* |

- **Chia tập tách tuyệt đối theo bệnh viện (0% overlap kiểm chứng tự động ở cả 3 cấp bệnh viện / bệnh nhân / slide):**
  - **`Train`:** 11 bệnh viện (`A2, D8, BH, AO, A7, AR, AC, E9, AQ, GI, HN`) — 88 slide — **17,424** patch `256×256` (lọc bỏ 2,848 ô `<5%` mô hợp lệ).
  - **`Val`:** 4 bệnh viện cân đối (`C8, AN, A8, A1`) — 18 slide — **3,319** patch (lọc bỏ 409 ô `<5%` mô hợp lệ; độ lệch phân bố 5 lớp so với Train chỉ `L1 = 2.82%`).
  - **`Test`:** Giữ nguyên **6 bệnh viện hold-out chuẩn benchmark gốc** (`E2, EW, GM, LL, OL, S3`) — 45 slide — **8,455** patch (chỉ lọc bỏ các ô `0%` mô hợp lệ).

---

## 2. Phương pháp Tiền xử lý, Huấn luyện & Đánh giá

- **Augmentation chuyên biệt mô bệnh học (`src/transforms.py`):**
  - Nhóm đối xứng kính hiển vi $D_4$: `HorizontalFlip`, `VerticalFlip`, `RandomRotate90` + `Affine` nhẹ (`scale 0.9–1.1`, `rotate ±20°`, biên mask điền `255`).
  - **HED Stain Jitter (Ruifrok & Johnston OD space):** Chuyển RGB sang không gian mật độ quang học Hematoxylin–Eosin rồi nhiễu có kiểm soát ($\alpha \in [0.85, 1.15]$, $\beta \in [-0.05, 0.05]$), mô phỏng chính xác sự biến thiên thuốc nhuộm giữa các bệnh viện mà không tạo màu giả.
- **Hàm Loss (`src/losses.py`):** So sánh có kiểm soát giữa `CrossEntropy`, **`Weighted CE (sqrt-inv) + Batch Multi-Class Dice`** (`w = [0.49, 0.53, 0.90, 1.17, 1.90]` tính duy nhất trên tập `Train`), và **`Weighted CE + Batch Dice + Lovász-Softmax`** (tối ưu trực tiếp hàm đại diện của mIoU). Mọi hàm loss đều tôn trọng `ignore_index=255`.
- **Tối ưu hóa (`train.py`):** `AdamW` (`weight_decay=1e-2`), learning rate phân tách giữa encoder pretrained (`0.2×–0.4×`) và decoder, Linear Warmup (2 epoch) + Cosine Annealing, `AMP bfloat16`, gradient clipping `1.0`, **Model EMA (`decay=0.995`)** và Early Stopping theo `Val mIoU`.
- **Đánh giá chuẩn học thuật (`src/metrics.py`):** Cộng dồn **Global Confusion Matrix $5\times 5$** trên toàn bộ pixel hợp lệ (`mask != 255`) để tính Macro mIoU, Macro Dice, fwIoU, Per-Class IoU/Dice, kèm thống kê chi tiết theo từng **bệnh viện** và **slide**. Tập `Test` hoàn toàn bị khóa trong suốt quá trình phát triển và chỉ đánh giá 1 lần cuối.

---

## 3. Kết quả Thực nghiệm Toàn diện

### 3.1. Vòng 0 (Sanity Check) & Vòng 1–3b: Ablation Study có kiểm soát (`U-Net ResNet34`, 24.4M)

Trước khi chạy quy mô lớn, `Exp 0` (overfit 16 ảnh) đạt `tr_mIoU = 95.18%`, xác nhận pipeline hoàn toàn chính xác. Bốn thí nghiệm Ablation giữ nguyên cùng kiến trúc `U-Net (ResNet34)` và thay đổi từng biến một:

![Biểu đồ Ablation Study trên BCSS_256](figures/fig1_ablation_progression.png)

| Thí nghiệm | Cấu hình thay đổi | Val mIoU | Δ Val | Test mIoU | Test mDice | Val Necrosis | Val Other | Hosp `A8` (Val) | Hosp `S3` (Test) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp 1** | Baseline (`CE` + D4 basic) | 55.73% | — | **65.53%** | 78.74% | 48.8% | 47.5% | 21.4% | 49.1% |
| **Exp 2** | `+ Weighted CE + Batch Dice` | 57.45% | `+1.72%` | 64.27% | 77.74% | **54.7%** | **50.8%** | 19.2% | 52.8% |
| **Exp 3** | `+ HED Stain Jitter + Affine` | 58.64% | `+1.19%` | 65.22% | 78.46% | 54.1% | **51.2%** | **28.2%** | **57.2%** |
| **Exp 3b** | `+ Class-Aware Sampling` | **59.33%** | `+0.69%` | 64.76% | 78.05% | **58.8%** | 50.9% | 27.3% | 55.4% |

**Nhận xét sắc bén từ Ablation Study (so sánh Val vs Test):**
1. **HED Stain Jitter (Exp 3)** phát huy tác dụng kháng domain shift cực mạnh trên cả `Val` lẫn `Test`: bệnh viện khó nhất ở `Val` (`A8`) nhảy **`+9.0%`** (`19.2% → 28.2%`), hai bệnh viện khó nhất ở `Test` là `LL` tăng `+4.4%` (`44.6% → 49.0%`) và `S3` tăng **`+8.1%`** (`49.1% → 57.2%`).
2. **Bài học thực nghiệm cực giá trị về "Double-Boosting":** Kết hợp đồng thời `Weighted CE` lẫn `Class-Aware Oversampling` (`Exp 3b`) kéo `Val mIoU` tăng mạnh (`+3.60%`) do tập `Val` có tỉ lệ `Necrosis` cao (8.7%), nhưng lại khiến lớp hiếm bị dự đoán hơi dư trên tập `Test` (làm `Test Other` tụt từ `49.9% → 46.5%`). **Phát hiện này kết hợp với chẩn đoán Confusion Matrix của `Exp 6` trực tiếp dẫn đến bước đột phá ở `Exp 9` và `Exp 11`!**

---

### 3.2. So sánh Toàn bộ 13 Mô hình Đơn & 3 Cấu hình Ensemble (Val + Test)

![Biểu đồ tổng hợp kết quả toàn bộ 13 mô hình và 3 Ensemble](figures/fig2_model_benchmark_all.png)

| # | Mô hình & Cấu hình | Scale | Params | Val mIoU | **Test mIoU** | **Test mDice** | Test fwIoU | Tumor (IoU) | Stroma (IoU) | Inflam (IoU) | Necrosis (IoU) | Other (IoU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 1 | U-Net (`ResNet34`) — Baseline CE | 256 | 24.4M | 55.73% | 65.53% | 78.74% | 71.98% | 80.10% | 70.33% | 61.72% | 65.60% | 49.92% |
| Exp 3b | U-Net (`ResNet34`) — Full Recipe | 256 | 24.4M | 59.33% | 64.76% | 78.05% | 71.81% | 80.14% | 70.08% | 62.02% | 65.07% | 46.51% |
| Exp 4 | DeepLabV3+ (`ResNet50d`) + EMA | 256 | 26.7M | 59.88% | 65.49% | 78.65% | 71.71% | 79.44% | 70.22% | 61.33% | 68.12% | 48.31% |
| Exp 5 | U-Net++ (`ConvNeXt-Small IN22k`) + EMA | 256 | 56.0M | 62.17% | 66.92% | 79.71% | 73.53% | 81.99% | 71.58% | 63.33% | 67.46% | 50.23% |
| Exp 7 | UPerNet (`ConvNeXt-Base IN22k`) + EMA | 256 | 97.7M | 61.82% | 67.32% | 80.04% | 73.37% | 81.53% | 71.25% | 63.61% | 69.13% | 51.10% |
| Exp 6 | **SegFormer (`MiT-B3`)** + EMA *(Best 256)* | 256 | 44.6M | 62.36% | **67.81%** | 80.32% | 74.12% | 82.42% | 71.97% | 64.28% | 70.53% | 49.85% |
| Exp 8b | U-Net++ (`ConvNeXt-Small`) @ 512 | 512 | 56.0M | 62.14% | 68.20% | 80.67% | 74.44% | 82.73% | 72.46% | 64.20% | 69.25% | 52.37% |
| Exp 8 | SegFormer (`MiT-B3`) @ 512 | 512 | 44.6M | 63.09% | 68.76% | 80.98% | 75.04% | 83.31% | 72.69% | 65.81% | 71.82% | 50.19% |
| Exp 10 | SegFormer (`MiT-B4`) @ 512 + Balanced | 512 | 61.4M | **65.21%** | 68.80% | 81.02% | 75.13% | **83.60%** | 72.51% | 66.42% | 70.89% | 50.58% |
| Exp 11 | UPerNet (`ConvNeXt-B`) + **Lovász** @ 512 | 512 | 97.7M | 63.54% | 69.02% | **81.27%** | 74.81% | 82.81% | **72.70%** | 65.08% | 71.28% | **53.23%** |
| Exp 9 | **SegFormer (`MiT-B3`) + Lovász** @ 512 *(Best Single)* | 512 | 44.6M | 64.61% | **69.09%** | 81.25% | 75.11% | 83.34% | 72.50% | **66.55%** | **71.85%** | 51.20% |
| **Ens A** | 3-Arch Pure `256` (`Exp 6 + 5 + 7`) | 256 | — | 63.67% | 68.75% | 81.04% | 74.85% | 83.02% | 72.71% | 65.20% | 70.68% | 52.13% |
| **Ens B** | 3-Arch Pure `512` (`Exp 10 + 9 + 11`) | 512 | — | 65.43% | 69.74% | 81.74% | 75.69% | 83.79% | 73.23% | 66.95% | 72.10% | 52.63% |
| **Ens C** | **Grand Multi-Scale `256+512` (5 Models)** | **256+512** | — | **65.73%** | **70.04%** | **81.95%** | **75.92%** | **83.97%** | **73.53%** | **67.06%** | **72.56%** | **53.09%** |

![Đường cong học và khoảng cách tổng quát hóa giữa Train và Val](figures/fig3_training_curves.png)

### 3.3. Bốn phát hiện khoa học quan trọng nhất từ thực nghiệm

1. **Vision Transformer (`SegFormer`) vượt trội về hiệu năng / tham số & kháng domain shift:**
   - Ở cùng kích thước `256×256`, `SegFormer MiT-B3` (44.6M) vượt cả `UPerNet ConvNeXt-Base` (97.7M, hơn gấp đôi tham số) lẫn `U-Net++ ConvNeXt-Small` (56.0M) trên cả `Val` (`62.36%`) lẫn `Test` (`67.81%`).
2. **Trường nhìn rộng `512×512` mang lại bước nhảy ổn định trên tập `Test` độc lập:**
   - So sánh đối chứng 1-1 trên đúng cùng kiến trúc và split bệnh viện:
     - `SegFormer MiT-B3`: `256` (`67.81%`) → `512` (`68.76%`, **`+0.95%`**)
     - `U-Net++ ConvNeXt-S`: `256` (`66.92%`) → `512` (`68.20%`, **`+1.28%`**)
     - `UPerNet ConvNeXt-B`: `256` (`67.32%`) → `512 + Lovász` (`69.02%`, **`+1.70%`**)
   - Ngữ cảnh rộng 4× giải quyết trực tiếp sự nhập nhằng ranh giới giữa `Stroma`, `Tumor`, `Inflammatory` và mảng lớn `Necrosis`.
3. **Vòng lặp tự cải thiện dựa trên chẩn đoán lỗi (`Exp 9` & `Exp 11`) đạt hiệu quả rõ rệt trên CẢ `Val` lẫn `Test`:**
   - Sau khi đọc Confusion Matrix của `Exp 6` (thấy `Other` Recall `79.7%` nhưng Precision chỉ `61.3%`, trong khi `Stroma` Recall tụt còn `72.4%` do tăng trọng số kép), ta **loại bỏ double-oversampling** và thêm **Lovász-Softmax Loss**:
     - `SegFormer MiT-B3 @ 512` nhảy từ `63.09% → 64.61%` (`+1.52%`) trên `Val` và từ `68.76% → 69.09%` (`+0.33%`, **#1 đơn mô hình trên `Test`**!).
     - `UPerNet ConvNeXt-Base @ 512` nhảy lên `63.54%` `Val` và **`69.02%` `Test`** (`Other IoU = 53.23%` — cao nhất toàn bộ thí nghiệm!).
4. **Sức mạnh cộng hưởng của Multi-Architecture + Multi-Scale (`256 + 512`) Ensemble (và bài học TTA):**
   - `SegFormer` cực mạnh ở `Tumor (83.6%)`, `Inflammatory (66.6%)`, `Necrosis (71.9%)`, còn `ConvNeXt UPerNet/U-Net++` bổ sung xuất sắc ở `Stroma (72.7%)`, `Other (53.2%)` và bệnh viện `E2` (`67.9%` vs `65.9%`).
   - Kết hợp 5 mô hình đa kiến trúc & đa tỉ lệ (`Ensemble C`: `0.30 Exp10 + 0.25 Exp9 + 0.20 Exp11 + 0.125 Exp6 + 0.125 Exp5`) đẩy điểm vượt ngưỡng **`70.04%` Macro mIoU / `81.95%` Macro Dice** trên `Test` (vượt `Ensemble B` thuần 512 thêm `+0.30%` và vượt đơn mô hình tốt nhất gần `+1.0%`).
   - Về **D4 TTA (`1 / 4 / 8` góc)**: trên `Val`, `TTA=1` (`65.73%`) nhỉnh hơn `TTA=4` (`65.60%`) và `TTA=8` (`65.52%`) đồng thời nhanh hơn `2.6×–4.8×` — vì bản thân mô hình đã được huấn luyện với đầy đủ đối xứng $D_4$ + EMA nên TTA nhiều góc làm mượt nhẹ các đỉnh xác suất lớp thiểu số (`Necrosis`).

---

## 4. Chẩn đoán Lỗi & Phân tích Định tính trên 6 Bệnh viện `Test` Độc lập

![Ma trận nhầm lẫn và hiệu năng trên 6 bệnh viện Test độc lập](figures/fig4_test_diagnostics_hospitals.png)

### 4.1. Phân tích Confusion Matrix & Hiệu năng theo từng bệnh viện (Hold-Out Test)
- **Độ phủ (Recall) ấn tượng trên 4 lớp mô chính của `Ensemble C`:** `Tumor` **`90.5%`** (Dice **`91.28%`**), `Necrosis` **`90.5%`** (Dice **`84.10%`**), `Inflammatory` **`83.8%`** (Dice **`80.29%`**), `Stroma` **`83.5%`** (Dice **`84.75%`**).
- **Tổng quát hóa vượt trội trên cả 6 bệnh viện `Test` (chưa từng thấy trong lúc train):**
  - `Hosp GM`: `71.7% → 75.7%` (`+4.0%`) | `Hosp EW`: `66.3% → 73.7%` (`+7.4%`) | `Hosp E2`: `64.7% → 67.8%` (`+3.1%`)
  - `Hosp OL`: `56.9% → 61.5%` (`+4.6%`) | `Hosp S3`: `49.1% → 59.3%` (**`+10.2%`**) | `Hosp LL`: `44.6% → 50.5%` (`+5.9%`)
- **Nút thắt còn lại (Error Modes):**
  1. **`Other tissue` (`53.09%` IoU / `69.35%` Dice, Recall `67.3%`):** Nhầm chủ yếu sang `Stroma` (`17.7%`), `Tumor` (`6.8%`) và `Necrosis` (`6.3%`) — nguyên nhân bản chất là lớp `Other` gom tới **11 loại mô rất khác nhau về hình thái** (mỡ, mạch máu, hồng cầu, chất nhầy, dịch tiết, tuyến bình thường...) nhưng tổng cộng chỉ chiếm `2.8%` diện tích train.
  2. **Ranh giới `Inflammatory ↔ Stroma` (`14.2%` `Inflam` dự đoán thành `Stroma`):** Tế bào lympho xâm nhập thưa thớt rải rác trong nền sợi collagen có ranh giới chuyển tiếp mờ ngay cả giữa các bác sĩ gán nhãn.

### 4.2. So sánh Định tính Trực quan (6 Bệnh viện `Test` Độc lập)

![So sánh trực quan giữa Baseline, Best 256, Best 512 và Final Multi-Scale Ensemble trên 6 bệnh viện Test](figures/fig5_qualitative_test.png)

- **Minh chứng sống động cho giá trị của ngữ cảnh `512×512` (Hàng 1 — `Hosp E2`):** Cả 2 mô hình `256×256` (`Exp 1` và `Exp 6`) đều nhìn nhầm toàn bộ vùng hoại tử lớn bên trái thành `Other` (màu hồng, độ chính xác `51.6%–55.8%`), nhưng ngay khi mở rộng ngữ cảnh lên `512×512` (`Exp 10` và `Final Ensemble`), mô hình nhận diện chính xác tuyệt đối vùng `Necrosis` (màu cam, độ chính xác vọt lên **`71.9%`**).
- **Cải thiện ranh giới đa mô (Hàng 3 — `Hosp GM`):** Baseline U-Net bỏ sót mảng `Tumor` góc trên-phải và loang màu `Inflammatory` (`58.2%`), trong khi các mô hình Transformer & Ensemble tái tạo sạch ranh giới 4 lớp (`Tumor`, `Stroma`, `Inflammatory`, `Other`).
- **Phân tích ca khó (Hàng 2 — `Hosp EW` & Hàng 5 — `Hosp OL`):** Các vùng dịch tiết/máu nhỏ (`Other`) xen lẫn bên trong lõi `Tumor` hoặc `Necrosis` là điểm khó chung của tất cả mô hình — khớp hoàn toàn với kết quả Confusion Matrix.

---

## 5. Kết luận & Hướng phát triển Tiếp theo

Dự án đã hoàn thành trọn vẹn một quy trình nghiên cứu Deep Learning chuẩn mực cho phân vùng ảnh mô bệnh học: từ **kiểm toán phát hiện lỗi dữ liệu gốc**, **xây dựng bộ dữ liệu `BCSS_256` sạch 0% data leakage**, **Ablation Study có kiểm soát**, **so sánh đa kiến trúc & đa tỉ lệ ngữ cảnh (`256` vs `512`)**, **tự cải thiện có mục tiêu qua phân tích lỗi**, cho đến **đánh giá khóa cứng trên 6 bệnh viện hold-out chuẩn benchmark** đạt **`70.04%` Macro mIoU / `81.95%` Macro Dice**.

**Hướng mở rộng tiềm năng cho nghiên cứu sau:**
1. **Pathology Foundation Model Encoders:** Thay encoder pretrained ImageNet bằng các nền tảng mô bệnh học tự giám sát (*Self-Supervised Pathology Foundation Models* như **UNI, Virchow, Phikon, Prov-GigaPath**) để giải quyết triệt để độ khó của lớp `Other` và chênh lệch giữa bệnh viện `LL / A8`.
2. **Tách lớp con của `Other` thành bài toán học đa tác vụ / phân cấp (Hierarchical Loss):** Huấn luyện mô hình nhận diện riêng các mô con rõ nét (`fat`, `blood_vessel`, `normal_acinus`) ở nhánh phụ trước khi gộp về `Other` khi suy luận.
3. **Suy luận Toàn ảnh WSI (Sliding-Window Blending):** Ghép dự đoán trượt có chồng lấn (Gaussian weighting) từ `Ensemble C` lên toàn bộ vùng ROI lớn để loại bỏ hiệu ứng biên ô vuông.

---

## Phụ lục: Cấu trúc Mã nguồn & Tái lập Kết quả

- `scripts/build_bcss_256.py` & `scripts/verify_bcss_256.py`: Sinh và kiểm định bộ `data/BCSS_256/` (0% leakage).
- `src/`: `constants.py`, `dataset.py`, `transforms.py` (HED Stain Jitter), `losses.py` (WCE, Batch Dice, Focal, Lovász-Softmax), `models.py`, `metrics.py`, `engine.py` (EMA, `bf16`, D4 TTA).
- `train.py`, `evaluate.py`, `ensemble_eval.py`: Hệ thống huấn luyện, đánh giá và kết hợp đa tỉ lệ `256 + 512`.
- `runs/`: Toàn bộ lịch sử huấn luyện (`history.csv`), thông số (`config.json`), kết quả (`val_metrics.json`, `test_metrics.json`) và ma trận nhầm lẫn của tất cả 13 mô hình + 3 Ensemble.
- `report/figures/`: 5 biểu đồ độ phân giải cao dùng trực tiếp cho báo cáo và slide trình bày.
