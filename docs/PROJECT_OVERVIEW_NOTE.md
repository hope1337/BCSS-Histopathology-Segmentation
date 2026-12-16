# Cẩm nang Toàn tập Dự án BCSS (Đọc 1 note duy nhất — Hiểu trọn từ A đến Z để Thuyết trình)

> **Dùng tài liệu này để làm gì?** Bạn chỉ cần đọc duy nhất file này là nắm trọn **thuật ngữ tiếng Anh thuyết trình, bản chất dữ liệu, bảng mã 22 → 5 lớp, danh sách đủ 21 bệnh viện, toán học HED Stain Jitter, 3 thành phần hàm Loss, công thức EMA, kết quả 13 model + Ensemble C, phần đồng đội cập nhật thêm (`bcss_study`, `bcss_demo`, `slides`), toàn bộ 9 hình minh họa chính, và 10 câu hỏi vấn đáp mẫu**.

---

## 1. Bài toán & Bộ Thuật ngữ Tiếng Anh cho Thuyết trình

### 1.1. Bối cảnh y khoa (hiểu trong 60 giây)
- **Bộ dữ liệu:** **BCSS** (*Breast Cancer Semantic Segmentation*, Amgad et al., *Bioinformatics* 2019), trích từ ngân hàng ung thư **TCGA-BRCA** (151 bệnh nhân, 21 bệnh viện).
- **Ảnh đầu vào:** Ảnh lát cắt mô sinh thiết ung thư vú quét dưới kính hiển vi kỹ thuật số (**WSI — Whole Slide Image**) ở độ phóng đại **40× (`0.25 MPP` = `0.25 µm/pixel`)**. Một ảnh `512×512` tương đương vùng mô vật lý `128×128 µm` (~bề ngang 1–2 sợi tóc, chứa hàng trăm tế bào).
- **Nhuộm màu H&E:** Mẫu mô tự nhiên trong suốt nên phải nhuộm 2 loại thuốc nhuộm:
  - **Hematoxylin (H — màu tím xanh đậm):** bắt màu vào **nhân tế bào** (DNA/RNA).
  - **Eosin (E — màu hồng đỏ):** bắt màu vào **bào tương và sợi collagen** (mô đệm).
- **Nhiệm vụ (*Semantic Segmentation*):** Gán nhãn cho **từng pixel** vào 1 trong **5 loại mô chính** (`Tumor`, `Stroma`, `Inflammatory`, `Necrosis`, `Other tissue`) nhằm tính các chỉ dấu tiên lượng ung thư vú như **Tumor–Stroma Ratio (TSR)** và mật độ tế bào miễn dịch xâm nhập khối u (**TILs** — *Tumor-Infiltrating Lymphocytes*).

### 1.2. Bảng từ vựng Tiếng Anh cốt lõi khi thuyết trình

| Nghĩa tiếng Việt | Thuật ngữ tiếng Anh chuẩn khi thuyết trình |
|---|---|
| Nhuộm màu tiêu bản | **Staining** / **H&E staining** (*Hematoxylin and Eosin staining*) |
| Ảnh mô bệnh học đã nhuộm H&E | **H&E-stained histopathology images** |
| Chuẩn hóa màu nhuộm | **Stain Normalization** / **Stain Color Normalization** |
| Tăng cường / nhiễu màu nhuộm | **Stain Augmentation** / **HED Stain Jitter** |
| Giải tách màu nhuộm | **Color Deconvolution** (trong không gian **Optical Density — OD**) |
| Lệch màu / lệch miền giữa các bệnh viện | **Stain Variation** / **Cross-Hospital (Inter-Institutional) Domain Shift** |
| Bệnh viện / nguồn mẫu | **Tissue Source Site (TSS)** / **Institution** / **Hospital** |
| Vùng quan tâm / Ngoài vùng quan tâm | **ROI** (*Region of Interest*) / **`outside_roi` (unannotated / don't-care region)** |
| Rò rỉ dữ liệu ở mức bệnh nhân | **Patient-level / Slide-level Data Leakage** |
| Tách tập theo bệnh viện | **Leave-Institution-Out / Hospital-level Split** |

---

## 2. "Nguồn sạch (Chuẩn hóa màu nhuộm)" là gì? Trong data có nguồn "không sạch" à?

**ĐÚNG — trong gói Kaggle có 2 thư mục (`BCSS` 224×224 và `BCSS_512` 512×512), và thực tế bộ `224×224` là nguồn KHÔNG SẠCH, còn `BCSS_512` mới là nguồn sạch!**

### 2.1. "Chuẩn hóa màu nhuộm" (*Stain Color Normalization*) nghĩa là gì?
- 151 mẫu mô đến từ **21 bệnh viện khác nhau**. Mỗi bệnh viện pha thuốc nhuộm H&E đậm/nhạt khác nhau, độ dày lát cắt khác nhau, máy quét kính hiển vi khác nhau → cùng một loại tế bào ung thư nhưng ở viện A màu tím gắt, ở viện B lại hồng nhạt.
- Trong bài báo gốc Amgad et al. (2019), tác giả cung cấp thư mục **`rgbs_colorNormalized`**: toàn bộ ảnh đã được chạy thuật toán chuẩn hóa màu (chuyển phân bố màu của mọi bệnh viện về gần một ảnh tham chiếu chuẩn) trước khi cắt thành **`BCSS_512`** (xem dòng 49 của `data/make_patches_ori.py`).

### 2.2. Tại sao nói `BCSS` (`224×224`) là "nguồn KHÔNG sạch"?
Cả hai bộ đều được **cắt trực tiếp 1:1 (không resize)** từ cùng 151 ảnh gốc (93.60% diện tích của bản 224 nằm chồng bên trong bản 512). Khi kiểm toán từng pixel, ta phát hiện **4 lỗi chí mạng ở bản `224×224`**:
1. **100% Data Leakage bệnh nhân:** Cắt thành 40,210 miếng rồi chia ngẫu nhiên → **cả 151/151 bệnh nhân và 21/21 bệnh viện** xuất hiện đồng thời ở `train`, `val` và `test` (những miếng sát vách nhau trên cùng 1 khối u bị tách sang train và val!).
2. **Lỗi mất nhãn ẩn (`Stroma → 0`):** Khoảng **7–9%** số ảnh có `stroma` (cả ở `train_mask` lẫn `val_mask`) bị xóa trắng toàn bộ nhãn `2 (stroma)` thành `0`, trong khi `tumor (1)` vẫn giữ nguyên 100%.
3. **Trộn lẫn `outside_roi` vào mô thật ở lớp `0`:** Kiểm tra 50.1 triệu pixel `0 (outside_roi)` trong `BCSS_512` cho thấy **78.6% thực chất là tế bào mô thật** nằm ngoài đường đa giác bác sĩ khoanh gán nhãn (chỉ 21.4% là nền trắng kính hiển vi). Bản `224` gom chung `outside_roi` với 17 mô thật khác vào lớp `0` → bắt model học những tế bào u/mô đệm thật nằm ngoài ROI là "lớp 0", gây mâu thuẫn nhãn trực tiếp!
4. **Dùng ảnh RGB chưa chuẩn hóa màu giống `BCSS_512`** (lệch trung bình ~6–14 đơn vị/kênh) và tập `test` (4,021 ảnh) **không có mask**.

![Minh họa cách cắt 1:1, Data Leakage (V/T) và lỗi mất nhãn Stroma ở Patch B trong bộ 224](figures/bcss_patching_visualization.png)

![Ảnh mẫu thực tế trong BCSS_512: 6 nhóm mô điển hình và bẫy outside_roi ở Hình D](figures/bcss_512_samples_explained.png)

---

## 3. Bảng Chuẩn hóa 22 Nhãn Gốc → 5 Lớp Chuẩn + `255 (Ignore)`

Trong `BCSS_512` gốc (`gtruth_codes_512.tsv`) có **22 mã nhãn (`0..21`)** nhưng mất cân bằng lên tới **`1 : 32,242`** (`tumor` 31.6% vs `nerve` 0.001% — chỉ có đúng 1 ảnh), `other (21)` có `0` pixel, và 4 lớp chỉ nằm ở 1 phía (`metaplasia_NOS`, `nerve` chỉ có ở Val; `dcis`, `skin_adnexa` chỉ có ở Train).

Do đó, ta ánh xạ toàn bộ 22 mã gốc về **5 lớp mô chuẩn Amgad et al. (2019)** + **`255 (ignore_index)`** (`src/constants.py`, `LUT_5CLS`):

| Mã gốc (`BCSS_512`) | Tên nhãn gốc (`gtruth_codes_512.tsv`) | Nghĩa y khoa | % pixel gốc (8,768 ảnh) | **Đưa về lớp mới (`BCSS_256`)** |
|---:|---|---|---:|---|
| `1` | `tumor` | Tế bào ung thư xâm lấn | 31.576% | **`0` — Tumor** |
| `19` | `angioinvasion` | Tế bào u xâm nhập mạch máu/bạch huyết | 0.022% | **`0` — Tumor** |
| `20` | `dcis` | Ung thư biểu mô ống tại chỗ (*Ductal Carcinoma In Situ*) | 0.055% | **`0` — Tumor** |
| `2` | `stroma` | Mô đệm liên kết (sợi collagen, nguyên bào sợi) | 28.547% | **`1` — Stroma** |
| `3` | `lymphocytic_infiltrate` | Thâm nhiễm tế bào lympho (TILs) | 8.469% | **`2` — Inflammatory** |
| `10` | `plasma_cells` | Tương bào (tế bào miễn dịch sản xuất kháng thể) | 1.422% | **`2` — Inflammatory** |
| `11` | `other_immune_infiltrate` | Tế bào miễn dịch khác | 0.171% | **`2` — Inflammatory** |
| `4` | `necrosis_or_debris` | Mô hoại tử / mảnh vụn tế bào chết | 5.285% | **`3` — Necrosis** |
| `9` | `fat` | Mô mỡ (vòng tròn trắng rỗng) | 1.286% | **`4` — Other tissue** |
| `18` | `blood_vessel` | Thành mạch máu | 0.452% | **`4` — Other tissue** |
| `6` | `blood` | Hồng cầu / xuất huyết | 0.194% | **`4` — Other tissue** |
| `13` | `normal_acinus_or_duct` | Ống tuyến / tiểu thùy vú bình thường | 0.072% | **`4` — Other tissue** |
| `8` | `metaplasia_NOS` | Dị sản tế bào | 0.057% | **`4` — Other tissue** |
| `17` | `skin_adnexa` | Phần phụ da | 0.044% | **`4` — Other tissue** |
| `5` | `glandular_secretions` | Dịch tiết trong lòng ống tuyến | 0.034% | **`4` — Other tissue** |
| `14` | `lymphatics` | Mạch bạch huyết | 0.009% | **`4` — Other tissue** |
| `12` | `mucoid_material` | Chất nhầy | 0.003% | **`4` — Other tissue** |
| `16` | `nerve` | Dây thần kinh | 0.001% | **`4` — Other tissue** |
| `21` | `other` | Khác (0 pixel trong dữ liệu) | 0.000% | **`4` — Other tissue** |
| **`0`** | `outside_roi` | Vùng ngoài đa giác ROI (78.6% vẫn là mô thật chưa khoanh) | 20.087% | **`255` — Ignore (`don't care`)** |
| **`7`** | `exclude` | Vết rách, gấp mô, mờ/lỗi tiêu bản | 2.145% | **`255` — Ignore (`don't care`)** |
| **`15`** | `undetermined` | Vùng mô ngay cả bác sĩ cũng không kết luận được | 0.069% | **`255` — Ignore (`don't care`)** |

---

## 4. "Lọc bỏ các ô gần như toàn ignore" cụ thể là làm gì?

Sau khi cắt mỗi ảnh `512×512` thành `2×2 = 4` ô `256×256` (tổng cộng `65,536` pixel/ô), ta tính **tỷ lệ pixel mô hợp lệ** (`valid_ratio`) của mỗi ô:
$$\text{valid\_ratio} = \frac{\text{số pixel có nhãn } \in \{0, 1, 2, 3, 4\}}{256 \times 256}$$

Quy tắc lọc chính xác trong `scripts/build_bcss_256.py`:
- **Tập `Train` và `Val`:** **Loại bỏ mọi ô có `valid_ratio < 0.05`** (tức ít hơn **5% = 3,277 pixel** mô hợp lệ, còn lại **`≥ 95%` diện tích là `255: Ignore`** — chủ yếu là các ô cắt ở góc/rìa nằm ngoài đa giác ROI).
  - *Kết quả:* Loại **2,848** ô ở `Train` (`20,272 → 17,424`) và **409** ô ở `Val` (`3,728 → 3,319`).
  - *Tại sao cần lọc?* (1) Ô có `0%` valid sẽ khiến `CrossEntropyLoss(ignore_index=255)` chia cho 0 gây **`NaN` loss**; (2) Ô chỉ có 1–3% mô ở mép góc làm lãng phí compute GPU và tạo gradient cực nhiễu.
- **Tập `Test`:** **Chỉ loại bỏ các ô có `valid_ratio == 0`** (tức 100% pixel = `255`, không có lấy 1 pixel nhãn nào để chấm điểm). Mọi ô có dù chỉ 1% mô thật đều được **giữ nguyên** (**8,455** ô, bỏ 2,617 ô hoàn toàn rỗng) để bảo toàn 100% tập benchmark hold-out chuẩn gốc mà không tạo thiên lệch chọn mẫu!

---

## 5. Bảng Đầy đủ 21 Bệnh viện (TSS ID) & Thống kê Split chi tiết

### 5.1. Tổng quan 3 tập `Train / Val / Test` (0% trùng bệnh viện / bệnh nhân / slide)

| Tập | Số bệnh viện | Danh sách mã bệnh viện (TSS) | Bệnh nhân / Slide | Patch `512` gốc | Patch `256` trước lọc | Patch `256` giữ lại | Bị lọc | Tỉ lệ pixel hợp lệ | Phân bố 5 lớp (`T / S / I / N / O`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`Train`** | **11** | `A2, D8, BH, AO, A7, AR, AC, E9, AQ, GI, HN` | 88 | 5,068 | 20,272 | **17,424** *(59.7%)* | 2,848 | 94.77% | `41.8% / 35.6% / 12.6% / 7.3% / 2.8%` |
| **`Val`** | **4** | `C8, AN, A8, A1` | 18 | 932 | 3,728 | **3,319** *(11.4%)* | 409 | 96.69% | `41.7% / 35.3% / 12.1% / 8.7% / 2.1%` |
| **`Test`** | **6** | `E2, EW, GM, OL, LL, S3` *(chuẩn Amgad 2019)* | 45 | 2,768 | 11,072 | **8,455** *(29.0%)* | 2,617 | 89.01% | `38.0% / 40.0% / 14.2% / 4.8% / 3.0%` |
| **Tổng** | **21** | **0% trùng lặp ở cả 3 cấp** | **151** | **8,768** | **35,072** | **29,198** | **5,874** | — | *(lệch Train vs Val chỉ `L1 = 2.82%`)* |

*(Tương ứng khi chạy ở nhánh ngữ cảnh rộng `BCSS_512` với cùng quy tắc lọc: `Train = 4,468`, `Val = 843`, `Test = 2,280` patch `512×512`.)*

### 5.2. Bảng chi tiết từng Bệnh viện trong cả 21 viện

| Tập | Mã viện (TSS) | Số bệnh nhân (slide) | Patch `512` gốc | Patch `256` trước lọc | **Patch `256` giữ lại** | Bị lọc (`<5%` / `0%`) |
|---|---|---:|---:|---:|---:|---:|
| **TRAIN** | `A2` | 18 | 961 | 3,844 | **3,783** | 61 |
| **TRAIN** | `D8` | 12 | 1,241 | 4,964 | **3,547** | 1,417 |
| **TRAIN** | `BH` | 16 | 1,088 | 4,352 | **3,351** | 1,001 |
| **TRAIN** | `AO` | 9 | 519 | 2,076 | **2,072** | 4 |
| **TRAIN** | `A7` | 11 | 491 | 1,964 | **1,957** | 7 |
| **TRAIN** | `AR` | 12 | 337 | 1,348 | **1,175** | 173 |
| **TRAIN** | `AC` | 5 | 223 | 892 | **854** | 38 |
| **TRAIN** | `E9` | 1 | 128 | 512 | **368** | 144 |
| **TRAIN** | `AQ` | 2 | 50 | 200 | **200** | 0 |
| **TRAIN** | `GI` | 1 | 18 | 72 | **69** | 3 |
| **TRAIN** | `HN` | 1 | 12 | 48 | **48** | 0 |
| **VAL** | `C8` | 7 | 466 | 1,864 | **1,455** | 409 |
| **VAL** | `AN` | 5 | 256 | 1,024 | **1,024** | 0 |
| **VAL** | `A8` | 4 | 132 | 528 | **528** | 0 |
| **VAL** | `A1` | 2 | 78 | 312 | **312** | 0 |
| **TEST** | `E2` | 16 | 972 | 3,888 | **3,110** | 778 |
| **TEST** | `EW` | 10 | 842 | 3,368 | **2,433** | 935 |
| **TEST** | `GM` | 6 | 466 | 1,864 | **1,478** | 386 |
| **TEST** | `OL` | 7 | 347 | 1,388 | **943** | 445 |
| **TEST** | `LL` | 4 | 93 | 372 | **332** | 40 |
| **TEST** | `S3` | 2 | 48 | 192 | **159** | 33 |

![Bản đồ phân chia 21 bệnh viện giữa Workstream B (11/4/6 cố định) và Workstream A (S2 & S1 5-fold CV)](figures/s09_split_map.png)

---

## 6. Giải thích Siêu chi tiết: HED Stain Jitter là gì? (Đủ hiểu để thuyết trình trôi chảy)

### 6.1. Tại sao không dùng `ColorJitter` (đổi màu RGB/HSV) thông thường?
- Máy ảnh lưu ảnh theo 3 kênh **Red – Green – Blue (RGB)**. Nếu bạn xoay vòng màu *Hue* như ảnh chó/mèo bình thường, mô vú vốn màu tím–hồng sẽ biến thành **màu xanh lá cây, vàng chanh hoặc xanh ngọc** — những màu **không bao giờ tồn tại dưới kính hiển vi H&E** → dạy mô hình học dữ liệu giả vô nghĩa.
- Ngoài đời thực, sự khác màu giữa bệnh viện A và bệnh viện B chỉ xảy ra vì **nồng độ 2 loại thuốc nhuộm vật lý đậm/nhạt khác nhau**:
  - **H (Hematoxylin):** thuốc nhuộm **tím xanh** (nhân tế bào).
  - **E (Eosin):** thuốc nhuộm **hồng đỏ** (mô đệm/bào tương).
  - **D (DAB / Residual):** kênh dư thứ 3 (chỉ giữ cho đủ không gian 3 chiều để ma trận khả nghịch).

### 6.2. Bốn bước toán học của HED Stain Jitter (Ruifrok & Johnston, 2001 — `src/transforms.py`)

Hãy tưởng tượng mỗi pixel là một tấm kính có 2 lớp sơn tím (H) và hồng (E) chồng lên nhau. Để tăng/giảm riêng độ đậm của lớp sơn tím và lớp sơn hồng mà **không làm hỏng vật lý ánh sáng**, ta làm đúng 4 bước:

1. **Bước 1 — Đổi từ cường độ sáng RGB sang Mật độ Quang học (*Optical Density*, định luật Beer–Lambert):**
   $$\mathbf{OD} = -\log_{10}\!\left(\frac{\mathbf{I} + 1}{256}\right)$$
   - *Hiểu nôm na:* Ánh sáng đi qua tiêu bản bị thuốc nhuộm hấp thụ theo hàm mũ ($I = I_0 \cdot 10^{-\text{nồng độ}}$). Lấy $-\log_{10}$ biến phép nhân thành **phép cộng tuyến tính**!
   - Pixel trắng tinh (`I = 255`, không có thuốc nhuộm) → `OD ≈ 0`. Pixel tím đen đậm (`I` nhỏ) → `OD` lớn.
2. **Bước 2 — Giải tách màu nhuộm (*Color Deconvolution*):**
   $$\mathbf{S} = \mathbf{OD} \cdot \mathbf{M}^{-1}$$
   - Trong đó $\mathbf{M} \in \mathbb{R}^{3\times 3}$ là ma trận chuẩn Ruifrok–Johnston (mỗi hàng là vector hấp thụ RGB chuẩn của thuốc nhuộm H, E và kênh dư D).
   - Nhân $\mathbf{M}^{-1}$ giống như "tách 1 bức ảnh tổng thành 3 lớp riêng biệt": $S_H$ = **lượng thuốc nhuộm tím**, $S_E$ = **lượng thuốc nhuộm hồng**, $S_D$ = phần dư.
3. **Bước 3 — Lắc nhẹ nồng độ thuốc nhuộm (*Stain Perturbation*, xác suất `p = 0.7`):**
   $$S'_k = \alpha_k \cdot S_k + \beta_k$$
   - Với kênh **H** và **E**: chọn ngẫu nhiên hệ số đậm/nhạt $\alpha_{H,E} \sim \mathcal{U}(0.85, 1.15)$ (`±15%`) và độ lệch nền $\beta_{H,E} \sim \mathcal{U}(-0.05, 0.05)$.
   - Với kênh dư **D**: giữ rất nhẹ ($\alpha_D \in [0.95, 1.05]$, $\beta_D \in [-0.02, 0.02]$).
   - *Ví dụ trực quan:* Nếu ngẫu nhiên trúng $\alpha_H = 1.14, \alpha_E = 0.88$, ảnh sẽ trông y như tiêu bản được nhuộm ở một bệnh viện **nhúng thuốc tím đậm hơn 14% và thuốc hồng nhạt hơn 12%**!
4. **Bước 4 — Ghép ngược lại thành ảnh RGB (`0..255`):**
   $$\mathbf{I}' = \mathrm{clip}\!\left(256 \cdot 10^{-\max(\mathbf{S}' \mathbf{M},\, 0)} - 1,\; 0,\; 255\right)$$

![Minh họa trực quan ảnh gốc và 4 biến thể HED Stain Jitter: màu tím-hồng biến thiên hoàn toàn tự nhiên như đổi bệnh viện](figures/s10_hed_augmentation.png)

> **Câu chốt 15 giây khi thuyết trình:** *"Thay vì đổi màu RGB bừa bãi, HED Stain Jitter dùng định luật Beer–Lambert để tách ảnh thành 2 kênh thuốc nhuộm vật lý là tím (Hematoxylin) và hồng (Eosin), lắc nhẹ nồng độ ±15% rồi ghép lại. Nhờ vậy model quen với sự khác màu giữa các bệnh viện — thực tế giúp bệnh viện khó nhất ở Val (`A8`) tăng +9.0% và ở Test (`S3`) tăng +8.1% mIoU."*

---

## 7. Giải thích Cực kỳ Chi tiết về Hàm Loss (`src/losses.py`)

Ký hiệu chung cho cả 3 thành phần loss:
- $\Omega = \{i : y_i \neq 255\}$ là tập toàn bộ **pixel hợp lệ** trong một mini-batch (mọi pixel `255: Ignore` bị loại khỏi phép tính, không đóng góp gradient).
- $p_{i,c} \in [0, 1]$ là xác suất sau `softmax` mà mạng dự đoán cho pixel $i$ thuộc lớp $c \in \{0, 1, 2, 3, 4\}$.
- $\mathbb{I}[y_i = c] \in \{0, 1\}$ bằng `1` nếu nhãn thật của pixel $i$ là $c$, ngược lại bằng `0`.

### 7.1. Thành phần 1 — Weighted Cross-Entropy ($\mathcal{L}_{\text{WCE}}$)
$$\mathcal{L}_{\text{WCE}} = -\frac{\sum_{i \in \Omega} w_{y_i} \cdot \log(p_{i, y_i})}{\sum_{i \in \Omega} w_{y_i}}$$

- **Bản chất:** Phạt từng pixel nếu xác suất dự đoán vào đúng lớp thật $p_{i, y_i}$ thấp (nếu đoán $p = 1$ thì $-\log(1) = 0$; đoán $p = 0.01$ thì $-\log(0.01) = 4.6$).
- **Cách chọn trọng số $w_c$ (chỉ tính trên tập `Train` để tránh rò rỉ):**
  - Tần suất 5 lớp trên `Train`: $f = [0.418,\; 0.356,\; 0.126,\; 0.073,\; 0.028]$ (`Tumor` nhiều gấp **15 lần** `Other`).
  - Nếu dùng nghịch đảo thuần $1/f_c$, `Other` bị phạt gấp 15× → model sợ sai lớp `Other` nên dự đoán tràn lan gây rất nhiều False Positive.
  - Ta dùng **căn bậc hai nghịch đảo tần suất** $\tilde{w}_c = \sqrt{1 / f_c}$, rồi chuẩn hóa để trung bình 5 trọng số bằng `1`:
    $$\mathbf{w} = [\underbrace{0.4917}_{\text{Tumor}},\; \underbrace{0.5331}_{\text{Stroma}},\; \underbrace{0.8970}_{\text{Inflam}},\; \underbrace{1.1743}_{\text{Necrosis}},\; \underbrace{1.9040}_{\text{Other}}]$$
  - → `Other` chỉ nặng gấp **~3.9×** `Tumor`: đủ sức kéo lớp hiếm lên mà không phá hỏng độ chính xác của `Tumor/Stroma`.

### 7.2. Thành phần 2 — Batch-Level Soft Multi-Class Dice Loss ($\mathcal{L}_{\text{Dice}}$)
$$\mathcal{L}_{\text{Dice}} = 1 - \frac{1}{|\mathcal{C}^+|} \sum_{c \in \mathcal{C}^+} \frac{2 \sum_{i \in \Omega} p_{i,c}\,\mathbb{I}[y_i = c] + 1}{\sum_{i \in \Omega} p_{i,c} + \sum_{i \in \Omega} \mathbb{I}[y_i = c] + 1}$$

- **Bản chất:** Là phiên bản liên tục (khả vi) của $1 - \text{F1 Score}$ (Dice).
- **Tại sao cộng tổng trên toàn batch (*Batch-Level*) thay vì từng ảnh lẻ?**
  - Ở `256×256`, hơn **85%** số ảnh không chứa `Necrosis` và ~65% không chứa `Other`. Nếu tính Dice từng ảnh lẻ rồi lấy trung bình, một ảnh chỉ có vài chục pixel `Necrosis` sẽ tạo gradient giật cực mạnh. Cộng tổng giao/hợp trên **toàn batch** (ví dụ 48–64 ảnh cùng lúc) giúp ổn định như tính trực tiếp trên phân bố toàn tập, đồng thời chỉ lấy trung bình trên tập $\mathcal{C}^+$ các lớp có mặt trong batch.
- **Tại sao có `+ 1` (`smooth = 1.0`)?** Tránh chia cho 0 và làm mượt đạo hàm ở lớp rất nhỏ.
- **Ưu điểm so với WCE:** WCE nhìn **từng pixel**, còn Dice nhìn **toàn vùng (region-level)** và chia đều trọng lượng `1/5` cho mỗi lớp bất kể lớn hay nhỏ.

### 7.3. Thành phần 3 — Lovász-Softmax Loss ($\mathcal{L}_{\text{Lovász}}$, Berman et al., CVPR 2018)
- **Vấn đề:** Chỉ số chấm điểm chính của ta là **mIoU** ($\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}$), nhưng $\text{IoU}$ tính sau `argmax` (rời rạc `0/1`) nên **không có đạo hàm** để huấn luyện mạng nơ-ron.
- **Giải pháp toán học (*Lovász extension*):** Với mỗi lớp $c \in \mathcal{C}^+$ trong batch:
  1. Tính vector **sai số xác suất** trên mọi pixel hợp lệ:
     $$m_i(c) = \left|\mathbb{I}[y_i = c] - p_{i,c}\right| \in [0, 1]$$
     *(Nếu pixel thuộc lớp $c$ mà model chỉ đoán $p = 0.2 \Rightarrow m_i = 0.8$; nếu pixel KHÔNG thuộc lớp $c$ mà model đoán nhầm $p = 0.7 \Rightarrow m_i = 0.7$.)*
  2. Sắp xếp các pixel từ **sai nặng nhất → nhẹ nhất**: $m_{\pi_1}(c) \ge m_{\pi_2}(c) \ge \dots \ge m_{\pi_N}(c)$.
  3. Tính **mức tăng biên của lỗi Jaccard** $g_k(c) = \Delta_{J_c}(\{\pi_1..\pi_k\}) - \Delta_{J_c}(\{\pi_1..\pi_{k-1}\})$ (tức nếu thêm pixel sai thứ $k$ vào thì $1 - \text{IoU}_c$ tăng thêm bao nhiêu), rồi lấy tích vô hướng:
     $$\mathcal{L}_{\text{Lovász}} = \frac{1}{|\mathcal{C}^+|} \sum_{c \in \mathcal{C}^+} \sum_{k=1}^{|\Omega|} m_{\pi_k}(c) \cdot g_k(c)$$
- **Hiểu trực giác:** Nó là **hàm lồi khả vi khít nhất thay thế cho $1 - \text{IoU}$** — tập trung phạt nặng nhất vào đúng những pixel (cả False Positive lẫn False Negative) đang kéo tụt $\text{IoU}_c$ nhiều nhất!

### 7.4. Công thức Hybrid cuối cùng (`Exp 9` & `Exp 11`)
$$\mathcal{L}_{\text{hybrid}} = 0.4\,\mathcal{L}_{\text{WCE}} + 0.3\,\mathcal{L}_{\text{Dice}} + 0.3\,\mathcal{L}_{\text{Lovász}}$$
- **Vì sao cần cả 3?**
  - `0.4 WCE`: dẫn đường hội tụ nhanh, mượt ở các epoch đầu (khi Lovász đơn lẻ dễ có gradient nhiễu).
  - `0.3 Batch Dice`: kéo độ phủ vùng cho các lớp thiểu số (`Necrosis`, `Other`).
  - `0.3 Lovász-Softmax`: tinh chỉnh biên và tối ưu trực tiếp đúng metric **mIoU**, triệt tiêu sự mất cân bằng Precision/Recall.
- **Chứng minh thực nghiệm:** Chuyển từ `wce_dice + class_aware sampler` sang **`wce_dice_lovasz + random sampler`** giúp `SegFormer MiT-B3 @ 512` (`Exp 9`) nhảy **`+1.52%` Val mIoU** (`63.09% → 64.61%`) và lên **#1 đơn mô hình trên Test (`69.09%`)**, đồng thời đưa `UPerNet ConvNeXt-B @ 512` (`Exp 11`) lên **#2 Test (`69.02%`, `Other = 53.23%` cao nhất mọi model)**!

---

## 8. Giải thích Cụ thể Công thức EMA (*Exponential Moving Average*)

Trong `src/engine.py` (`ModelEMA`, đặt `decay` $\gamma = 0.995$), trong suốt quá trình train ta giữ song song **2 bản trọng số**:
1. $\theta_t$: trọng số **chính đang học** (được `AdamW` cập nhật sau mỗi mini-batch step $t$).
2. $\theta^{\text{EMA}}_t$: trọng số **trung bình trượt hàm mũ** (khởi tạo bằng $\theta_0$, **không bao giờ backprop qua nó**, chỉ dùng để chấm `Val`/`Test` và lưu `best.pt`).

### Công thức cập nhật sau MỖI batch step $t$:
$$\theta^{\text{EMA}}_t = \gamma \cdot \theta^{\text{EMA}}_{t-1} + (1 - \gamma) \cdot \theta_t \qquad \text{với } \gamma = 0.995$$

- Cụ thể với $\gamma = 0.995$: mỗi lần đi qua 1 batch, bản EMA giữ lại **99.5%** giá trị cũ và chỉ pha thêm **0.5%** trọng số mới $\theta_t$.
- Nếu khai triển ra theo thời gian:
  $$\theta^{\text{EMA}}_t = 0.005\,\theta_t + 0.005(0.995)\,\theta_{t-1} + 0.005(0.995)^2\,\theta_{t-2} + \dots + (0.995)^t \theta_0$$
  → Trọng số của các bước cũ giảm dần theo hàm mũ $(0.995)^k$ (**cửa sổ trung bình hiệu dụng $\approx \frac{1}{1-\gamma} = 200$ batch gần nhất**, tương đương khoảng ~0.7–1 epoch).

### Tại sao EMA lại hữu ích trên BCSS?
- Vì mỗi mini-batch chỉ có 12–48 ảnh từ vài bệnh viện ngẫu nhiên, gradient của $\theta_t$ thường **rung lắc qua lại** quanh điểm tối ưu (nhìn đường `Exp 1` và `Exp 3b` **không EMA** ở Hình 3 bên dưới: `Val mIoU` giật răng cưa rất mạnh!).
- Lấy trung bình trượt $\theta^{\text{EMA}}_t$ giống như **ensemble miễn phí hàng trăm checkpoint gần nhất trong không gian trọng số**, kéo mô hình vào **vùng đáy phẳng hơn (*flatter minima*)** → vừa giúp đường Val hội tụ cực mượt, vừa giảm sai số khi gặp bệnh viện mới!

---

## 9. Toàn cảnh Kết quả Thực nghiệm (Workstream B — 13 Model + 3 Ensemble)

```mermaid
flowchart TD
    A["BCSS_512 gốc (151 bệnh nhân, 21 viện)<br/>Đã chuẩn hóa màu H&E"] --> B["Tách 0% Leakage theo Bệnh viện<br/>11 Train | 4 Val | 6 Test (chuẩn gốc)"]
    B --> C1["BCSS_256 (cắt 2×2)<br/>17,424 / 3,319 / 8,455 ảnh"]
    B --> C2["BCSS_512 (ngữ cảnh 4×)<br/>4,468 / 843 / 2,280 ảnh"]
    C1 & C2 --> D["Augmentation H&E<br/>D4 Flip/Rot90 + Affine + HED Stain Jitter"]
    D --> E["4 họ Kiến trúc (RTX 4090, bf16, EMA)<br/>U-Net · DeepLabV3+ · ConvNeXt · SegFormer"]
    E --> F["Loss chống mất cân bằng (ignore=255)<br/>0.4 WCE + 0.3 Batch Dice + 0.3 Lovász-Softmax"]
    F --> G["Chẩn đoán trên Val (4 viện)<br/>Confusion Matrix + Per-Hospital mIoU"]
    G -- "Vòng tự cải thiện:<br/>bỏ double-oversampling + Lovász" --> E
    G --> H["Ensemble C (Multi-Scale 256+512)<br/>3 model 512 + 2 model 256"]
    H --> I["Đánh giá khóa cuối 6 viện Test<br/>70.04% Macro mIoU · 81.95% Macro Dice"]
```

### 9.1. Bước 1 — Ablation Study có kiểm soát (`U-Net ResNet34`, 256×256)

![Ablation Study: ảnh hưởng của Hybrid Loss, HED Stain Jitter và Class-Aware Sampling](figures/fig1_ablation_progression.png)

- `Exp 1` (Baseline CE): Val `55.73%` | Test `65.53%`
- `Exp 2` (+ WCE & Dice): Val `57.45%` (`+1.72%`, `Necrosis +5.9%`, `Other +3.3%`) | Test `64.27%`
- `Exp 3` (+ HED Stain Jitter): Val `58.64%` (`+1.19%`, viện khó **`A8 +9.0%`**) | Test `65.22%` (viện khó **`S3 +8.1%`, `LL +4.4%`**)
- `Exp 3b` (+ Class-Aware Sampler): Val `59.33%` (`+0.69%`, `Necrosis = 58.8%`) | Test `64.76%` *(phát hiện lỗi **double-boosting** làm thừa False Positive lớp `Other` trên Test → bước đệm cho vòng tự cải thiện `Exp 9` & `Exp 11`!)*

### 9.2. Bước 2–5 — Bảng Tổng hợp Toàn bộ 13 Model Đơn & 3 Ensemble

![Tổng hợp kết quả toàn bộ 13 mô hình và 3 Ensemble trên Val và Test](figures/fig2_model_benchmark_all.png)

| # | Mô hình & Cấu hình | Scale | Params | Val mIoU | **Test mIoU** | **Test mDice** | Tumor IoU | Stroma IoU | Inflam IoU | Necrosis IoU | Other IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp 1 | U-Net (`ResNet34`) — Baseline CE | 256 | 24.4M | 55.73% | 65.53% | 78.74% | 80.10% | 70.33% | 61.72% | 65.60% | 49.92% |
| Exp 3b | U-Net (`ResNet34`) — Full Recipe | 256 | 24.4M | 59.33% | 64.76% | 78.05% | 80.14% | 70.08% | 62.02% | 65.07% | 46.51% |
| Exp 4 | DeepLabV3+ (`ResNet50d`) + EMA | 256 | 26.7M | 59.88% | 65.49% | 78.65% | 79.44% | 70.22% | 61.33% | 68.12% | 48.31% |
| Exp 5 | U-Net++ (`ConvNeXt-S IN22k`) + EMA | 256 | 56.0M | 62.17% | 66.92% | 79.71% | 81.99% | 71.58% | 63.33% | 67.46% | 50.23% |
| Exp 7 | UPerNet (`ConvNeXt-B IN22k`) + EMA | 256 | 97.7M | 61.82% | 67.32% | 80.04% | 81.53% | 71.25% | 63.61% | 69.13% | 51.10% |
| Exp 6 | **SegFormer (`MiT-B3`)** + EMA *(Best 256)* | 256 | 44.6M | 62.36% | **67.81%** | 80.32% | 82.42% | 71.97% | 64.28% | 70.53% | 49.85% |
| Exp 8b | U-Net++ (`ConvNeXt-S`) @ 512 | 512 | 56.0M | 62.14% | 68.20% | 80.67% | 82.73% | 72.46% | 64.20% | 69.25% | 52.37% |
| Exp 8 | SegFormer (`MiT-B3`) @ 512 | 512 | 44.6M | 63.09% | 68.76% | 80.98% | 83.31% | 72.69% | 65.81% | 71.82% | 50.19% |
| Exp 10 | SegFormer (`MiT-B4`) @ 512 Balanced | 512 | 61.4M | **65.21%** | 68.80% | 81.02% | **83.60%** | 72.51% | 66.42% | 70.89% | 50.58% |
| Exp 11 | UPerNet (`ConvNeXt-B`) + **Lovász** @ 512 | 512 | 97.7M | 63.54% | 69.02% | **81.27%** | 82.81% | **72.70%** | 65.08% | 71.28% | **53.23%** |
| Exp 9 | **SegFormer (`MiT-B3`) + Lovász** @ 512 *(Best Single)* | 512 | 44.6M | 64.61% | **69.09%** | 81.25% | 83.34% | 72.50% | **66.55%** | **71.85%** | 51.20% |
| **Ens A** | 3-Arch Pure `256` (`Exp 6 + 5 + 7`) | 256 | — | 63.67% | 68.75% | 81.04% | 83.02% | 72.71% | 65.20% | 70.68% | 52.13% |
| **Ens B** | 3-Arch Pure `512` (`Exp 10 + 9 + 11`) | 512 | — | 65.43% | 69.74% | 81.74% | 83.79% | 73.23% | 66.95% | 72.10% | 52.63% |
| **Ens C** | **Grand Multi-Scale `256+512` (5 Models)** | **256+512** | — | **65.73%** | **70.04%** | **81.95%** | **83.97%** | **73.53%** | **67.06%** | **72.56%** | **53.09%** |

*(Trọng số Ensemble C khóa trên `Val`: `0.30 Exp10 + 0.25 Exp9 + 0.20 Exp11 + 0.125 Exp6 + 0.125 Exp5`, `TTA=1` vì đã chứng minh trên `Val` rằng `TTA=1 (65.73%) > TTA=4 (65.60%) > TTA=8 (65.52%)` và nhanh gấp 2.6×–4.8×.)*

![Đường cong học: thấy rõ EMA giúp đường Val mượt hẳn so với Exp 1 và Exp 3b](figures/fig3_training_curves.png)

### 9.3. Phân tích Lỗi & Trực quan hóa trên 6 Bệnh viện `Test` Độc lập

![Confusion Matrix của Ensemble C và so sánh trên đủ 6 bệnh viện Test chưa từng thấy](figures/fig4_test_diagnostics_hospitals.png)

![So sánh định tính trên 6 bệnh viện Test: Hàng 1 (Hosp E2) chứng minh trực quan sức mạnh của ngữ cảnh 512×512 nhận đúng mảng Necrosis lớn](figures/fig5_qualitative_test.png)

- **Điểm mạnh:** Recall đạt **`90.5%`** trên cả `Tumor` (Dice **91.28%**) và `Necrosis` (Dice **84.10%**), `83.5%–83.8%` trên `Stroma` và `Inflammatory`; tăng mạnh trên **tất cả 6 bệnh viện Test** (`+3.1%` đến `+10.2%`).
- **Điểm yếu còn lại (trả lời phần Limitations):** (1) Lớp `Other tissue` (`53.09%` IoU) khó nhất do gom 11 mô con rất khác nhau vào 2.8% dữ liệu (17.7% nhầm sang `Stroma`); (2) Ranh giới mờ `Inflammatory ↔ Stroma` (`14.2%`).

---

## 10. Phần Đồng đội mới Cập nhật thêm trong Repo (Quan hệ với phần của bạn)

Sau khi mình push bản đầu tiên lên GitHub, đồng đội đã merge thêm **6 Pull Request** bổ sung 3 thành phần lớn vào repo. Dưới đây là bản tóm tắt đầy đủ để bạn nắm rõ cả 2 phần khi làm việc nhóm / trả lời câu hỏi:

| Thành phần đồng đội thêm | Thư mục / File | Nội dung & Kết quả chính |
|---|---|---|
| **1. Workstream A (`bcss_study`)** | `bcss_study/` & `BCSS_Combined_Study_Report.md` | Nghiên cứu song song (47 lượt chạy, RTX 3080, 20 lớp / **12 CORE class**, 5-fold cross-site CV `S1` + official split `S2`, kiểm định thống kê bootstrap `B=5000` Holm). **Câu hỏi:** *Pathology Foundation Model đóng băng (**Phikon ViT-B/16**) gắn decoder/CNN adapter có thắng fine-tune toàn phần (`SegFormer-B2`, `U-Net R34`) không?*<br/>**Kết quả:** Fine-tune toàn phần (`SegFormer-B2`: **30.44% CORE mIoU** trên `S2`; quy đổi sang hệ 5 lớp của mình được **62.22%**) **thắng áp đảo** mọi nhánh Phikon đóng băng (`PFM-Dec` 18.26%, `PFM-Adapter` 18.03%). Đặc biệt phát hiện tương tác thú vị: **trên encoder đóng băng, HED augmentation làm tụt `-10.4%`** (vì encoder không cập nhật được để thích nghi với màu nhiễu), trái ngược hoàn toàn với **fine-tune toàn phần ở Workstream B** nơi HED giúp tăng mạnh! |
| **2. Web App Demo tương tác** | `bcss_demo/` (`FastAPI + React`) | Ứng dụng web 4 bước (*Choose image → Choose model → Results → Compare*) hiển thị 50 ảnh test (`45 good + 5 hard`), Overlay / Error Map / Boundary và tính metrics trực tiếp trên GPU. **Lưu ý quan trọng:** Ở PR #6, đồng đội đã **lược bỏ Workstream A, chỉ giữ đúng 3 model sạch 5-class của Workstream B** (`U-Net R34` 65.53%, `SegFormer MiT-B3` 69.09%, `Ensemble C` 70.04%), và mình đã vá `inference.py` để chạy khớp với `data/BCSS_512/` trên máy bạn! |
| **3. Slide & Kịch bản Thuyết trình** | `docs/Deep Learning - B only.pptx`, `docs/Presentation Script B only.docx`, `slides_v2/` | Bộ slide thuyết trình và kịch bản nói hoàn chỉnh tập trung vào **Workstream B (`B only`)** — khớp 100% với nội dung của bản note này và Web Demo! |

---

## 11. Bộ 10 Câu hỏi Vấn đáp hay gặp nhất (Kèm câu trả lời mẫu 20–30 giây)

1. **Tại sao không dùng luôn tập `224×224` có sẵn trên Kaggle?**
   - *Trả lời:* Kiểm toán từng pixel phát hiện 3 lỗi nặng: (1) 100% bệnh nhân (151/151) bị data leakage giữa train/val/test do chia ngẫu nhiên theo patch; (2) ~7–9% ảnh có `stroma` bị xóa nhãn thành `0`; (3) trộn `outside_roi` (78.6% mô thật chưa khoanh) với 17 mô khác vào lớp `0`, và `test` không có mask.
2. **`outside_roi` là gì? Có phải nền trắng không?**
   - *Trả lời:* Không. Khi bác sĩ khoanh đa giác ROI để gán nhãn, phần nằm ngoài đa giác nhưng vẫn trong khung chữ nhật PNG bị gán `0`. Kiểm tra 50M pixel chứng minh 78.6% lớp `0` vẫn là mô có tế bào thật → phải ánh xạ thành `ignore_index=255` để bỏ qua trong Loss và mIoU.
3. **Tại sao phải chia tập theo bệnh viện (*leave-institution-out*)?**
   - *Trả lời:* Slide cùng bệnh viện có chung thuốc nhuộm và máy quét. Chia theo 11 viện Train / 4 viện Val / 6 viện Test (đúng chuẩn hold-out Amgad 2019) đo được đúng năng lực tổng quát hóa sang bệnh viện mới ngoài thực tế.
4. **Tại sao lọc bỏ ô `<5%` mô hợp lệ ở Train/Val nhưng chỉ lọc `0%` ở Test?**
   - *Trả lời:* Ở Train/Val, ô `<5%` gần như toàn `ignore` vừa dễ gây `NaN` loss vừa lãng phí compute và sinh gradient nhiễu. Ở Test, ta chỉ bỏ ô `0%` (không có pixel nào để chấm) để giữ trọn 100% vùng có nhãn của benchmark gốc, tránh thiên lệch đánh giá.
5. **HED Stain Jitter hoạt động thế nào và sao tốt hơn ColorJitter thường?**
   - *Trả lời:* Dùng định luật Beer–Lambert và ma trận giải tách Ruifrok–Johnston để tách ảnh thành 2 kênh thuốc nhuộm vật lý tím (H) và hồng (E), lắc nhẹ nồng độ `±15%` rồi ghép ngược lại — mô phỏng đúng sự lệch màu giữa các bệnh viện mà không tạo màu giả xanh/vàng như ColorJitter RGB.
6. **Vì sao dùng kết hợp `0.4 WCE + 0.3 Batch Dice + 0.3 Lovász-Softmax`?**
   - *Trả lời:* `WCE` (trọng số căn bậc hai nghịch đảo) giúp hội tụ mượt lúc đầu, `Batch Dice` kéo độ phủ vùng lớp hiếm ổn định theo cả batch, còn `Lovász-Softmax` tối ưu trực tiếp cận trên khả vi của **mIoU** để cân bằng Precision/Recall.
7. **EMA làm gì trong lúc train?**
   - *Trả lời:* Cập nhật bản sao trọng số theo trung bình trượt hàm mũ $\theta^{\text{EMA}}_t = 0.995\,\theta^{\text{EMA}}_{t-1} + 0.005\,\theta_t$ sau mỗi batch, giảm rung lắc giữa các batch khác bệnh viện và đưa model vào vùng tối ưu phẳng hơn để tăng độ tổng quát hóa.
8. **Tại sao `512×512` thắng `256×256` và tại sao vẫn giữ `256` trong `Ensemble C`?**
   - *Trả lời:* `512×512` có trường nhìn mô rộng gấp 4× nên bắt ngữ cảnh vĩ mô tốt hơn (như nhận đúng mảng `Necrosis` lớn ở viện `E2`), còn `256×256` giữ chi tiết cục bộ sắc nét. Kết hợp đa tỉ lệ `256+512` + đa kiến trúc (SegFormer + ConvNeXt) vượt cả Ensemble thuần `512` (`69.74% → 70.04%`).
9. **Tại sao trong demo lại thấy ảnh `512×512` cho cả model `256`?**
   - *Trả lời:* Mỗi ảnh `512×512` là đúng `2×2` ô `256×256`. Backend tự cắt 4 ô `256` cho model `256` chạy rồi ghép lại `512×512` để so sánh công bằng trên đúng cùng một vùng mô với model `512` và `Ensemble C`.
10. **Lớp nào khó nhất và hướng phát triển tiếp theo là gì?**
    - *Trả lời:* Khó nhất là `Other tissue` (`53.09%` IoU) vì gộp 11 loại mô con đa dạng vào 2.8% dữ liệu, và ranh giới mờ `Inflammatory ↔ Stroma`. Hướng tiếp theo là fine-tune **Pathology Foundation Models** (UNI / Virchow / Phikon với LoRA thay vì đóng băng hoàn toàn như Workstream A đã kiểm chứng là chưa đủ) và dùng nhánh phụ phân tách các mô con rõ nét trong `Other`.
