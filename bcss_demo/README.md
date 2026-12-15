# BCSS Segmentation Studio - Interactive Demo

Demo trực quan cho báo cáo `BCSS_Combined_Study_Report.md`: chạy inference thật trên checkpoint của cả hai workstream, hiển thị Input, Ground Truth, Model Prediction, Overlay / Error Map và metrics tính trực tiếp theo từng ảnh.

## Chạy nhanh

Nhấp đôi `start_demo.bat` (hoặc chạy trong cmd):

```bat
cd /d "E:\Download Chrome\archive\bcss_demo"
start_demo.bat
```

Sau khoảng 20-25 giây (nạp 9 file checkpoint cho 6 model, Ensemble C dùng chung SegFormer MiT-B3 với model đứng riêng, rồi warm-up CUDA), trình duyệt mở `http://127.0.0.1:8000`.

Yêu cầu môi trường: Python 3.12 với `torch` CUDA, `transformers`, `segmentation-models-pytorch`, `timm`, `fastapi`, `uvicorn`, `pillow`; frontend đã được build sẵn trong `frontend/dist` nên không cần Node khi chỉ chạy demo.

## Yêu cầu dữ liệu và checkpoint

Repo chỉ chứa source code cùng 3 file metadata nhỏ trong `backend/data/` (`demo_samples.json`, `eval_summary.json`, `eval_per_image.json`); ảnh BCSS_512 và file `.pt` không được đưa lên GitHub do dung lượng. Backend tự tìm thư mục gốc theo thứ tự: biến môi trường `BCSS_ARCHIVE_ROOT`, thư mục cha của `bcss_demo`, rồi thư mục cha của repo. Layout mong đợi:

```
archive/
  BCSS_512/val_512, BCSS_512/val_mask_512
  bcss_study/outputs/v2/runs/T0.2_*/final.pt
  BCSS-Histopathology-Segmentation/
    runs/exp*/best.pt
    bcss_demo/                 <- source demo (hoặc archive/bcss_demo/)
```

Nếu dữ liệu và checkpoint nằm ở nơi khác, đặt biến môi trường `BCSS_ARCHIVE_ROOT` trỏ tới thư mục `archive` trước khi chạy.

## Cấu trúc

```
bcss_demo/
  backend/
    app.py               FastAPI endpoints + phục vụ frontend đã build
    inference.py         Model registry, inference, metrics, render layer PNG
    model_defs.py        Định nghĩa model Workstream A và B (self-contained)
    prepare_samples.py   Chọn 45 mẫu tốt + 5 mẫu khó từ kết quả eval
    eval_test.py         Chạy toàn bộ test set để xác minh metric và xếp hạng mẫu
    data/
      demo_samples.json  50 sample demo (good trước, 5 hard ở cuối)
      eval_summary.json  Confusion toàn test set của 6 model
      eval_per_image.json Per-image metrics cho 2,280 patch hợp lệ
  frontend/
    src/                 React + Vite UI
    dist/                Bản build production được FastAPI phục vụ
  start_demo.bat
```

## 6 model trong demo

| Tab | Model | Workstream | Vai trò | Official test mIoU / mDice |
|---|---|---|---|---|
| A | U-Net R34 | A | Baseline | 16.83% / 25.50% (harmonised, 3-seed mean) |
| A | SegFormer-B2 | A | Best model WS-A | 62.22% / 76.13% (harmonised, 3-seed mean) |
| A | PFM-Adapter | A | Foundation model adaptation | 32.80% / 44.60% (harmonised, 3-seed mean) |
| B | U-Net R34 | B | Baseline | 65.53% / 78.74% |
| B | SegFormer MiT-B3 | B | Best single | 69.09% / 81.25% |
| B | Ensemble C | B | Best overall | 70.04% / 81.95% |

Checkpoint Workstream A dùng seed 0 (`T0.2_*_S2f0_s0`) trong khi số tham chiếu là trung bình 3 seed của báo cáo. Các model A được chiếu về bản đồ 5 lớp của Workstream B khi chấm điểm; dự đoán lớp `undetermined` được tính là false negative (cột void). Workstream B dùng pipeline gốc: model 512 context chạy trực tiếp, model 256 context chạy 4 tile 256×256 rồi ghép lại; Ensemble C lấy trung bình xác suất theo trọng số 0.30 / 0.25 / 0.20 / 0.125 / 0.125, TTA = 1.

## API chính

- `GET /api/health`: trạng thái nạp model.
- `GET /api/models`: metadata model, tab, presets, số tham chiếu.
- `GET /api/samples`: danh sách 50 sample (45 good + 5 hard).
- `GET /api/samples/{id}/image`, `/api/samples/{id}/gt.png`: ảnh gốc và lớp GT.
- `POST /api/infer` `{sample_id, model_id}`: inference một model, trả metrics per-image, thời gian inference thực tế và URL các lớp pred / error / boundary.
- `POST /api/compare` `{sample_id, model_a, model_b}`: chạy hai model trên cùng ảnh và trả delta.

## Build lại frontend (tuỳ chọn)

Máy hiện tại không có Node trên PATH; portable Node nằm ở:

```bat
set PATH=C:\Users\apoma\AppData\Local\Temp\node-portable\node-v26.15.0-win-x64;%PATH%
cd /d "E:\Download Chrome\archive\bcss_demo\frontend"
npm.cmd install
npm.cmd run build
```

Dev mode (2 terminal):

```bat
cd /d "E:\Download Chrome\archive\bcss_demo\backend"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

```bat
cd /d "E:\Download Chrome\archive\bcss_demo\frontend"
npm.cmd run dev
```

## Tạo lại danh sách sample (tuỳ chọn)

```bat
cd /d "E:\Download Chrome\archive\bcss_demo\backend"
python eval_test.py --batch-size 4
python prepare_samples.py
```

`eval_test.py` chạy 6 model trên 2,280 patch test hợp lệ (khoảng 4-5 phút trên RTX 3080), lưu confusion toàn cục vào `data/eval_summary.json` để đối chiếu với báo cáo, và lưu per-image metrics vào `data/eval_per_image.json`. `prepare_samples.py` xếp hạng theo mIoU của Ensemble C, chọn 45 mẫu tốt có đa dạng bệnh viện / lớp mô và 5 mẫu khó nhất ở cuối thanh trượt.
