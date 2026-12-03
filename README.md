# W²NER for Vietnamese Named Entity Recognition

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-PhoBERT-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/vinai/phobert-base)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Triển khai độc lập kiến trúc **W²NER** (*Unified Named Entity Recognition as Word-Word Relation Classification*, Li et al., AAAI 2022) bằng **PyTorch** cho bài toán Nhận dạng Thực thể Tên riêng (NER) tiếng Việt, sử dụng backbone **PhoBERT** (`vinai/phobert-base`) và đối chứng với baseline **BiLSTM-CRF** cùng các cấu hình ablation.

---

## Mục lục

- [Điểm nổi bật](#điểm-nổi-bật)
- [Kiến trúc và Ma trận thí nghiệm](#kiến-trúc-và-ma-trận-thí-nghiệm)
- [Cấu trúc mã nguồn](#cấu-trúc-mã-nguồn)
- [Cài đặt](#cài-đặt)
- [Chuẩn bị dữ liệu và Kiểm toán leakage](#chuẩn-bị-dữ-liệu-và-kiểm-toán-leakage)
- [Huấn luyện, Đánh giá và Demo](#huấn-luyện-đánh-giá-và-demo)
- [Kết quả thực nghiệm (Seed 42)](#kết-quả-thực-nghiệm-seed-42)
- [Phạm vi và Giới hạn](#phạm-vi-và-giới-hạn)
- [Tài liệu tham khảo và Bản quyền](#tài-liệu-tham-khảo-và-bản-quyền)

---

## Điểm nổi bật

- **Triển khai chuẩn PyTorch từ đầu:** Toàn bộ thành phần W²NER (mã hóa cặp từ với Conditional LayerNorm, Distance/Region Embeddings, Multi-granularity 2D Dilated Convolutions, Biaffine + MLP Relation Classifier), word-word relation decoder, training engine và BiLSTM-CRF baseline được viết độc lập trong `src/`.
- **Kiểm soát chặt chẽ chống rò rỉ dữ liệu (Data Leakage):** Tích hợp pipeline audit và khử trùng lặp xuyên tập `train / dev / test` (ưu tiên giữ `test > dev > train`) với xác minh checksum SHA-256 trên manifest trước khi đánh giá.
- **Đánh giá khách quan và tái lập được:** Lựa chọn checkpoint tốt nhất hoàn toàn theo entity-level exact-match micro-F1 trên `dev`, khóa cấu hình + checksum trong checkpoint (`best.pt` / `last.pt`), và hỗ trợ đánh giá `test` độc lập một lần duy nhất.
- **Demo trực quan:** Giao diện Gradio ([demo/app.py](demo/app.py)) hiển thị thực thể dự đoán cùng ma trận quan hệ từ-với-từ (word-word grid) của W²NER.

---

## Kiến trúc và Ma trận thí nghiệm

### Luồng xử lý W²NER

```text
Tokens ──► PhoBERT (WordEncoder) ──► BiLSTM (WordBiLSTM)
                                            │
                                            ▼
    PairRepresentation (CLN + Distance Emb + Region Emb)
                                            │
                                            ▼
    DilatedGrid (2D Dilated Conv, dilations=[1, 2, 3])
                                            │
                                            ▼
    RelationClassifier (Biaffine + MLP) ──► Word-Word Grid (NNW / THW-*) ──► Span Decoder
```

### Các cấu hình thí nghiệm (`B0` – `E4`)

| ID | Mô hình | Vai trò | Khác biệt cấu hình |
|---|---|---|---|
| **B0** | Word Embedding + BiLSTM + Linear + CRF | Baseline | Không dùng PhoBERT (`configs/B0.json`) |
| **E1** | W²NER-Full + PhoBERT-base | Full model | Đầy đủ thành phần (`configs/common.json`) |
| **E2** | W²NER w/o All DConv | Ablation | Tắt toàn bộ 2D Dilated Conv (`use_dconv: false`) |
| **E3** | W²NER w/o Distance Embedding | Ablation | Loại bỏ Distance Embedding (`distance_dim: 0`) |
| **E4** | W²NER w/o Region Embedding | Ablation | Loại bỏ Region Embedding (`region_dim: 0`) |

> **Lưu ý so sánh:** `B0` sử dụng trainable word embedding và BiLSTM-CRF thay vì PhoBERT, nên chênh lệch `B0`–`E1` phản ánh so sánh giữa hai hệ thống hoàn chỉnh. Nhóm `E2`–`E4` giữ nguyên cùng backbone PhoBERT và hyperparameters với `E1` để cô lập đóng góp của từng thành phần kiến trúc W²NER.

---

## Cấu trúc mã nguồn

```text
W2NER/
├── configs/                  # Cấu hình chung (common.json), B0–E4 và profile huấn luyện
├── demo/                     # Giao diện Gradio trực quan hóa dự đoán và lưới W²NER
├── scripts/                  # Script kiểm toán dữ liệu, lọc leakage và tổng hợp kết quả
├── src/
│   ├── data/                 # Chuẩn hóa canonical, BIO/grid encoding, audit và dataset loader
│   ├── decoding/             # Giải mã lưới quan hệ (NNW / THW-*) thành entity spans
│   ├── evaluation/           # Tính entity-level exact-match P/R/F1 và CLI đánh giá
│   ├── models/               # BiLSTM-CRF (B0) và các module W²NER (E1–E4)
│   ├── training/             # Training loop, AMP, early stopping, checkpointing
│   ├── utils/                # Nạp và hợp nhất cấu hình thí nghiệm
│   └── inference.py          # API suy luận từ checkpoint đã huấn luyện
├── tests/                    # Bộ kiểm thử hồi quy (pytest)
├── pyproject.toml            # Cấu hình pytest và ruff
└── requirements.txt          # Danh sách thư viện phụ thuộc
```

> Dữ liệu thô/đã xử lý (`data/`), trọng số PhoBERT (`data/pretrained/`), checkpoint/log (`outputs/`), cache và secret (`wandbapi.md`) không được đưa vào Git theo quy tắc trong [.gitignore](.gitignore).

---

## Cài đặt

Yêu cầu **Python 3.10+** và môi trường hỗ trợ PyTorch (khuyến nghị GPU CUDA khi huấn luyện PhoBERT).

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Chạy bộ kiểm thử hồi quy
python -m pytest -q
```

---

## Chuẩn bị dữ liệu và Kiểm toán leakage

### 1. PhoBERT Backbone

Tải và lưu trọng số `vinai/phobert-base` (revision `01daacda68afe13d83023d16ec647239e344a1e6`) vào `data/pretrained/phobert-base` trước khi chạy `E1`–`E4` (mô hình nạp ở chế độ `local_files_only=True`).

### 2. Dữ liệu PAP_NER (`pap_ner_dedup_audited_v2`)

Quy trình kiểm toán và xây dựng bản dữ liệu chuẩn từ nguồn [levandai1704/PAP_NER_dedup_70_15_15](https://huggingface.co/datasets/levandai1704/PAP_NER_dedup_70_15_15):

```bash
python -m src.data.audit_hf
python -m src.data.prepare_hf
python -m scripts.review_hf_leakage
python -m scripts.build_hf_audited
python -m scripts.review_hf_v2_overlap
python -m scripts.build_hf_audited_v2
```

- **Quy mô sau lọc trùng v2:** **23.994** train / **5.153** dev / **5.162** test câu (5 loại thực thể: `CQ`, `VBPL`, `ĐT`, `NG`, `SL`).
- **Quy tắc chống ghi đè:** `build_hf_audited` và `build_hf_audited_v2` từ chối ghi đè nếu `manifest.json` đã tồn tại để bảo toàn tính toàn vẹn dữ liệu.

---

## Huấn luyện, Đánh giá và Demo

### Huấn luyện

```bash
# Huấn luyện W²NER-Full (E1) với profile 10 epochs trên PAP_NER audited v2
python -m src.training.run \
  --experiment E1 \
  --seed 42 \
  --profile v2_w2ner_10_epochs \
  --output outputs/v2_full/E1/seed_42

# Baseline B0 (mặc định 8 epochs từ common.json) hoặc ablation E2–E4
python -m src.training.run --experiment B0 --seed 42 --output outputs/v2_full/B0/seed_42
python -m src.training.run --experiment E2 --seed 42 --profile v2_w2ner_10_epochs --output outputs/v2_full/E2/seed_42
```

- Các tùy chọn bổ sung: `--resume` (khôi phục từ `last.pt`, tự kiểm tra khớp protocol & checksum), `--wandb-mode {offline,online,disabled}`.
- Mặc định: `batch_size=2`, `accumulation_steps=4` (effective batch `8`), AMP bật, gradient checkpointing bật cho PhoBERT, early stopping theo dev Micro-F1.

### Đánh giá & Tổng hợp kết quả

```bash
# Chấm điểm trên tập test từ checkpoint tốt nhất
python -m src.evaluation.run \
  --checkpoint outputs/v2_full/E1/seed_42/best.pt \
  --split test

# Tổng hợp bảng kết quả qua các thí nghiệm
python scripts/aggregate_results.py \
  --root outputs/v2_full \
  --split test \
  --seeds 42 \
  --require-complete
```

### Demo tương tác (Gradio)

```bash
python -m demo.app
```

> Demo tự động quét các checkpoint hợp lệ của giao thức `pap_ner_dedup_audited_v2` trong `outputs/*/*/seed_*/best.pt`.

---

## Kết quả thực nghiệm (Seed 42)

Tất cả các chỉ số bên dưới đo theo **entity-level exact-match Micro-F1** sau khi khóa checkpoint trên tập `dev`.

### 1. PAP_NER (`pap_ner_dedup_audited_v2`)

Tập kiểm thử gồm **5.162 câu** / **6.336 gold entities** (thang điểm 0–1):

| ID | Mô hình | Best Epoch | Dev F1 | Test P | Test R | Test Micro-F1 | Tham số |
|---|---|---:|---:|---:|---:|---:|---:|
| **B0** | BiLSTM-CRF | 7 / 8 | 0.9791 | 0.9742 | 0.9839 | **0.9790** | 2.85M |
| **E1** | W²NER-Full + PhoBERT | 10 / 10 | 0.9915 | 0.9835 | 0.9896 | **0.9865** | 140.22M |
| **E2** | W²NER w/o All DConv | 10 / 10 | 0.9892 | 0.9827 | 0.9877 | **0.9852** | 140.21M |
| **E3** | W²NER w/o Distance Emb | 10 / 10 | 0.9905 | 0.9848 | 0.9893 | **0.9870** | 140.21M |
| **E4** | W²NER w/o Region Emb | 10 / 10 | 0.9914 | 0.9831 | 0.9897 | **0.9864** | 140.22M |

### 2. PhoNER_COVID19 (`phoner_covid19_audited_v1`, word-level)

Tập kiểm thử gồm **3.000 câu** / **11.735 gold entities**, 10 loại thực thể (đơn vị `%`):

| ID | Mô hình | Best Epoch | Dev F1 (%) | Test P (%) | Test R (%) | Test Micro-F1 (%) |
|---|---|---:|---:|---:|---:|---:|
| **B0** | BiLSTM-CRF | 13 / 13 | 91.25 | 91.52 | 89.42 | **90.46** |
| **E1** | W²NER-Full + PhoBERT | 13 / 13 | 96.05 | 95.44 | 95.71 | **95.58** |
| **E2** | W²NER w/o All DConv | 13 / 13 | 95.81 | 95.46 | 95.79 | **95.62** |
| **E3** | W²NER w/o Distance Emb | 10 / 13 | 95.92 | 95.59 | 95.30 | **95.45** |
| **E4** | W²NER w/o Region Emb | 10 / 13 | 95.96 | 95.60 | 95.34 | **95.47** |

---

## Phạm vi và Giới hạn

- **Một seed duy nhất (`seed=42`):** Các kết quả hiện tại phản ánh 1 lần chạy có kiểm soát; chưa tính trung bình/độ lệch chuẩn qua nhiều seed.
- **Đặc thù phân chia dữ liệu:**
  - Bộ `PAP_NER` sử dụng split từ bên thứ ba (`PAP_NER_dedup_70_15_15`), đã loại bỏ hoàn toàn trùng lặp canonical ở bản `audited_v2` (còn lại một số cặp tương đồng gần và không có document ID để kiểm chứng mức tài liệu).
  - Bộ `PhoNER_COVID19` bản `audited_v1` đã loại trùng exact/casefold/dấu câu xuyên split, nhưng vẫn tồn tại các cặp near-duplicate có chung nhiều token/thực thể do thiếu document ID.

---

## Tài liệu tham khảo và Bản quyền

- **W²NER:** Jingye Li et al., [*Unified Named Entity Recognition as Word-Word Relation Classification*](https://ojs.aaai.org/index.php/AAAI/article/view/21344), AAAI 2022.
- **PhoBERT:** Dat Quoc Nguyen & Anh Tuan Nguyen, [*PhoBERT: Pre-trained language models for Vietnamese*](https://huggingface.co/vinai/phobert-base), Findings of EMNLP 2020.
- **PAP_NER:** [*PAP_NER Article (PLOS ONE)*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0353166) · Dataset: [PAP_NER_dedup_70_15_15](https://huggingface.co/datasets/levandai1704/PAP_NER_dedup_70_15_15).
- **PhoNER_COVID19:** [VinAIResearch/PhoNER_COVID19](https://github.com/VinAIResearch/PhoNER_COVID19) (chỉ phục vụ mục đích nghiên cứu/giáo dục).

Mã nguồn trong repository này được phát hành theo giấy phép **[MIT License](LICENSE)**.
