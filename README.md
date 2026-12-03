# W²NER trên PAP_NER tiếng Việt

**Thực nghiệm bổ sung:** PhoNER_COVID19 word-level, B0–E4 seed 42 đã hoàn
tất. Bản dữ liệu v1 còn **các cặp gần trùng xuyên split cần duyệt**; chưa thể
chứng nhận split sạch leakage. Xem [báo cáo seed 42 đã đính chính](docs/phoner_covid19_seed42_final_report.md)
và [thông tin theo dõi Modal/seed 43](docs/phoner_covid19_modal_run.md).
Kết quả PAP_NER bên dưới được giữ nguyên và không trộn với dataset mới.

**Dữ liệu thực nghiệm hiện hành:** `data/processed/pap_ner_dedup_audited_v2`
(23.994 train / 5.153 dev / 5.162 test), manifest SHA-256
`b5dcffa67433aa2bb4fdc9cddd1d359945f67f063f706f80d59d80a2b9e00764`.
V2 loại 61 câu train và 7 câu dev sau khi duyệt 70 cặp trùng nội dung/BIO
do khác dấu câu, chữ hoa hoặc ghép từ; ưu tiên giữ test rồi dev rồi train.
Xem [bản duyệt từng cặp](outputs/hf_v2_overlap_review.json) và
[kiểm toán sau lọc](outputs/hf_dataset_audit_v2.json). Dữ liệu v1, pilot v1
và [kiểm toán F1 v1](docs/f1_reliability_audit.md) vẫn được lưu riêng.

Repository triển khai độc lập bằng PyTorch để đánh giá W²NER trên NER tiếng Việt. Mã W²NER, decoder, training loop và baseline đều được viết trong dự án; Transformers chỉ dùng để nạp PhoBERT cho E1–E4.

Giao thức chính hiện dùng bản bên thứ ba [PAP_NER_dedup_70_15_15](https://huggingface.co/datasets/levandai1704/PAP_NER_dedup_70_15_15), revision `e4af303d22f878e5827c94861f50f747a6b3ed45`. Đây không phải official split của paper PAP_NER. Kết quả từ giao thức 10.000 câu/official dev/test_clean trước đây chỉ là `legacy`, không được đưa vào bảng kết quả mới.

## Ma trận thí nghiệm

| ID | Mô hình | Vai trò |
|---|---|---|
| B0 | Trainable Word Embedding + BiLSTM + Linear + CRF | Baseline |
| E1 | W²NER-Full + PhoBERT | Full model |
| E2 | W²NER w/o All DConv | Ablation |
| E3 | W²NER w/o Distance Embedding | Ablation |
| E4 | W²NER w/o Region Embedding | Ablation |

B0 không dùng PhoBERT/Transformer. Vì vậy B0–E1 là so sánh hai hệ thống, không cô lập riêng đóng góp của kiến trúc W²NER. E2–E4 giữ cùng PhoBERT và chỉ thay đúng thành phần ablation; E2 bỏ toàn bộ DConv.

## Cài đặt và kiểm thử

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Kết quả regression hiện tại: 74 test pass, gồm CRF log-partition/Viterbi đối chiếu brute force, padding mask, tiny-batch overfit, checkpoint/resume, quy tắc lọc trùng v2, đối chứng metric độc lập và forward/backward cho E1–E4.

## Tải, kiểm toán và chuẩn bị dữ liệu

```bash
python scripts/download_encoder.py --revision 01daacda68afe13d83023d16ec647239e344a1e6
python scripts/download_hf_dataset.py
python -m src.data.audit_hf
python -m src.data.prepare_hf
python -m scripts.review_hf_leakage
python -m scripts.build_hf_audited
python -m scripts.review_hf_v2_overlap
python -m scripts.build_hf_audited_v2
```

Hai lệnh `build_hf_audited` và `build_hf_audited_v2` chỉ chạy khi tạo phiên
bản lần đầu; nếu manifest đã tồn tại, script từ chối ghi đè. Không chạy lại
khi huấn luyện.

Đầu ra chính:

- `data/raw/pap_ner_dedup_70_15_15/manifest.json`: revision và SHA-256 raw.
- `outputs/hf_dataset_audit.json`: thống kê, duplicate và near-duplicate.
- `data/processed/pap_ner_dedup_70_15_15/manifest.json`: checksum dữ liệu đã mã hóa.
- `outputs/hf_leakage_review.json`: 121 cặp xuyên split, văn bản, BIO, nhãn và lý do phân loại.
- `data/processed/pap_ner_dedup_audited_v1/manifest.json`: bản lịch sử của pilot B0/E1 v1.
- `data/processed/pap_ner_dedup_audited_v2/manifest.json`: bản hiện hành, ID loại và checksum từng split; xem [kiểm toán v2](docs/dataset_audit_v2.md).
- `outputs/hf_dataset_audit_final.json`: kiểm toán v1 lịch sử.
- `outputs/hf_v2_overlap_review.json` và `outputs/hf_dataset_audit_v2.json`: review và kiểm toán v2.
- `vocab.json`: vocabulary B0 xây chỉ từ train; dev/test OOV dùng `<UNK>`.

Audit nguồn xác nhận 24.089/5.162/5.162 câu, 5 cột, NER ở cột 4 và 0 BIO lỗi.
V1 loại 34 train và hai dev; v2 loại thêm 61 train và 7 dev sau review. V2
còn 23.994/5.153/5.162 câu và 0 nhóm canonical trùng xuyên split. 85 cặp
near theo tiêu chí cũ vẫn được giữ; không có document/procedure ID để kiểm
chứng overlap ở mức tài liệu.

## Smoke test và huấn luyện

```bash
# Subset thực, tách biệt, chỉ kiểm tra pipeline
python -m scripts.build_hf_smoke_subset
python -m src.training.run --experiment B0 --seed 42 --profile hf_smoke \
  --output outputs/v2_smoke/B0/seed_42

# Chỉ dùng cho lượt mới hoặc khôi phục có kiểm soát; không chạy trùng job Kaggle
python -m src.training.run --experiment E1 --seed 42 \
  --profile v2_w2ner_10_epochs --output outputs/v2_full/E1/seed_42
python -m src.training.run --experiment E2 --seed 42 \
  --profile v2_w2ner_10_epochs --output outputs/v2_full/E2/seed_42
# E3/E4 dùng cùng profile và thư mục riêng tương ứng.
```

Ngân sách mặc định là tối đa 8 epoch, effective batch 8, validation mỗi epoch, best checkpoint theo dev entity-level exact-match micro-F1, early stopping patience 2 sau tối thiểu 3 epoch. Nếu dev F1 còn tăng rõ ở epoch 8, mới cân nhắc trần 10 epoch; test không được dùng cho quyết định này.

Pilot v2 đã xác nhận E1 vẫn tăng `0,001409` F1 tại epoch 8. Quyết định đã
khóa trần 10 epoch cho E1–E4 trong
[`v2_w2ner_10_epochs.json`](configs/v2_w2ner_10_epochs.json); B0 giữ trần 8.
Xem [giao thức](docs/experiment_protocol.md) để phân biệt điểm pilot E1
8 epoch với lượt E1 cuối huấn luyện từ đầu ở 10 epoch.

`last.pt` chứa optimizer/scheduler/scaler/RNG và metadata kiến trúc, revision/checksum dataset, seed, hyperparameters, label mapping, epoch và validation. Resume từ checkpoint khác protocol bị từ chối.

## Đánh giá cuối

Seed 42 trên audited v2 đã hoàn tất. Entity-level exact-match test micro-F1:
**B0 0,979034 · E1 0,986547 · E2 0,985202 · E3 0,987009 · E4 0,986394**.
Xem [báo cáo đầy đủ](docs/results_v2_seed42.md),
[khóa checkpoint trước test](outputs/v2_seed42_lock.json) và
[kiểm toán test độc lập](outputs/v2_test_independent_audit.json).
Đây là một seed; B0 dùng encoder khác E1–E4.

```bash
python -m src.evaluation.run --checkpoint outputs/v2_full/E1/seed_42/best.pt --split test
python scripts/aggregate_results.py --root outputs/v2_full --split test --seeds 42 --require-complete
```

Test chỉ được chạy sau khi khóa checkpoint/hyperparameters theo dev. Báo cáo gồm entity-level exact-match P/R/F1, per-type, per-length, TP/FP/FN, thời gian và số tham số.

## Demo

```bash
python -m demo.app
```

Demo chỉ dùng checkpoint thật của giao thức mới. B0 nạp vocabulary train-only; E1–E4 nạp tokenizer PhoBERT đã ghim. Văn bản thô cần VnCoreNLP; nếu không có, nhập token đã tách từ bằng dấu gạch dưới như PAP_NER.

## Tài liệu

- [Dataset audit](docs/dataset_audit.md)
- [Experiment protocol](docs/experiment_protocol.md)
- [Implementation notes](docs/implementation_notes.md)
- [Paper audit](docs/paper_audit.md)
- [Status](docs/status.md)
- [Legacy protocol](docs/legacy_protocol.md)

Nguồn chính: [W²NER AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/21344), [PAP_NER article](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0353166), [dataset đang dùng](https://huggingface.co/datasets/levandai1704/PAP_NER_dedup_70_15_15), [PhoBERT](https://huggingface.co/vinai/phobert-base).

Code: MIT. Dataset: CC BY 4.0. Raw data, pretrained weights, checkpoints và secrets không thuộc source release.
