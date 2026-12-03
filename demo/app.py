"""Vietnamese W2NER Explorer. No fallback predictions or synthetic demo results."""
from functools import lru_cache
import html
import json
from pathlib import Path
import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.inference import Predictor, segment_text

COLORS = {'CQ': '#d8ebff', 'VBPL': '#e5ddff', 'ĐT': '#d9f2e3', 'NG': '#fff0c2', 'SL': '#ffdcd7'}


def discover():
    available = {}
    for path in sorted(Path('outputs').glob('*/*/seed_*/best.pt')):
        config_path = path.parent / 'config.json'
        if not config_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('dataset_path') != 'data/processed/pap_ner_dedup_audited_v2':
            continue
        if config.get('experiment') == 'B0' and config.get('baseline_architecture') != 'bilstm_crf':
            continue
        available[f"{path.parts[-4]} / {path.parts[-3]} / {path.parts[-2]}"] = str(path)
    return available


@lru_cache(maxsize=1)
def predictor(path):
    return Predictor(path, 'cpu')


def highlight(result):
    tokens = result['tokens']
    pieces = []
    for index, token in enumerate(tokens):
        labels = sorted({e['type'] for e in result['entities'] if e['start'] <= index < e['end']})
        safe = html.escape(token.replace('_', ' '))
        if labels:
            pieces.append(f'<mark style="background:{COLORS[labels[0]]};padding:3px;border-radius:4px" title="{html.escape(", ".join(labels))}">{safe}<small> {html.escape("/".join(labels))}</small></mark>')
        else:
            pieces.append(safe)
    return '<div style="line-height:2.5">' + ' '.join(pieces) + '</div>'


def predict(text, mode, selections):
    available = discover()
    if not selections:
        raise gr.Error('Chưa chọn checkpoint thực. Hãy chạy pilot hoặc huấn luyện trước.')
    try:
        tokens = segment_text(text, mode == 'Đã tách từ (dấu gạch dưới)')
        results = [predictor(available[name]).predict_tokens(tokens) for name in selections]
    except (ValueError, OSError, KeyError) as exc:
        raise gr.Error(str(exc)) from exc
    first = results[0]
    figure, ax = plt.subplots(figsize=(8, 6))
    if first['experiment'] == 'B0':
        ax.text(.5, .5, 'B0 predicts BIO labels; no word-word grid.', ha='center')
        ax.axis('off')
    else:
        window = first['windows'][0]
        limit = min(60, len(window['tokens']))
        grid = [line[:limit] for line in window['labels'][:limit]]
        plot = ax.imshow(grid, vmin=0, vmax=6, cmap='viridis', interpolation='nearest')
        ax.set(xlabel='Head / next word index', ylabel='Tail / current word index',
               title=f"{first['experiment']} predicted relations — first window, first {limit} tokens")
        figure.colorbar(plot, ax=ax, ticks=range(7), label='0 NONE; 1 NNW; 2 CQ; 3 VBPL; 4 ĐT; 5 NG; 6 SL')
    figure.tight_layout()
    rows = [[r['experiment'], e['text'], e['type'], e['start'], e['end']] for r in results for e in r['entities']]
    details = [{k: v for k, v in r.items() if k not in {'windows', 'tokens'}} for r in results]
    return highlight(first), rows, figure, details


def evaluation_examples(selection):
    path = Path(discover()[selection]).parent
    errors_path, predictions_path = path / 'best_dev_errors.json', path / 'best_dev_predictions.json'
    if not errors_path.exists() or not predictions_path.exists():
        return [], 'Chưa có dự đoán đánh giá đã lưu.'
    examples = json.loads(errors_path.read_text(encoding='utf-8'))
    prediction_rows = json.loads(predictions_path.read_text(encoding='utf-8'))
    texts = {}
    for row in prediction_rows:
        texts.setdefault(row['id'], []).append(row)
    output, count = [], {'TP': 0, 'FP': 0, 'FN': 0}
    for item in examples:
        status = item['status']
        if count[status] >= 15:
            continue
        sid, start, end, kind = item['entity']
        matches = [r for r in texts[sid] if r['offset'] <= start < end <= r['offset'] + len(r['tokens'])]
        row = matches[0] if matches else texts[sid][0]
        output.append([status, sid, kind, start, end, item.get('reason', ''), ' '.join(row['tokens']).replace('_', ' ')])
        count[status] += 1
    return output, f'Ví dụ từ validation thực đã lưu; tối đa 15 mỗi nhóm. {path}'


def build_app():
    choices = list(discover())
    with gr.Blocks(title='Vietnamese W2NER Explorer') as app:
        gr.Markdown('# Vietnamese W2NER Explorer\nNhận dạng thực thể hành chính bằng checkpoint đã huấn luyện. `pilot` là kiểm tra tính khả thi, chưa phải mô hình đã đánh giá đầy đủ.')
        if not choices:
            gr.Markdown('**Chưa có checkpoint.** Huấn luyện hoặc chạy pilot để kích hoạt dự đoán; ứng dụng không sinh kết quả giả.')
        with gr.Tab('Khám phá mô hình'):
            text = gr.Textbox(label='Văn bản tiếng Việt', lines=5, placeholder='Nhập văn bản hoặc câu đã tách từ bằng dấu gạch dưới.')
            mode = gr.Radio(['Văn bản thô (cần VnCoreNLP)', 'Đã tách từ (dấu gạch dưới)'], value='Đã tách từ (dấu gạch dưới)', label='Định dạng đầu vào')
            selection = gr.Dropdown(choices, value=choices[:1], multiselect=True, label='Checkpoint để so sánh')
            button = gr.Button('Nhận dạng', interactive=bool(choices))
            rendered = gr.HTML(label='Thực thể của mô hình đầu tiên')
            table = gr.Dataframe(headers=['Model', 'Entity', 'Type', 'Start', 'End exclusive'], interactive=False)
            grid = gr.Plot(label='Ma trận quan hệ dự đoán')
            details = gr.JSON(label='Thông tin mô hình và kết quả')
            gr.Markdown('Ranh giới dùng chỉ số từ bắt đầu từ 0, end không bao gồm từ cuối. Văn bản hiển thị theo các đơn vị đã tách từ; không phải offset ký tự của bản gốc. Các nhãn chồng lấn được giữ trong bảng.')
            button.click(predict, [text, mode, selection], [rendered, table, grid, details])
        with gr.Tab('TP / FP / FN thực tế'):
            selected_example = gr.Dropdown(choices, value=choices[0] if choices else None, label='Checkpoint')
            load = gr.Button('Xem validation', interactive=bool(choices))
            example_table = gr.Dataframe(headers=['Status', 'Sentence', 'Type', 'Start', 'End', 'Reason', 'Text'], interactive=False)
            note = gr.Markdown()
            load.click(evaluation_examples, selected_example, [example_table, note])
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
