from .baseline import BiLSTMCRF
from .w2ner import W2NER


def make_model(config, backbone=None):
    if config['experiment'] == 'B0':
        return BiLSTMCRF(config)
    if backbone is None:
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(config['encoder_path'], local_files_only=True)
    if config.get('gradient_checkpointing'):
        backbone.gradient_checkpointing_enable()
    return W2NER(backbone, config)
