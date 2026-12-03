"""Prepare the audited pinned Hugging Face PAP_NER split for B0-E4."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from src.decoding.decoder import BIO_TO_ID
from .audit import fingerprint
from .audit_hf import FILES
from .bio import TYPES, bio_to_spans, read_conll
from .prepare import encode_record


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    Path(path).write_text(text, encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(raw):
    splits = {}
    for split, filename in FILES.items():
        records = []
        for index, sentence in enumerate(read_conll(Path(raw) / filename)):
            spans, repairs = bio_to_spans(sentence["tags"], repair=False)
            if repairs:
                raise AssertionError("Strict parsing must never repair BIO labels")
            records.append({"id": f"{split}:{index}", "tokens": sentence["tokens"],
                            "entities": [[span.start, span.end, span.type] for span in spans],
                            "hash": fingerprint(sentence["tokens"])})
        splits[split] = records
    return splits


def build_vocabulary(train_records):
    counts = Counter(token for record in train_records for token in record["tokens"])
    vocabulary = [PAD_TOKEN, UNK_TOKEN]
    vocabulary.extend(sorted(counts, key=lambda token: (-counts[token], token)))
    return vocabulary, counts


def prepare(raw, output, encoder, audit_path, max_pieces=256, max_words=128, overlap=32):
    raw, output, audit_path = Path(raw), Path(output), Path(audit_path)
    if (output / "manifest.json").exists():
        raise FileExistsError("Prepared manifest exists; use a new directory for a different protocol")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["blocking_issues"]:
        raise ValueError("Dataset audit has blocking issues: " + repr(audit["blocking_issues"]))
    source_manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if audit["source_manifest"] != source_manifest:
        raise ValueError("Audit source manifest differs from the raw dataset manifest")

    splits = load_records(raw)
    vocabulary, token_counts = build_vocabulary(splits["train"])
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    output.mkdir(parents=True, exist_ok=True)
    vocabulary_path = output / "vocab.json"
    write_json(vocabulary_path, {"tokens": vocabulary, "pad_token": PAD_TOKEN, "unk_token": UNK_TOKEN,
                                 "construction": "train split only; frequency descending then Unicode lexical order",
                                 "train_token_types": len(token_counts)})

    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True, use_fast=False)
    report = {
        "dataset": source_manifest["dataset"], "revision": source_manifest["revision"],
        "source": source_manifest["source"], "license": source_manifest["license"],
        "protocol": "hf-dedup-70-15-15-v1", "source_manifest": source_manifest,
        "source_manifest_sha256": sha256(raw / "manifest.json"), "audit_sha256": sha256(audit_path),
        "ner_column": 3, "fifth_column": "preserved in raw source; excluded from NER labels and stratification",
        "bio_policy": "strict", "entity_types": list(TYPES), "label_mapping": BIO_TO_ID,
        "encoder_path": str(encoder), "pad_id": tokenizer.pad_token_id,
        "encoder_provenance": json.loads((Path(encoder) / "provenance.json").read_text(encoding="utf-8")),
        "max_pieces": max_pieces, "max_words": max_words, "overlap": overlap,
        "window_policy": "label-independent overlapping source-token windows; no gold-dependent boundaries",
        "vocabulary": {"path": "vocab.json", "sha256": sha256(vocabulary_path), "size": len(vocabulary),
                       "pad_id": token_to_id[PAD_TOKEN], "unk_id": token_to_id[UNK_TOKEN], "train_only": True},
        "splits": {},
    }
    cache = {}
    for split, records in splits.items():
        destination = output / f"{split}.jsonl"
        partial = destination.with_suffix(destination.suffix + ".part")
        entity_counts, sentence_lengths, piece_lengths = Counter(), [], []
        windows = 0
        with partial.open("w", encoding="utf-8") as handle:
            for record in records:
                key = (record["hash"], tuple(tuple(entity) for entity in record["entities"]))
                if key not in cache:
                    cache[key] = encode_record(record, tokenizer, max_pieces, max_words, overlap)
                chunks, _ = cache[key]
                sentence_lengths.append(len(record["tokens"]))
                entity_counts.update(entity[2] for entity in record["entities"])
                for chunk in chunks:
                    row = {**chunk, "id": record["id"],
                           "token_ids": [token_to_id.get(token, token_to_id[UNK_TOKEN]) for token in chunk["tokens"]]}
                    piece_lengths.append(len(row["input_ids"]))
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    windows += 1
        partial.replace(destination)
        report["splits"][split] = {
            "sentences": len(records), "windows": windows,
            "tokens": sum(sentence_lengths), "entities": sum(entity_counts.values()),
            "entity_counts": {kind: entity_counts[kind] for kind in TYPES},
            "max_words": max(sentence_lengths), "max_pieces": max(piece_lengths),
            "sha256": sha256(destination),
        }
        print(split, json.dumps(report["splits"][split], ensure_ascii=True), flush=True)
    write_json(output / "manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/pap_ner_dedup_70_15_15")
    parser.add_argument("--output", default="data/processed/pap_ner_dedup_70_15_15")
    parser.add_argument("--encoder", default="data/pretrained/phobert-base")
    parser.add_argument("--audit", default="outputs/hf_dataset_audit.json")
    parser.add_argument("--max-pieces", type=int, default=256)
    parser.add_argument("--max-words", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.encoder, args.audit, args.max_pieces, args.max_words, args.overlap)
