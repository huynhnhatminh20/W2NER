"""Audit the pinned Hugging Face PAP_NER split without modifying it.

Near-duplicate search uses deterministic MinHash LSH only to generate
candidates.  Every reported pair is then verified with exact token-trigram
Jaccard similarity, so LSH cannot create false-positive similarity scores.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import unicodedata

from .bio import TYPES, bio_to_spans


FILES = {
    "train": "train_data_dedup_70_15_15.txt",
    "dev": "dev_data_dedup_70_15_15.txt",
    "test": "test_data_dedup_70_15_15.txt",
}
PRIME = (1 << 61) - 1


def quantiles(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    def at(q):
        return ordered[round((len(ordered) - 1) * q)]
    return {"min": ordered[0], "p50": at(.5), "p90": at(.9), "p95": at(.95),
            "p99": at(.99), "max": ordered[-1]}


def normalized_tokens(tokens):
    return tuple(" ".join(unicodedata.normalize("NFC", token).casefold().split()) for token in tokens)


def parse(path, split):
    rows, current, malformed = [], [], []
    separator_runs = 0
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                if current:
                    rows.append(current)
                    current = []
                else:
                    separator_runs += 1
                continue
            columns = line.split()
            if len(columns) != 5:
                malformed.append({"line": line_number, "columns": len(columns), "text": line.rstrip()[:200]})
                continue
            current.append(columns)
    if current:
        rows.append(current)
    sentences = []
    for index, fields in enumerate(rows):
        tokens = [columns[0] for columns in fields]
        tags = [columns[3] for columns in fields]
        try:
            spans, repairs = bio_to_spans(tags, repair=False)
            error = None
        except ValueError as exc:
            spans, repairs, error = [], [], str(exc)
        sentences.append({"split": split, "index": index, "tokens": tokens, "tags": tags,
                          "fields": fields, "spans": spans, "bio_error": error})
    return sentences, malformed, separator_runs


def split_statistics(rows, malformed, separator_runs):
    entities = Counter()
    sentences_with = Counter()
    entity_lengths = Counter()
    sentence_lengths = []
    no_entity = 0
    invalid = []
    for row in rows:
        sentence_lengths.append(len(row["tokens"]))
        if row["bio_error"]:
            invalid.append({"sentence": row["index"], "error": row["bio_error"]})
            continue
        kinds = set()
        for span in row["spans"]:
            entities[span.type] += 1
            kinds.add(span.type)
            entity_lengths[span.end - span.start] += 1
        for kind in kinds:
            sentences_with[kind] += 1
        no_entity += not row["spans"]
    total_entities = sum(entities.values())
    return {
        "sentences": len(rows), "tokens": sum(sentence_lengths), "entities": total_entities,
        "entity_counts": {kind: entities[kind] for kind in TYPES},
        "sentences_with_type": {kind: sentences_with[kind] for kind in TYPES},
        "sentences_without_entity": no_entity,
        "sentences_without_entity_fraction": no_entity / max(1, len(rows)),
        "mean_entities_per_sentence": total_entities / max(1, len(rows)),
        "sentence_length": quantiles(sentence_lengths),
        "sentences_over_128_tokens": sum(length > 128 for length in sentence_lengths),
        "sentences_over_256_tokens": sum(length > 256 for length in sentence_lengths),
        "entity_length_counts": dict(sorted(entity_lengths.items())),
        "invalid_bio_sentences": len(invalid), "invalid_bio_examples": invalid[:20],
        "malformed_lines": len(malformed), "malformed_examples": malformed[:20],
        "extra_blank_separator_lines": separator_runs,
    }


def duplicate_audit(splits):
    exact, normalized = defaultdict(list), defaultdict(list)
    for split, rows in splits.items():
        for row in rows:
            ref = (split, row["index"], tuple(row["tags"]))
            exact[tuple(row["tokens"])].append(ref)
            normalized[normalized_tokens(row["tokens"])].append(ref)

    def summarize(groups):
        within, cross, conflicts, examples = Counter(), Counter(), 0, []
        for text, refs in groups.items():
            if len(refs) < 2:
                continue
            labels = {ref[2] for ref in refs}
            conflicts += len(labels) > 1
            by_split = Counter(ref[0] for ref in refs)
            for split, count in by_split.items():
                within[split] += max(0, count - 1)
            for left, right in itertools.combinations(sorted(by_split), 2):
                cross[f"{left}/{right}"] += by_split[left] * by_split[right]
            if len(examples) < 20:
                examples.append({"text": " ".join(text),
                                 "references": [[s, i] for s, i, _ in refs],
                                 "conflicting_annotations": len(labels) > 1})
        return {"within_split_extra_rows": dict(within), "cross_split_pairs": dict(cross),
                "conflicting_text_groups": conflicts, "examples": examples}
    return {"exact": summarize(exact), "normalized": summarize(normalized)}


def shingles(tokens, width=3):
    tokens = normalized_tokens(tokens)
    if len(tokens) < width:
        return {"\u241f".join(tokens)}
    return {"\u241f".join(tokens[i:i + width]) for i in range(len(tokens) - width + 1)}


def stable_hash(value):
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big") % PRIME


def near_duplicate_audit(splits, threshold=.9, permutations=64, rows_per_band=4, sample_limit=100):
    if permutations % rows_per_band:
        raise ValueError("permutations must be divisible by rows_per_band")
    coefficients = []
    for index in range(permutations):
        a = stable_hash(f"a:{index}") or 1
        b = stable_hash(f"b:{index}")
        coefficients.append((a, b))
    records = []
    for split, rows in splits.items():
        for row in rows:
            records.append({"split": split, "index": row["index"], "tokens": row["tokens"],
                            "tags": row["tags"],
                            "normalized": normalized_tokens(row["tokens"]), "shingles": shingles(row["tokens"])})
    buckets, candidates = defaultdict(list), set()
    for record_id, record in enumerate(records):
        base = [stable_hash(item) for item in record["shingles"]]
        signature = [min((a * value + b) % PRIME for value in base) for a, b in coefficients]
        for band in range(permutations // rows_per_band):
            start = band * rows_per_band
            key = (band, *signature[start:start + rows_per_band])
            for other in buckets[key]:
                candidates.add((other, record_id))
            buckets[key].append(record_id)

    counts, affected = Counter(), defaultdict(set)
    samples = []
    similarities = []
    for left_id, right_id in candidates:
        left, right = records[left_id], records[right_id]
        if left["normalized"] == right["normalized"]:
            continue
        length_ratio = min(len(left["tokens"]), len(right["tokens"])) / max(len(left["tokens"]), len(right["tokens"]))
        if length_ratio < threshold:
            continue
        union = left["shingles"] | right["shingles"]
        similarity = len(left["shingles"] & right["shingles"]) / max(1, len(union))
        if similarity < threshold:
            continue
        pair = "/".join(sorted((left["split"], right["split"])))
        counts[pair] += 1
        affected[left["split"]].add(left["index"])
        affected[right["split"]].add(right["index"])
        similarities.append(similarity)
        if sample_limit is None or len(samples) < sample_limit:
            samples.append({"pair": pair, "similarity": similarity,
                            "left": {"id": f"{left['split']}:{left['index']}", "split": left["split"],
                                     "tokens": left["tokens"], "tags": left["tags"],
                                     "text": " ".join(left["tokens"])},
                            "right": {"id": f"{right['split']}:{right['index']}", "split": right["split"],
                                      "tokens": right["tokens"], "tags": right["tags"],
                                      "text": " ".join(right["tokens"])}})
    samples.sort(key=lambda item: (-item["similarity"], item["pair"], item["left"]["id"]))
    return {
        "method": "64-permutation MinHash LSH candidate generation (16 bands x 4 rows); exact token-trigram Jaccard verification",
        "threshold": threshold, "length_ratio_minimum": threshold,
        "candidate_pairs": len(candidates), "verified_pairs": sum(counts.values()),
        "pairs_by_split_combination": dict(counts),
        "affected_sentences": {split: len(indices) for split, indices in affected.items()},
        "similarity": quantiles(similarities), "examples": samples,
        "limitations": "LSH is probabilistic candidate generation; source document/procedure metadata is absent.",
    }


def audit(raw, output, threshold=.9):
    raw = Path(raw)
    source_manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    splits, report = {}, {"source_manifest": source_manifest, "splits": {}}
    for split, filename in FILES.items():
        rows, malformed, separator_runs = parse(raw / filename, split)
        splits[split] = rows
        report["splits"][split] = split_statistics(rows, malformed, separator_runs)
    report["duplicates"] = duplicate_audit(splits)
    report["near_duplicates"] = near_duplicate_audit(splits, threshold=threshold)
    report["metadata_leakage"] = {
        "assessable": False,
        "reason": "The release contains token/POS/chunk/NER/auxiliary columns but no document or procedure identifier.",
    }
    declared = source_manifest["declared_split_sentences"]
    report["declared_counts_match"] = all(report["splits"][split]["sentences"] == declared[split] for split in FILES)
    report["blocking_issues"] = []
    if not report["declared_counts_match"]:
        report["blocking_issues"].append("Actual sentence counts differ from the pinned release manifest")
    if any(report["splits"][split]["malformed_lines"] or report["splits"][split]["invalid_bio_sentences"] for split in FILES):
        report["blocking_issues"].append("Malformed rows or invalid BIO transitions exist")
    if sum(report["duplicates"]["exact"]["cross_split_pairs"].values()):
        report["blocking_issues"].append("Exact text leakage exists across splits")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/pap_ner_dedup_70_15_15")
    parser.add_argument("--output", default="outputs/hf_dataset_audit.json")
    parser.add_argument("--near-threshold", type=float, default=.9)
    args = parser.parse_args()
    result = audit(args.raw, args.output, args.near_threshold)
    print(json.dumps({"splits": result["splits"], "duplicates": result["duplicates"],
                      "near_duplicate_summary": {k: v for k, v in result["near_duplicates"].items() if k != "examples"},
                      "blocking_issues": result["blocking_issues"]}, ensure_ascii=True, indent=2))
