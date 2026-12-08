"""Prepare LR5 research contexts and parse them in the project environment."""
import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDENT = ROOT / "data/student"
RAW = ROOT / "data/raw/research_effective_lr2.csv"
COLS = ["record_id", "source_id", "document_id", "sent_id", "context",
        "selection_rule", "review_status", "review_rationale"]

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    if not rows:
        raise ValueError(f"No rows: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def prepare():
    corpus = read(RAW)
    byid = {r["record_id"]: r for r in corpus}
    assert len(byid) == len(corpus) == 7
    morph = read(STUDENT / "research_morphology_lr4.csv")
    audit = {r["occurrence_id"]: r for r in read(STUDENT / "morphology_audit_lr4.csv")}
    assert len(morph) == len(audit) == 30
    observations, mapping, ids = [], [], {}
    for r in morph:
        a = audit[r["occurrence_id"]]
        context = r["sentence"]
        original = byid[r["record_id"]]
        for k in ("record_id", "source_id", "document_id"):
            assert r[k] == original[k] == a[k]
        for k in ("sentence", "target", "target_occurrence", "gold_lemma",
                  "gold_upos", "gold_status", "gold_include"):
            assert r[k] == a[k]
        assert context in original["text"]
        assert "\n" not in context and "\r" not in context
        key = (r["record_id"], context)
        if key not in ids:
            sid = f"rs{len(ids)+1:02d}"
            ids[key] = sid
            observations.append(dict(zip(COLS, [
                r["record_id"], r["source_id"], r["document_id"], sid,
                context, "ALL_LR4_CONTEXTS_DEDUP_BY_RECORD_AND_TEXT",
                "TODO", "TODO"
            ])))
        matches = list(re.finditer(re.escape(r["target"]), context))
        match = matches[int(r["target_occurrence"])-1]
        mapping.append({
            "occurrence_id": r["occurrence_id"], "sent_id": ids[key],
            "record_id": r["record_id"], "source_id": r["source_id"],
            "document_id": r["document_id"], "target": r["target"],
            "target_occurrence": r["target_occurrence"],
            "gold_lemma_lr4": r["gold_lemma"], "gold_upos_lr4": r["gold_upos"],
            "gold_include_lr4": r["gold_include"],
            "pred_lemma_lr4": a["pred_lemma"], "pred_upos_lr4": a["pred_upos"],
            "selection_impact_lr4": a["selection_impact"],
            "context_char_start": match.start(), "context_char_end": match.end()
        })
    assert len(observations) == 29 and len(mapping) == 30
    assert sum(r["gold_include_lr4"] == "YES" for r in mapping) == 26
    path = STUDENT / "research_syntax.csv"
    if path.exists() and read(path):
        old = read(path)
        # Never replace completed manual decisions.
        assert all(r["review_status"] == "TODO" for r in old), "Manual review exists"
        assert old == observations, "Existing context table differs"
    write(path, observations)
    write(STUDENT / "research_occurrence_map.csv", mapping)
    print("CONTEXTS", len(observations), "OCCURRENCES", len(mapping))

def parse():
    import spacy
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from relation_extractor import extract
    import json
    observations = read(STUDENT / "research_syntax.csv")
    mapping = read(STUDENT / "research_occurrence_map.csv")
    originals = {r["record_id"]: r for r in read(RAW)}
    assert len(observations) == 29 and len(mapping) == 30
    nlp = spacy.load("ru_core_news_sm")
    blocks, alignment, trees = [], [], []
    for r in observations:
        sid, context = r["sent_id"], r["context"]
        assert context in originals[r["record_id"]]["text"]
        # Whitespace-only tokens fail the notebook's CoNLL-U validator.
        # Preserve the exact source in # text; normalize whitespace for parsing.
        normalized = re.sub(r"\s+", " ", context).strip()
        doc = nlp.make_doc(normalized)
        # One LR4 context corresponds to one CoNLL-U tree.
        for t in doc:
            t.is_sent_start = (t.i == 0)
        doc = nlp(doc)
        if sum(t.head == t for t in doc) != 1 or any(t.is_space for t in doc):
            raise ValueError(f"Invalid parse structure: {sid}")
        if re.sub(r"\s+", "", "".join(t.text for t in doc)) != re.sub(r"\s+", "", context):
            raise ValueError(f"FORM/context mismatch: {sid}")
        lines = [f"# sent_id = {sid}", f"# text = {context}"]
        tokens = []
        for t in doc:
            fields = [
                str(t.i+1), t.text, t.lemma_ or "_", t.pos_ or "X", "_",
                str(t.morph) or "_", str(0 if t.head == t else t.head.i+1),
                "root" if t.head == t else (t.dep_ or "dep").lower(),
                "_", "SpaceAfter=No" if not t.whitespace_ else "_"
            ]
            lines.append("\t".join(fields))
            tokens.append(fields)
        blocks.append("\n".join(lines))
        trees.append({"sent_id": sid, "tokens": tokens})
        for m in mapping:
            if m["sent_id"] != sid:
                continue
            hits = list(re.finditer(re.escape(m["target"]), normalized))
            hit = hits[int(m["target_occurrence"])-1]
            covered = [t for t in doc if t.idx < hit.end() and t.idx+len(t.text) > hit.start()]
            exact = (len(covered) == 1 and covered[0].idx == hit.start()
                     and covered[0].idx+len(covered[0].text) == hit.end())
            joined = (bool(covered) and covered[0].idx == hit.start()
                      and covered[-1].idx+len(covered[-1].text) == hit.end())
            status = "EXACT" if exact else "SPLIT" if joined else "UNALIGNED"
            alignment.append({
                **m, "alignment_status": status,
                "token_ids": "|".join(str(t.i+1) for t in covered),
                "token_forms": "|".join(t.text for t in covered),
                "token_upos": "|".join(t.pos_ for t in covered),
                "token_heads": "|".join(str(0 if t.head == t else t.head.i+1) for t in covered),
                "token_deprels": "|".join("root" if t.head == t else t.dep_.lower() for t in covered)
            })
    assert len(alignment) == 30
    path = STUDENT / "research_predicted.conllu"
    result = "\n\n".join(blocks) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != result:
        raise ValueError("Existing predicted trees differ; preserve them and investigate")
    path.write_text(result, encoding="utf-8")
    write(STUDENT / "research_token_alignment.csv", alignment)
    config = json.loads((ROOT / "config/pattern.json").read_text(encoding="utf-8"))
    rows = extract(trees, config)
    fields = ["sentence_id","predicate_id","predicate","predicate_lemma",
              "filler_id","filler","filler_lemma","path","path_signature",
              "path_edges","role","relation_class"]
    out = ROOT / "outputs/research_lr5"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "predicted_scope.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print("RESEARCH_PREDICTED_TREES", len(trees))
    print("TARGET_ALIGNMENT", dict(Counter(r["alignment_status"] for r in alignment)))
    print("RESEARCH_PREDICTED_PAIRS", len(rows))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "parse"])
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        parse()
