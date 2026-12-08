"""Audit LR5 token pairs and lexical occurrences using the unchanged reference extractor."""
import csv
import json
from collections import Counter
from pathlib import Path
from relation_extractor import extract

ROOT = Path(__file__).resolve().parents[1]
STUDENT = ROOT / "data/student"
OUT = ROOT / "outputs/research_lr5"
OUT.mkdir(parents=True, exist_ok=True)

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def parse(path):
    sentences = []
    for block in path.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        lines = block.splitlines()
        sid = next(line.split(" = ", 1)[1] for line in lines if line.startswith("# sent_id = "))
        tokens = [line.split("\t") for line in lines if line and not line.startswith("#")]
        assert all(len(t) == 10 for t in tokens)
        sentences.append({"sent_id": sid, "tokens": tokens})
    return sentences

def main():
    before = parse(STUDENT / "research_predicted.conllu")
    after = parse(STUDENT / "research_corrected.conllu")
    config = json.loads((ROOT / "config/pattern.json").read_text(encoding="utf-8"))
    a = {s["sent_id"]: s["tokens"] for s in before}
    b = {s["sent_id"]: s["tokens"] for s in after}
    assert set(a) == set(b) and len(a) == len(before) == len(after) == 29
    for sid in a:
        assert len(a[sid]) == len(b[sid])
        for p, q in zip(a[sid], b[sid]):
            assert all(p[i] == q[i] for i in (0,1,2,3,4,5,8,9))
    P, G = extract(before, config), extract(after, config)
    write_csv(OUT / "corrected_scope.csv", G)
    def key(r):
        return r["sentence_id"], r["predicate_id"], r["filler_id"]
    pi, gi = {key(r): r for r in P}, {key(r): r for r in G}
    print("ALL_PAIRS", len(P), len(G))
    print("PAIR_DELTA", sum(pi.get(k) != gi.get(k) for k in pi.keys() | gi.keys()))
    print("ADDED", len(gi.keys()-pi.keys()), "REMOVED", len(pi.keys()-gi.keys()))
    print("CLASSES_BEFORE", dict(Counter(r["relation_class"] for r in P)))
    print("CLASSES_AFTER", dict(Counter(r["relation_class"] for r in G)))
    context_rows = []
    for sid in a:
        pp = [r for r in P if r["sentence_id"] == sid]
        gg = [r for r in G if r["sentence_id"] == sid]
        context_rows.append({"sent_id":sid,"predicted_pairs":len(pp),
                             "corrected_pairs":len(gg),
                             "predicted_verb_tokens":sum(t[3]=="VERB" for t in a[sid]),
                             "corrected_verb_tokens":sum(t[3]=="VERB" for t in b[sid])})
    write_csv(OUT / "context_scope_audit.csv", context_rows)
    alignment = read_csv(STUDENT / "research_token_alignment.csv")
    review = {r["occurrence_id"]:r for r in read_csv(STUDENT / "research_target_review.csv")}
    assert len(alignment) == len(review) == 30
    rows = []
    for m in alignment:
        sid = m["sent_id"]
        ids = list(map(int,m["token_ids"].split("|")))
        anchor = ids[-1]
        r = review[m["occurrence_id"]]
        assert r["sent_id"] == sid and int(r["anchor_id"]) == anchor and r["target"] == m["target"]
        assert m["alignment_status"] == "SPLIT"
        def hits(scope, wanted):
            return [x for x in scope if x["sentence_id"] == sid and x["filler_id"] in wanted]
        pp, gg = hits(P,[anchor]), hits(G,[anchor])
        pf, gf = hits(P,ids), hits(G,ids)
        def describe(h):
            return " | ".join(f'{x["predicate_id"]}:{x["predicate"]}/{x["relation_class"]}/{x["path_signature"]}' for x in h)
        pt, gt = a[sid][anchor-1], b[sid][anchor-1]
        rows.append({"occurrence_id":m["occurrence_id"],"sent_id":sid,
                     "record_id":m["record_id"],"source_id":m["source_id"],"document_id":m["document_id"],
                     "target":m["target"],"gold_lemma_lr4":m["gold_lemma_lr4"],
                     "target_included":m["gold_include_lr4"],"token_ids":m["token_ids"],
                     "anchor_id":anchor,"anchor_form":pt[1],"anchor_upos":pt[3],
                     "predicted_head":pt[6],"predicted_deprel":pt[7],
                     "corrected_head":gt[6],"corrected_deprel":gt[7],
                     "predicted_anchor_pairs":len(pp),"corrected_anchor_pairs":len(gg),
                     "predicted_fragment_pairs":len(pf),"corrected_fragment_pairs":len(gf),
                     "predicted_matches":describe(pp),"corrected_matches":describe(gg),
                     "review_category":r["review_category"],"review_note":r["review_note"]})
    write_csv(OUT / "target_relation_audit.csv", rows)
    for label, subset in [("ALL_OCCURRENCES",rows),("TARGET_ONLY",[r for r in rows if r["target_included"]=="YES"])]:
        print(label, len(subset))
        print("ANCHOR_OCCURRENCES_WITH_MATCH",
              sum(r["predicted_anchor_pairs"]>0 for r in subset),
              sum(r["corrected_anchor_pairs"]>0 for r in subset))
        print("ANCHOR_PAIRS",sum(r["predicted_anchor_pairs"] for r in subset),
              sum(r["corrected_anchor_pairs"] for r in subset))
        print("FRAGMENT_PAIRS",sum(r["predicted_fragment_pairs"] for r in subset),
              sum(r["corrected_fragment_pairs"] for r in subset))
    print("CONTEXTS_WITHOUT_MATCH",sum(r["predicted_pairs"]==0 for r in context_rows),
          sum(r["corrected_pairs"]==0 for r in context_rows))
    print("TARGET_AUDIT_PASS")

if __name__ == "__main__":
    main()
