"""Convert Normattiva HTML into the Italian KG and blind annotation batches. Offline."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.kg.metamodel import validate_graph
from src.neural.graph_context import LegalGraphIndex
from src.preprocessing.traffic_law import build_legal
from src.symbolic.verbalizer_roundtrip import extract_clause_dates, extract_clause_numeric_entities


def _answer_line(node_id: str) -> str:
    return (f"{node_id}: **Quan sát được:** ___ · **Ràng buộc mới:** ___ · "
            f"**Cần điều tham chiếu:** ___ · **Độ chắc chắn:** ___ · **Lý do:** ___")

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def render_item(c):
    lines = [f"### {c['node_id']} · {c['article_title']}", "", c["text_it"], ""]
    for ref in c["referenced"]:
        lines += [f"**{ref['target']}**", "", ref["text"] if ref["found"] else "Ngoài corpus.", ""]
    return "\n".join(lines)


def write_batches(candidates, folder):
    batches = []
    group, size = [], 0
    for c in candidates:
        section = render_item(c)
        answer = _answer_line(c["node_id"])
        length = len((answer + section).encode("utf8")) + 8
        if group and (len(group) == 15 or size + length > 60 * 1024 - 256):
            batches.append(group)
            group, size = [], 0
        group.append((answer, section))
        size += length
        c["round"] = len(batches) + 1
    batches.append(group)
    folder.mkdir(parents=True, exist_ok=True)
    for i, group in enumerate(batches, 1):
        answers, sections = zip(*group)
        page = f"# Road Traffic Fines — đợt {i}/{len(batches)}\n\n" + chr(96)*3 + "\n" + "\n".join(answers)
        page += "\n" + chr(96)*3 + "\n\n" + "\n\n".join(sections) + "\n"
        (folder / f"dot_{i:02}.md").write_text(page, encoding="utf8")
    return len(batches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=ROOT / "data/raw/traffic/sources")
    args = p.parse_args()
    paths = sorted(args.sources.glob("*_Art*.html"))
    if len(paths) != 10:
        p.error(f"Expected ten historical HTML files in {args.sources}, found {len(paths)}")
    chunks, graph = build_legal(paths)
    errors = validate_graph(graph)
    if errors:
        raise ValueError("\n".join(errors))
    index = LegalGraphIndex(graph)
    candidates = []
    for c in chunks:
        referenced = [{"target": r["target"], "found": r["in_scope"],
                       "text": index.text_of(r["target"]) if r["in_scope"] else ""} for r in c["refs"]]
        c["has_numeric_bound"] = bool(extract_clause_numeric_entities(c["text"]) or extract_clause_dates(c["text"]))
        candidates.append({**c, "referenced": referenced})
    batches = write_batches(candidates, ROOT / "docs/traffic_batches")
    for c, item in zip(chunks, candidates, strict=True):
        c["round"] = item["round"]
    write_json(ROOT / "data/processed/traffic_chunks.json", chunks)
    write_json(ROOT / "data/processed/traffic_legal_graph.json", graph)
    write_json(ROOT / "data/review/traffic_item_candidates.json", candidates)
    print(f"{len(chunks)} paragraphs, {sum(len(c['refs']) for c in chunks)} references, {batches} batches")


if __name__ == "__main__":
    main()
