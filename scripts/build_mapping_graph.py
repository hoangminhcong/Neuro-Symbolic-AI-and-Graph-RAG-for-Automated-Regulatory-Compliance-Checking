"""Dựng và kiểm tầng cầu nối của cohort Traffic từ ontology đã duyệt."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import TRAFFIC_DATASETS
from src.kg.mapping_graph_builder import build_mapping_graph  # noqa: E402
from src.kg.metamodel import summary, validate_graph  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
REVIEW = PROJECT_ROOT / "data" / "review"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def union(*graphs: Mapping[str, Any]) -> Dict[str, Any]:
    return {"nodes": [n for g in graphs for n in g["nodes"]], "edges": [e for g in graphs for e in g["edges"]]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--check", action="store_true", help="chỉ kiểm file cầu nối trên đĩa khớp dữ liệu, không ghi")
    p.add_argument("--dataset", choices=TRAFFIC_DATASETS, default="traffic_appeals")
    args = p.parse_args()
    ontology = _load(REVIEW / f"{args.dataset}_ontology.json")
    process = _load(PROCESSED / f"{args.dataset}_process_graph.json")
    bridges = {args.dataset: (PROCESSED / "traffic_legal_graph.json", PROCESSED / f"{args.dataset}_mapping_graph.json")}
    if ontology.get("status") != "approved" or not ontology.get("approved_by"):
        sys.stdout.write("Cầu nối cần ontology có status=approved và tên người duyệt trong approved_by.\n")
        return 1
    ok = True
    for name, (legal_path, out_path) in bridges.items():
        if not legal_path.exists():
            ok &= args.dataset is None
            sys.stdout.write(f"{name}: bỏ qua, chưa có {legal_path.name}\n")
            continue
        legal = _load(legal_path)
        bridge = build_mapping_graph(ontology, legal, process)
        violations = validate_graph(union(legal, process, bridge))
        m = bridge["meta"]
        if violations:
            sys.stdout.write(f"{name}: {len(violations)} VI PHẠM metamodel — không ghi\n{summary(violations, 5)}\n")
            ok = False
            continue
        if args.check:
            same = out_path.exists() and _load(out_path) == bridge
            sys.stdout.write(f"{name}: {out_path.name} {'KHỚP' if same else 'LỆCH / chưa dựng'}\n")
            ok &= same
            continue
        out_path.write_text(json.dumps(bridge, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.stdout.write(
            f"{name}: ghi {out_path.relative_to(PROJECT_ROOT)} — {len(bridge['nodes'])} DocumentType, "
            f"{len(bridge['edges'])} cạnh; khoản có MAPS_TO {m['provisions_mapped']}/{m['provisions_with_text']}; "
            f"theo loại {m['maps_to_per_doctype']}; activity không thuộc loại nào: {m['unmapped_activities'] or '—'}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
