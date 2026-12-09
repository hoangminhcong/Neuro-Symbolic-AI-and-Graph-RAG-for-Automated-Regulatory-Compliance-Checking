"""
Kiểm đồ thị luật, tiến trình và cầu nối Traffic.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import TRAFFIC_DATASETS
from src.kg.metamodel import drift, summary, validate_graph  # noqa: E402

DEFAULT_GRAPHS = ("traffic_legal_graph.json", *(f"{d}_process_graph.json" for d in TRAFFIC_DATASETS))
GRAPH_PAIRS = {d: ("traffic_legal_graph.json", f"{d}_process_graph.json") for d in TRAFFIC_DATASETS}


def union(*graphs: dict) -> dict:
    return {"nodes": [n for g in graphs for n in g["nodes"]], "edges": [e for g in graphs for e in g["edges"]]}


def main(argv: list) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("graphs", nargs="*", type=Path)
    parser.add_argument("--dataset", choices=GRAPH_PAIRS)
    args = parser.parse_args(argv)
    if args.graphs and args.dataset:
        parser.error("Use either --dataset or explicit graph paths")
    paths = args.graphs or [PROJECT_ROOT / "data" / "processed" / n for n in GRAPH_PAIRS.get(args.dataset, DEFAULT_GRAPHS)]
    graphs, total = {}, 0
    for path in paths:
        if not path.exists():
            total += int(bool(args.dataset or args.graphs))
            sys.stdout.write(f"BỎ QUA (chưa dựng): {path.name}\n")
            continue
        graphs[path.name] = json.loads(path.read_text(encoding="utf-8"))
        violations = validate_graph(graphs[path.name])
        total += len(violations)
        g = graphs[path.name]
        sys.stdout.write(f"{path.name}: {len(g['nodes'])} node, {len(g['edges'])} cạnh — "
                         f"{'TUÂN THỦ' if not violations else f'{len(violations)} VI PHẠM'}\n")
        if violations:
            sys.stdout.write(summary(violations, 5) + "\n")
    if not args.graphs:  # tầng Cầu nối: cạnh trỏ vào node của đồ thị luật + tiến trình → kiểm trên HỢP ba đồ thị
        processed = PROJECT_ROOT / "data" / "processed"
        for dataset, (legal_name, process_name) in GRAPH_PAIRS.items():
            if args.dataset and args.dataset != dataset:
                continue
            bridge_name = f"{dataset}_mapping_graph.json"
            bridge_path = processed / bridge_name
            if not bridge_path.exists() or legal_name not in graphs or process_name not in graphs:
                sys.stdout.write(f"BỎ QUA (chưa dựng): {bridge_name}\n")
                continue
            bridge = json.loads(bridge_path.read_text(encoding="utf-8"))
            merged = union(graphs[legal_name], graphs[process_name], bridge)
            violations = validate_graph(merged)
            total += len(violations)
            graphs[bridge_name] = merged  # drift cần lớp của node nguồn (nằm ở đồ thị luật / tiến trình)
            sys.stdout.write(f"{bridge_name} (trên hợp với {legal_name} + {process_name}): {len(bridge['nodes'])} "
                             f"node, {len(bridge['edges'])} cạnh — "
                             f"{'TUÂN THỦ' if not violations else f'{len(violations)} VI PHẠM'}\n")
            if violations:
                sys.stdout.write(summary(violations, 5) + "\n")
    d = drift(graphs)
    sys.stdout.write(f"Lệch: bộ ba không khai báo {d['undeclared_triples'] or 'không có'}; "
                     f"quan hệ khai báo chưa dùng {d['unused_relations'] or 'không có'}; "
                     f"lớp chưa dùng {d['unused_classes'] or 'không có'}\n")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
