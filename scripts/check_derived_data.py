"""
Kiểm dữ liệu Traffic đã lưu so với nguồn HTML và hai bảng parquet.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import TRAFFIC_DATASETS

PROCESSED = PROJECT_ROOT / "data" / "processed"
INTERIM = PROJECT_ROOT / "data" / "interim"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def compare(name: str, rebuilt: Any, on_disk: Any) -> Dict[str, Any]:
    """Kết quả so một file: same + các khóa cấp đầu khác nhau (để biết phần nào cũ)."""
    same = _canon(rebuilt) == _canon(on_disk)
    keys: List[str] = []
    if not same and isinstance(rebuilt, dict) and isinstance(on_disk, dict):
        keys = sorted(k for k in set(rebuilt) | set(on_disk) if _canon(rebuilt.get(k)) != _canon(on_disk.get(k)))
    return {"file": name, "same": same, "differing_keys": keys}


def check_legal() -> List[Dict[str, Any]]:
    from src.preprocessing.traffic_law import build_legal
    paths = sorted((PROJECT_ROOT / "data/raw/traffic/sources").glob("*_Art*.html"))
    _, graph = build_legal(paths)
    name = "traffic_legal_graph.json"
    return [compare(name, graph, _load(PROCESSED / name))]


def check_log_derived(dataset: str) -> List[Dict[str, Any]]:
    import pandas as pd
    from src.kg.process_graph_builder import build_process_graph
    from src.kg.process_profile import build_process_profile

    events = pd.read_parquet(INTERIM / f"{dataset}_events.parquet")
    cases = pd.read_parquet(INTERIM / f"{dataset}_cases.parquet")
    graph = build_process_graph(events, cases).to_dict()
    profile = build_process_profile(events, cases, dataset=dataset)
    graph_name = f"{dataset}_process_graph.json"
    profile_name = f"{dataset}_process_profile.json"
    saved_profile = _load(PROCESSED / profile_name)
    saved_profile.pop("source", None)  # XES provenance is recorded at import
    return [compare(graph_name, graph, _load(PROCESSED / graph_name)),
            compare(profile_name, profile, saved_profile)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--no-log", action="store_true", help="bỏ đồ thị / hồ sơ Tiến trình (không nạp log)")
    p.add_argument("--dataset", choices=TRAFFIC_DATASETS, default="traffic_appeals")
    args = p.parse_args()
    rows = check_legal() + ([] if args.no_log else check_log_derived(args.dataset))
    for r in rows:
        status = ("bỏ qua (" + r["skipped"] + ")" if r.get("skipped") else "KHỚP" if r["same"]
                  else f"KHÁC — khóa: {r['differing_keys']}")
        sys.stdout.write(f"  {r['file']:<32} {status}\n")
    stale = [r["file"] for r in rows if r["same"] is False]
    if stale:
        sys.stdout.write(f"\nDữ liệu phái sinh KHÔNG khớp nguồn: {stale}. Dựng lại bằng script tương ứng (xem đầu file "
                         "này) rồi chạy lại các cấu hình bị ảnh hưởng.\n")
        return 1
    sys.stdout.write("Dữ liệu phái sinh khớp nguồn.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
