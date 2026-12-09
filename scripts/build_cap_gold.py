"""Dựng gold Traffic từ phiếu độc lập và ghi bản được người duyệt phê chuẩn."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import TRAFFIC_DATASETS
from src.evaluation.cap_gold import approval_blockers, build_gold_candidates, parse_label_sheet  # noqa: E402

REVIEW = PROJECT_ROOT / "data" / "review"
CANDIDATES = REVIEW / "traffic_item_candidates.json"
KIND_VI = {"positive": "Có ràng buộc", "trap": "Bẫy (BASELESS)", "uncertain": "Không chắc — chưa chấm",
           "invalid": "LỖI — sửa phiếu", "unlabeled": "Chưa điền"}


def _ast_line(ast: Mapping[str, Any]) -> str:
    from src.mde.constraint_ast import DeclareConstraintAST
    return DeclareConstraintAST.model_validate(ast).to_declare4py_line()


def render_review(gold: Mapping[str, Any], labels_name: str, dataset: str = "traffic_appeals") -> str:
    s = gold["summary"]
    lines = [f"# Duyệt gold {dataset.upper()} — từ `{labels_name}`", "",
             "Sinh bởi `scripts/build_cap_gold.py`. Cột **Gold (AST)** là cách máy hiểu ký hiệu của người gán —",
             "kiểm tra từng dòng có đúng ý người gán không, rồi chạy lại với `--approve \"<tên>\"`.", "",
             "| Loại | Số khoản |", "|---|---|"]
    lines += [f"| {KIND_VI[k]} | {s[k]} |" for k in KIND_VI] + [f"| Trong đó Tier 4 | {s['tier4']} |",
                                                               f"| Có cảnh báo số/ngày | {s['with_warnings']} |", ""]
    lines += ["| Khoản | Đợt | Loại | Tier 4 | Gold (AST, dòng .decl) | Lỗi / cảnh báo |", "|---|---|---|---|---|---|"]
    for nid, c in gold["clauses"].items():
        if c["kind"] == "unlabeled":
            continue
        golds = "<br>".join(f"`{_ast_line(a)}`" for a in c["gold"]) or "—"
        notes = "<br>".join(c["errors"] + c["warnings"]).replace("|", "\\|") or ""
        lines.append(f"| {nid} | {c['round']} | {KIND_VI[c['kind']]} | {'Có' if c['tier4'] else ''} | "
                     f"{golds.replace('|', chr(92) + '|')} | {notes} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--approve", metavar="REVIEWER", default=None)
    p.add_argument("--out-dir", default=None, help="ghi mọi file ra thư mục này (VD chạy thử với nhãn giả)")
    p.add_argument("--candidates", type=Path, default=CANDIDATES)
    p.add_argument("--dataset", choices=TRAFFIC_DATASETS, default="traffic_appeals")
    args = p.parse_args()
    gamma_path = PROJECT_ROOT / "data" / "processed" / f"gamma_{args.dataset}.json"
    target = Path(args.out_dir) if args.out_dir else REVIEW
    target.mkdir(parents=True, exist_ok=True)
    out_cand = target / f"{args.dataset}_gold_candidates.json"
    out_appr = target / f"{args.dataset}_gold_approved.json"
    out_md = (target if args.out_dir else PROJECT_ROOT / "docs") / f"{args.dataset.upper()}_GOLD_REVIEW.md"
    raw = Path(args.labels).read_bytes()
    try:
        # utf-8-sig: bỏ BOM mà Notepad (Windows) thêm vào đầu file — nếu không, dòng đầu bị coi là không có mã khoản
        labels = parse_label_sheet(raw.decode("utf-8-sig"))
    except ValueError as exc:
        raise SystemExit(f"{exc}\nSửa các dòng trên trong {Path(args.labels).name} rồi chạy lại.") from exc
    if not labels:
        raise SystemExit("Không đọc được dòng nhãn nào — kiểm tra định dạng 'Mẫu trả lời'.")
    gold = build_gold_candidates(labels, json.loads(Path(args.candidates).read_text(encoding="utf-8")),
                                 json.loads(gamma_path.read_text(encoding="utf-8")))
    gold["source"] = {"labels_file": Path(args.labels).name, "sha256": hashlib.sha256(raw).hexdigest()}
    gold["dataset"] = args.dataset
    out_cand.write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf-8")
    out_md.write_text(render_review(gold, Path(args.labels).name, args.dataset), encoding="utf-8")
    sys.stdout.write(f"Đọc {len(labels)} dòng nhãn. Tổng hợp: {gold['summary']}\n"
                     f"Đã ghi {out_cand} và {out_md}\n")
    blockers = approval_blockers(gold)
    for b in blockers:
        sys.stdout.write(f"  LỖI {b}\n")
    if args.approve is None:
        return 0
    if blockers:
        sys.stdout.write("Chưa duyệt được: còn khoản lỗi ở trên.\n")
        return 1
    approved = {**gold, "status": "approved", "approved_by": args.approve,
                "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out_appr.write_text(json.dumps(approved, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.stdout.write(f"Đã duyệt → {out_appr} (người duyệt: {args.approve})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
