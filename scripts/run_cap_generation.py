"""Sinh ràng buộc DECLARE cho Road Traffic Fines. Chọn cohort qua --dataset và cấu hình qua --config."""

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import PREFECTURE_APPEAL_ENTRY, TRAFFIC_DATASETS
from src.evaluation.atomic_json import write_json_atomic  # noqa: E402
from src.evaluation.cap_scoring import BASELESS, FAILED, RULE  # noqa: E402
from src.evaluation.run_inputs import changed_inputs, code_version, fingerprint, inputs_id  # noqa: E402
from src.evaluation.real_llm_client import RealLLMClient, run_single_rule_with_real_llm  # noqa: E402
from src.kg.mapping_graph_builder import load_bridge  # noqa: E402
from src.kg.ontology_mapping import hint_from_doctypes, load_ontology  # noqa: E402
from src.neural.graph_context import (  # noqa: E402
    BM25ClauseIndex,
    LegalGraphIndex,
    rag_context_chunk,
    clause_only_chunk,
    graph_context_chunk,
    graph_context_chunk_v2,
)
from src.symbolic.domain_profiles import (  # noqa: E402
    TRAFFIC_PROFILE, TRAFFIC_PROFILE_NO_DUTY, TRAFFIC_PROFILE_NORM)
from src.symbolic.norm_frame import NormFrame  # noqa: E402
from src.symbolic.log_grounding import LogGroundingChecker  # noqa: E402
from src.symbolic.process_checks import MASS_VIOLATION_THRESHOLD, MassViolationChecker, ProcessV2  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
INTERIM = PROJECT_ROOT / "data" / "interim"
DEFAULT_OUT = PROJECT_ROOT / "results" / "traffic_appeals"
DEFAULT_MAX_RETRY = 5
# graph: ngữ cảnh đồ thị · vacuity: B · domain: C + E · duty: D · còn lại: tham số vòng lặp
_FULL = {"graph": True, "vacuity": True, "domain": True, "duty": True}
CONFIGS: Dict[str, Dict[str, Any]] = {
    "X": {**_FULL, "graph": False},
    "Y": dict(_FULL),
    "Y-noL12": {**_FULL, "enable_l1_l2": False},
    "Y-noL3": {**_FULL, "enable_l3_roundtrip": False},
    "Y-retry1": {**_FULL, "max_retry": 1},
    "Y-noVac": {**_FULL, "vacuity": False},
    "Y-noDomain": {**_FULL, "domain": False},
    "Y-noDuty": {**_FULL, "duty": False},
    # B4 (đăng ký bổ sung, đã duyệt 2026-11-19): RAG truyền thống — như Y nhưng ngữ cảnh = BM25 (ngân sách khớp Y)
    "R": {**_FULL, "rag": "bm25"},
    # B6 (đăng ký trước 2026-11-20): Y + khung chuẩn tắc có danh mục đóng (src/symbolic/norm_frame.py), cần ontology
    # N4 yêu cầu hỗ trợ từ KG qua MAPS_TO.
    "N": {**_FULL, "norm": True},
    # v2: Y + định nghĩa / phạm vi quốc gia trong ngữ cảnh, kiểm tầng Tiến trình
    # (thuộc tính, năm, vi phạm hàng loạt), ghi chú activity cho giám khảo, gợi ý loại giấy tờ (ontology đã duyệt)
}
# Thành phần v2 (mỗi ablation tắt đúng một nhóm): legal = định nghĩa + phạm vi quốc gia trong ngữ cảnh;
# process = kiểm thuộc tính / năm / vi phạm hàng loạt; mass = riêng vi phạm hàng loạt; notes = ghi chú activity cho
# giám khảo; hint = dòng gợi ý loại giấy tờ (MAPS_TO, cần ontology đã duyệt).
V2_PARTS = ("v2_legal", "v2_process", "v2_mass", "v2_notes", "v2_hint")
_Z = {**_FULL, "v2": True, **{part: True for part in V2_PARTS}}
CONFIGS["Z"] = _Z
for _name, _part in (("Z-noLegal", "v2_legal"), ("Z-noProcess", "v2_process"), ("Z-noMass", "v2_mass"),
                     ("Z-noNotes", "v2_notes"), ("Z-noHint", "v2_hint")):
    CONFIGS[_name] = {**_Z, _part: False}
FEATURE_KEYS = ("graph", "vacuity", "domain", "duty", "v2", "rag", "norm", *V2_PARTS)
REVIEW = PROJECT_ROOT / "data" / "review"
MAPPING_GRAPHS = {d: PROCESSED / f"{d}_mapping_graph.json" for d in TRAFFIC_DATASETS}
DATASETS = {d: (PROCESSED / "traffic_chunks.json", PROCESSED / "traffic_legal_graph.json",
                PROCESSED / "traffic_legal_graph.json") for d in TRAFFIC_DATASETS}


def process_files(dataset):
    if dataset not in TRAFFIC_DATASETS:
        raise ValueError(f"Unknown Traffic dataset: {dataset}")
    return {"gamma": PROCESSED / f"gamma_{dataset}.json",
            "process_profile": PROCESSED / f"{dataset}_process_profile.json",
            "ontology": REVIEW / f"{dataset}_ontology.json",
            "log_events": INTERIM / f"{dataset}_events.parquet",
            "log_cases": INTERIM / f"{dataset}_cases.parquet"}


def timezone_for(dataset):
    return "Europe/Rome"


# Cùng mô hình gpt-oss-120b, khác nơi chạy. Kết quả hai nhà cung cấp KHÔNG trộn: dùng --out-dir riêng.
PROVIDERS: Dict[str, tuple] = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "cerebras": ("https://api.cerebras.ai/v1", "gpt-oss-120b"),
}


class CacheOnlyClient(RealLLMClient):
    """Chỉ phát lại cache (không gọi API, không ngủ chờ); thiếu cache → lỗi ngay."""

    def chat_json(self, messages: Any, temperature: float = 0.0, **kwargs: Any) -> str:
        msg_list = messages if not isinstance(messages, str) else [
            {"role": "system", "content": "You are a formal compliance semantic verifier. "
                                          "Always respond with a valid JSON object."},
            {"role": "user", "content": messages}]
        key = self._make_key(msg_list, temperature)
        if key not in self.cache:
            raise LookupError("cache miss")
        return self.cache[key]


def outcome_of(result: Mapping[str, Any]) -> str:
    """RULE / BASELESS / FAILED. BASELESS = giám khảo kết luận BASELESS, hoặc LLM tự kết luận không có nghĩa vụ (D)."""
    status = result["trajectory"][-1]["status"] if result.get("trajectory") else "PASSED"
    if status in ("DECLINED_NO_OBLIGATION", "DECLINED_NORM_TYPE"):
        return BASELESS
    if result.get("final_ast") is None:
        return FAILED
    return BASELESS if status == "DETECTED_BASELESS_TRAP" else RULE


def schema_for(gamma: Mapping[str, Any], config: str) -> Dict[str, Any]:
    """Γ cho cấu hình: tắt C (Y-noDomain) = bỏ khóa 'domain' khỏi mọi thuộc tính."""
    if CONFIGS[config]["domain"]:
        return dict(gamma)
    strip = lambda attrs: {k: {f: v for f, v in m.items() if f != "domain"} for k, m in attrs.items()}  # noqa: E731
    return {**gamma, "case_attributes": strip(gamma["case_attributes"]),
            "event_attributes": strip(gamma["event_attributes"])}


def load_grounding(dataset="traffic_appeals") -> LogGroundingChecker:
    """Nạp đúng cohort, tên activity và lịch nghiệp vụ cho kiểm B."""
    import pandas as pd

    from src.symbolic.declare4py_verifier import Declare4Py

    paths = process_files(dataset)
    events = pd.read_parquet(paths["log_events"])
    cases = pd.read_parquet(paths["log_cases"])
    return LogGroundingChecker(Declare4Py(events, cases=cases, timezone=timezone_for(dataset), calendar_periods=True,
                                          roll_weekends=False))


def context_builder(config: str, dataset: str = "traffic_appeals") -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    if not CONFIGS[config]["graph"]:
        return clause_only_chunk
    _, graph_path, graph_v2_path = DATASETS[dataset]
    if CONFIGS[config].get("v2") and CONFIGS[config].get("v2_legal"):
        legal_v2 = json.loads(graph_v2_path.read_text(encoding="utf-8"))
        index_v2 = LegalGraphIndex(legal_v2)
        return lambda chunk: graph_context_chunk_v2(chunk, index_v2, legal_v2)
    index = LegalGraphIndex(json.loads(graph_path.read_text(encoding="utf-8")))
    if CONFIGS[config].get("rag") == "bm25":
        bm25 = BM25ClauseIndex(index)
        return lambda chunk: rag_context_chunk(chunk, index, bm25)
    return lambda chunk: graph_context_chunk(chunk, index)


def input_paths(config: str, dataset: str = "traffic_appeals") -> Dict[str, Path]:
    """Mọi file DỮ LIỆU mà cấu hình đọc (để ghi dấu, src/evaluation/run_inputs.py). Cùng file → cùng tên ở mọi
    cấu hình, để so được giữa các cấu hình (VD Y và R cùng 'legal_graph')."""
    cfg = CONFIGS[config]
    items, graph, graph_v2 = DATASETS[dataset]
    files = process_files(dataset)
    paths = {"clauses": items, "gamma": files["gamma"]}
    if cfg["graph"]:
        if cfg.get("v2") and cfg.get("v2_legal"):
            paths["legal_graph_v2"] = graph_v2
        else:
            paths["legal_graph"] = graph
    if cfg["vacuity"]:
        paths.update(log_events=files["log_events"], log_cases=files["log_cases"])
    if cfg.get("v2"):
        paths.update(process_profile=files["process_profile"], ontology=files["ontology"], mapping_graph=MAPPING_GRAPHS[dataset])
    if cfg.get("norm"):
        paths["mapping_graph"] = MAPPING_GRAPHS[dataset]
        if dataset in TRAFFIC_DATASETS:
            paths["ontology"] = files["ontology"]
    return paths


def load_process_v2(grounding: Any, config: str = "Z", dataset: str = "traffic_appeals") -> ProcessV2:
    """Hồ sơ tầng Tiến trình + kiểm vi phạm hàng loạt (dùng chung engine với B) + ontology (None nếu chưa duyệt).
    Công tắc theo cấu hình (ablation của Z)."""
    cfg = CONFIGS[config]
    files = process_files(dataset)
    profile = json.loads(files["process_profile"].read_text(encoding="utf-8"))
    mass = MassViolationChecker(grounding.engine) if grounding is not None else None
    return ProcessV2(profile=profile, mass=mass, ontology=load_ontology(files["ontology"]),
                     check_attribute=cfg["v2_process"], check_year=cfg["v2_process"],
                     check_mass=cfg["v2_process"] and cfg["v2_mass"], judge_notes=cfg["v2_notes"])


def profile_for(config: str, dataset: str = "traffic_appeals") -> Any:
    if dataset not in TRAFFIC_DATASETS:
        raise ValueError(f"Unknown Traffic dataset: {dataset}")
    profile = TRAFFIC_PROFILE_NORM if CONFIGS[config].get("norm") else (
        TRAFFIC_PROFILE if CONFIGS[config]["duty"] else TRAFFIC_PROFILE_NO_DUTY)
    if dataset == "traffic_appeals":
        scope = (f" This cohort contains only cases with a recorded '{PREFECTURE_APPEAL_ENTRY}' event."
                 " Its presence is a case selection criterion.")
        return replace(profile, name=profile.name + "-appeals", generator_system=profile.generator_system + scope,
                       judge_context=profile.judge_context + scope)
    return profile


def run_clause(chunk: Mapping[str, Any], context: Dict[str, Any], gamma: Mapping[str, Any],
               llm: Any, config: str, grounding: Any = None, process: Any = None,
               dataset: str = "traffic_appeals", bridge: Any = None, judge_llm: Any = None) -> Dict[str, Any]:
    """Một khoản theo một cấu hình. `gamma` = Γ ĐẦY ĐỦ (schema_for tự bỏ 'domain' khi tắt C).
    `process` (ProcessV2) chỉ dùng với cấu hình v2; khóa kết quả v2 chỉ có ở cấu hình đó."""
    cfg = CONFIGS[config]
    opts = {k: v for k, v in cfg.items() if k not in FEATURE_KEYS}
    opts.setdefault("max_retry", DEFAULT_MAX_RETRY)
    v2 = bool(cfg.get("v2")) and process is not None
    # MAPS_TO đọc từ KG cầu nối (bridge) — cùng một nguồn cho gợi ý Z và kiểm N4 (trước 2026-11-20: tính lại từ ontology)
    hint = (hint_from_doctypes(bridge.doctypes(chunk["node_id"]), bridge.meanings)
            if v2 and cfg.get("v2_hint", True) and bridge is not None else "")
    norm = NormFrame(bridge.doctypes(chunk["node_id"])) if cfg.get("norm") else None
    start = time.perf_counter()
    result = run_single_rule_with_real_llm(
        {"rule_id": chunk["node_id"]}, context, schema_for(gamma, config), llm,
        profile=profile_for(config, dataset),
        grounding=grounding if cfg["vacuity"] else None, check_year_values=cfg["domain"],
        **({"process": process, "generation_hint": hint} if v2 else {}),
        **({"norm": norm} if norm is not None else {}),
        **({"judge_llm": judge_llm} if judge_llm is not None else {}), **opts)
    outcome = outcome_of(result)
    row = {"node_id": chunk["node_id"], "round": chunk.get("round"), "outcome": outcome,
           "ast": result["final_ast"] if outcome == RULE else None,
           # llm_rounds = tổng số vòng gọi LLM, một định nghĩa cho mọi kết cục (lỗi 10); rounds_needed giữ nghĩa cũ
           # (thành công: số lần sửa; thất bại: số vòng) để so được với v1 / v1.1 / v1.2
           "rounds_needed": result["rounds_needed"], "llm_rounds": len(result["trajectory"]),
           "roundtrip_msg": result.get("roundtrip_msg"),
           "grounding": result.get("grounding"), "obligation_analysis": result.get("obligation_analysis"),
           "trajectory": result["trajectory"], "context_refs": context["context_refs"],
           "skipped_refs": context["skipped_refs"], "truncated_chars": context["truncated_chars"],
           "context_chars": len(context["text"]), "seconds": round(time.perf_counter() - start, 1)}
    if norm is not None:
        row["norm_checks"] = result.get("norm_checks")
    if v2:
        row.update({"process_checks": result.get("process_checks"), "definitions": context.get("definitions", []),
                    "scope_note": context.get("scope_note", False), "doctype_hint": bool(hint)})
    return row


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--config", choices=sorted(CONFIGS), required=True)
    p.add_argument("--limit", type=int, default=None, help="chỉ chạy N khoản đầu (thử nhanh)")
    p.add_argument("--only", nargs="*", default=None, help="chỉ chạy các node_id này")
    p.add_argument("--out-dir")
    p.add_argument("--dataset", choices=TRAFFIC_DATASETS, default="traffic_appeals")
    p.add_argument("--cache-file", default=None,
                   help="mặc định <out-dir>/llm_cache_<config>.json — mỗi cấu hình một file, chạy song song an toàn")
    p.add_argument("--cache-only", action="store_true", help="chỉ phát lại cache, không gọi API")
    p.add_argument("--force", action="store_true", help="chạy lại cả khoản đã có kết quả")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default=os.environ.get("LLM_PROVIDER", "groq"),
                   help="đặt sẵn base-url + tên model gpt-oss-120b của nhà cung cấp (key: GROQ_API_KEY / CEREBRAS_API_KEY)")
    p.add_argument("--model", default=None, help="ghi đè tên model của --provider")
    p.add_argument("--base-url", default=None, help="ghi đè base-url của --provider")
    p.add_argument("--min-interval", type=float, default=float(os.environ.get("LLM_MIN_INTERVAL", "0")),
                   help="giây tối thiểu giữa hai lần gọi API (VD 13 nếu hạn mức chỉ 5 request/phút)")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="giới hạn độ dài câu trả lời gửi kèm request (VD 8000 với Cerebras: nhà cung cấp tính độ dài trả "
                        "lời mặc định vào hạn mức token/phút → request dài bị 429 mãi). Không đổi khoá cache.")
    p.add_argument("--key-var", default=None,
                   help="chỉ dùng biến key này; mặc định Groq tự chuyển sang key _2 / _3 khi gặp 401")
    p.add_argument("--judge-provider", choices=sorted(PROVIDERS), default=None,
                   help="giám khảo Tầng 3 dùng nhà cung cấp / model KHÁC bộ sinh (tránh tự chấm); mặc định: cùng client")
    p.add_argument("--judge-model", default=None, help="tên model giám khảo (mặc định model của --judge-provider)")
    p.add_argument("--judge-key-var", default=None, help="tên biến key trong .env cho giám khảo")
    args = p.parse_args()
    args.out_dir = args.out_dir or str(DEFAULT_OUT.with_name(args.dataset) if args.dataset in TRAFFIC_DATASETS else DEFAULT_OUT)
    return resolve_endpoint(args)


def resolve_endpoint(args: argparse.Namespace) -> argparse.Namespace:
    """Điền base-url / model / cache-file mặc định theo --provider và --config (không đổi tham số đã ghi rõ)."""
    base_url, model = PROVIDERS[args.provider]
    if args.provider == "groq":  # LLM_MODEL_NAME / LLM_BASE_URL trong .env là cấu hình cũ cho Groq — không lấn nhà cung cấp khác
        base_url = os.environ.get("LLM_BASE_URL") or base_url
        model = os.environ.get("LLM_MODEL_NAME") or model
    args.base_url = args.base_url or base_url
    args.model = args.model or model
    args.cache_file = args.cache_file or str(Path(args.out_dir) / f"llm_cache_{args.config}.json")
    if getattr(args, "judge_provider", None):  # giám khảo riêng: cache riêng, không lẫn câu trả lời của bộ sinh
        judge_url, judge_model = PROVIDERS[args.judge_provider]
        args.judge_base_url = judge_url
        args.judge_model = args.judge_model or judge_model
        args.judge_cache_file = str(Path(args.out_dir) / f"llm_cache_{args.config}_judge.json")
    return args


def _select(chunks: List[Dict[str, Any]], args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.only:
        unknown = set(args.only) - {c["node_id"] for c in chunks}
        if unknown:
            raise SystemExit(f"node_id không có trong phiếu: {sorted(unknown)}")
        chunks = [c for c in chunks if c["node_id"] in args.only]
    return chunks[: args.limit] if args.limit else chunks


def check_resume(doc: Mapping[str, Any], args: argparse.Namespace,
                 current: Optional[Mapping[str, str]] = None) -> None:
    """Chạy tiếp vào file đã có: phải cùng bộ dữ liệu, model, nhà cung cấp (trừ khi --force chạy lại từ đầu).
    Kiểm cohort và nhà cung cấp trước khi tiếp tục một file đã có.
    `current` = dấu dữ liệu đầu vào hiện tại (A2): file đã ghi dấu mà dữ liệu đổi → dừng (sự cố v1.2)."""
    if not doc.get("predictions"):
        return
    # --force chạy lại MỌI khoản → không còn kết quả cũ nào được giữ, khỏi kiểm. --force kèm --only / --limit chỉ chạy
    # lại một phần → các khoản còn lại giữ kết quả cũ → vẫn phải kiểm (rà soát 2026-11-20, lỗi 3).
    partial = bool(getattr(args, "only", None) or getattr(args, "limit", None))
    if args.force and not partial:
        return
    found = {"dataset": doc.get("dataset") or "unknown", "model": doc.get("model"), "provider": doc.get("provider")}
    wanted = {"dataset": args.dataset, "model": args.model, "provider": args.provider}
    diff = {k: (found[k], wanted[k]) for k in found if found[k] is not None and found[k] != wanted[k]}
    # Giám khảo: file không ghi judge_model = giám khảo là chính bộ sinh. So cả khi file KHÔNG có khóa — trước đây
    # khóa thiếu bị bỏ qua nên chạy tiếp với --judge-provider không bị chặn (lỗi 2).
    judge_now = getattr(args, "judge_model", None) if getattr(args, "judge_provider", None) else None
    if doc.get("judge_model") != judge_now:
        diff["judge_model"] = (doc.get("judge_model"), judge_now)
    if diff:
        raise SystemExit(f"File kết quả đã có thuộc lần chạy khác {diff} (đã có → lệnh này). Dùng --out-dir khác, "
                         "hoặc --force (KHÔNG kèm --only / --limit) để chạy lại mọi khoản.")
    changed = changed_inputs(doc.get("inputs") or {}, current or {})
    if changed:
        raise SystemExit(f"Dữ liệu đầu vào đã ĐỔI so với lúc sinh file này: {changed}. Chạy tiếp sẽ trộn kết quả của "
                         "hai phiên bản dữ liệu. Dùng --force không kèm --only / --limit (khoản có prompt không đổi "
                         "lấy lại từ cache, không tốn API), hoặc --out-dir mới.")


def _summary(preds: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    out = {RULE: 0, BASELESS: 0, FAILED: 0, "ERROR": 0}
    for p in preds.values():
        out[p["outcome"]] = out.get(p["outcome"], 0) + 1
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = _parse_args()
    out_path = Path(args.out_dir) / f"predictions_{args.config}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    current = fingerprint(input_paths(args.config, args.dataset))
    run_id = inputs_id(current)
    check_resume(doc, args, current)
    other_dataset = doc.get("dataset") or "unknown" != args.dataset
    preds: Dict[str, Any] = {} if args.force and other_dataset else doc.get("predictions", {})
    files = process_files(args.dataset)
    gamma = json.loads(files["gamma"].read_text(encoding="utf-8"))
    chunks = _select(json.loads(DATASETS[args.dataset][0].read_text(encoding="utf-8")), args)
    client_cls = CacheOnlyClient if args.cache_only else RealLLMClient
    llm = client_cls(base_url=args.base_url, model_name=args.model, cache_file=args.cache_file,
                     min_interval=args.min_interval, key_var=args.key_var,
                     max_completion_tokens=args.max_tokens)
    judge_llm = (client_cls(base_url=args.judge_base_url, model_name=args.judge_model, cache_file=args.judge_cache_file,
                            min_interval=args.min_interval, key_var=args.judge_key_var,
                            max_completion_tokens=args.max_tokens)
                 if args.judge_provider else None)
    build = context_builder(args.config, args.dataset)
    cfg = CONFIGS[args.config]
    todo = [c for c in chunks if args.force or preds.get(c["node_id"], {}).get("outcome") in (None, "ERROR")]
    grounding = None
    if cfg["vacuity"] and todo:
        start = time.perf_counter()
        sys.stdout.write("Nạp log cho kiểm rỗng (B)...\n")
        sys.stdout.flush()
        grounding = load_grounding(args.dataset)
        sys.stdout.write(f"  {grounding.num_cases} hồ sơ, {time.perf_counter() - start:.0f}s\n")
    process = load_process_v2(grounding, args.config, args.dataset) if cfg.get("v2") else None
    bridge_path = MAPPING_GRAPHS[args.dataset]
    bridge = (load_bridge(json.loads(bridge_path.read_text(encoding="utf-8")))
              if (cfg.get("norm") or cfg.get("v2")) and bridge_path.exists() else None)
    if args.dataset in TRAFFIC_DATASETS and bridge and load_ontology(files["ontology"]) is None:
        raise SystemExit("Traffic ontology must be approved before using MAPS_TO.")
    if cfg.get("v2") and cfg.get("v2_hint", True) and bridge is None:
        raise SystemExit(f"Cấu hình {args.config} cần tầng Cầu nối {bridge_path.name} cho gợi ý MAPS_TO "
                         "(python scripts/build_mapping_graph.py) — thiếu thì Z chạy như Z-noHint mà không báo.")
    if cfg.get("norm") and (bridge is None or load_ontology(files["ontology"]) is None):
        raise SystemExit(f"Cấu hình N cần ontology ĐÃ DUYỆT và tầng Cầu nối {bridge_path.name} "
                         "(python scripts/build_mapping_graph.py) — đăng ký trước B6.")
    code = code_version(PROJECT_ROOT)
    old_code = (doc.get("code") or {}).get("sha256")
    if doc.get("predictions") and not args.force and old_code and old_code != code["sha256"]:
        sys.stdout.write(f"Chú ý: file được sinh bằng code {old_code}, lần này code {code['sha256']} — mỗi khoản ghi "
                         "code_sha riêng; score_cap sẽ báo file lẫn phiên bản code.\n")
    meta = {"config": args.config, "options": cfg, "model": args.model, "provider": args.provider,
            "base_url": args.base_url, "key_var": args.key_var or "default", "cache_file": str(args.cache_file),
            "max_completion_tokens": args.max_tokens,
            "profile": profile_for(args.config, args.dataset).name, "timezone": timezone_for(args.dataset),
            **({"judge_model": args.judge_model, "judge_provider": args.judge_provider} if judge_llm else {}),
            "inputs": current, "inputs_id": run_id, "code": code}
    meta["dataset"] = args.dataset
    if cfg.get("norm"):
        meta["norm"] = {"preregistration": None,
                        "ontology_approved_at": bridge.approved_at,
                        "maps_to_source": bridge_path.name}
    if process is not None:
        onto_ok = process.ontology is not None
        if not onto_ok:
            sys.stdout.write(f"Ontology {files['ontology'].name} chưa duyệt. Gợi ý MAPS_TO chưa sẵn sàng.\n")
        meta["v2"] = {"ontology_approved": onto_ok, "mass_threshold": MASS_VIOLATION_THRESHOLD,
                      "mass_check": process.mass is not None,
                      "preregistration": None}
    unsaved = False
    for i, chunk in enumerate(chunks, start=1):
        nid = chunk["node_id"]
        if chunk not in todo:
            continue
        try:
            preds[nid] = {**run_clause(chunk, build(chunk), gamma, llm, args.config, grounding, process,
                                       args.dataset, bridge, judge_llm), "inputs_id": run_id,
                          "code_sha": code["sha256"]}
        except Exception as exc:  # ghi lỗi từng khoản (VD hết quota, cache miss), không dừng cả đợt
            preds[nid] = {"node_id": nid, "round": chunk.get("round"), "outcome": "ERROR",
                          "error": f"{type(exc).__name__}: {str(exc)[:300]}", "inputs_id": run_id,
                          "code_sha": code["sha256"]}
        p = preds[nid]
        sys.stdout.write(f"[{i}/{len(chunks)}] {nid:<18} {p['outcome']:<8} "
                         f"vòng={p.get('rounds_needed', '-')} {p.get('seconds', '')}s\n")
        sys.stdout.flush()  # log ra file vẫn thấy tiến độ ngay
        unsaved = not write_json_atomic(out_path, {**meta, "predictions": preds, "summary": _summary(preds)})
        if unsaved:
            sys.stderr.write(f"CẢNH BÁO: {out_path.name} đang bị khoá (VD OneDrive) — kết quả giữ trong bộ nhớ, "
                             "lần ghi sau ghi đủ.\n")
    # lần ghi cuối thất bại: thử lại; vẫn khoá thì báo lỗi rõ (exit 2) thay vì để file thiếu khoản cuối mà không ai biết
    if unsaved and not write_json_atomic(out_path, {**meta, "predictions": preds, "summary": _summary(preds)}):
        sys.stderr.write(f"LỖI: không ghi được {out_path} (file bị khoá). Câu trả lời LLM đã nằm trong cache — "
                         "chạy lại cùng lệnh với --cache-only để ghi lại kết quả.\n")
        return 2
    sys.stdout.write(f"\nTổng hợp {args.config}: {_summary(preds)}\nĐã ghi {out_path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
