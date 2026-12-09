"""Build the observed Traffic Fines process layer from complete XES traces in the study window."""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import PREFECTURE_APPEAL_ENTRY, TRAFFIC_DATASETS
from src.kg.process_graph_builder import ACTIVITY_COL, CASE_COL, TIME_COL, build_process_graph
from src.kg.process_profile import build_process_profile
from src.mde.schema_from_kg import gamma_from_kg

ROME = ZoneInfo("Europe/Rome")


def attributes(element):
    row = {}
    for child in element:
        tag = child.tag.rsplit("}", 1)[-1]
        key = child.get("key")
        if key and tag in {"date", "string", "int", "float", "boolean"}:
            value = child.attrib["value"]
            if tag == "date":
                value = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if value.tzinfo is None:
                    raise ValueError(f"Missing timezone on {key}")
            elif tag == "boolean":
                value = value == "true"
            elif tag in {"int", "float"}:
                value = (int if tag == "int" else float)(value)
            row[key] = value
    return row


def read_traces(path, first_year=2007, last_year=2008):
    events, cases, seen = [], [], set()
    stream = ET.iterparse(path, events=("start", "end"))
    _, root = next(stream)
    for event, trace in stream:
        if event != "end" or trace.tag.rsplit("}", 1)[-1] != "trace":
            continue
        case = {"case:" + k: v for k, v in attributes(trace).items()}
        cid = case[CASE_COL]
        if cid in seen:
            raise ValueError(f"Duplicate trace ID: {cid}")
        seen.add(cid)
        rows = [attributes(e) for e in trace if e.tag.rsplit("}", 1)[-1] == "event"]
        years = [r[TIME_COL].astimezone(ROME).year for r in rows]
        if years and first_year <= min(years) and max(years) <= last_year:
            cases.append(case)
            events.extend({**r, CASE_COL: cid} for r in rows)
        trace.clear()
        root.remove(trace)
    if not cases:
        raise ValueError("No complete trace in the selected observation window")
    df = pd.DataFrame(events)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], utc=True)
    return df, pd.DataFrame(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xes", required=True, type=Path)
    parser.add_argument("--dataset", choices=TRAFFIC_DATASETS, default="traffic")
    args = parser.parse_args()
    events, cases = read_traces(args.xes)
    dataset = args.dataset
    scope = "all observed events within 2007–2008"
    if dataset == "traffic_appeals":
        selected = events.loc[events[ACTIVITY_COL].eq(PREFECTURE_APPEAL_ENTRY), CASE_COL].unique()
        if not len(selected):
            raise ValueError(f"No scoped case contains {PREFECTURE_APPEAL_ENTRY}")
        events = events.loc[events[CASE_COL].isin(selected)]
        cases = cases.loc[cases[CASE_COL].isin(selected)]
        scope += f", retaining every event of every case containing '{PREFECTURE_APPEAL_ENTRY}'"
    graph = build_process_graph(events, cases).to_dict()
    gamma = gamma_from_kg(graph, dataset=dataset)
    profile = build_process_profile(events, cases, dataset=dataset)
    with args.xes.open("rb") as stream:
        profile["source"] = {"file": args.xes.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                             "scope": scope, "timezone": ROME.key}
    interim = ROOT / "data/interim"
    interim.mkdir(parents=True, exist_ok=True)
    events.to_parquet(interim / f"{dataset}_events.parquet", index=False)
    cases.to_parquet(interim / f"{dataset}_cases.parquet", index=False)
    processed = ROOT / "data/processed"
    processed.mkdir(parents=True, exist_ok=True)
    for name, obj in [(f"{dataset}_process_graph", graph), (f"gamma_{dataset}", gamma), (f"{dataset}_process_profile", profile)]:
        (processed / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    cohort_note = (f" Chỉ lấy hồ sơ có bước `{PREFECTURE_APPEAL_ENTRY}` ({len(cases)} hồ sơ, {len(events)} sự kiện)."
                   if dataset == "traffic_appeals" else "")
    lines = ["# Từ vựng Road Traffic Fines", "",
             f"Nguồn: gamma_{dataset}.json, chiếu từ KG của các trace nằm trọn trong 2007–2008 theo Europe/Rome." + cohort_note, "",
             "## Activity", "", *[f"- `{a}`" for a in gamma["valid_activities"]]]
    for key, title in [("case_attributes", "Thuộc tính hồ sơ"), ("event_attributes", "Thuộc tính sự kiện")]:
        lines += ["", "## " + title, ""]
        if not gamma[key]:
            lines.append("Γ không có thuộc tính nghiệp vụ mức hồ sơ.")
        for name, entry in gamma[key].items():
            domain = json.dumps(entry.get("domain", {}), ensure_ascii=False)
            lines.append(f"- `{name}` ({entry['type']})" + (f", miền quan sát `{domain}`" if domain != "{}" else ""))
    (ROOT / "docs" / f"{dataset.upper()}_VOCABULARY.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"{len(cases)} cases, {len(events)} events, {len(gamma['valid_activities'])} activities")


if __name__ == "__main__":
    main()
