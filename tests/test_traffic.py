"""Offline contracts for the traffic cohort, Normattiva parser and all six experiment configurations."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from scripts.build_traffic_process import read_traces
from scripts.build_traffic_legal import _answer_line
from scripts.run_cap_generation import context_builder, input_paths, load_grounding, profile_for
from src.datasets import PREFECTURE_APPEAL_ENTRY, TRAFFIC_DATASETS
from src.evaluation.cap_gold import parse_label_sheet
from src.kg.mapping_graph_builder import build_mapping_graph
from src.kg.metamodel import validate_graph
from src.kg.ontology_mapping import doctype_terms
from src.mde.schema_from_kg import gamma_from_kg
from src.preprocessing.traffic_law import build_legal
from src.symbolic.domain_profiles import build_generation_messages
from src.symbolic.time_windows import TimeWindow, within
from src.symbolic.verbalizer_roundtrip import extract_clause_dates, extract_clause_numeric_entities


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REVIEW = ROOT / "data/review"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_html_corpus_and_reference_targets():
    chunks, graph = build_legal((ROOT / "data/raw/traffic/sources").glob("*.html"))
    assert graph == load(PROCESSED / "traffic_legal_graph.json")
    assert not validate_graph(graph)
    saved = load(PROCESSED / "traffic_chunks.json")
    assert [(c["node_id"], c["text_it"], c["refs"]) for c in chunks] == [
        (c["node_id"], c["text"], c["refs"]) for c in saved]
    by_id = {c["node_id"]: c for c in chunks}
    # Independently supplied examples in the scope guide; never inputs of the extractor.
    expected = {
        "203(2)": ["CDS:Art203(1)", "CDS:Art203(1-bis)"],
        "204(1)": ["CDS:Art203(2)", "CDS:Art195(2)"],
        "204(1-bis)": ["CDS:Art203(1-bis)", "CDS:Art203(2)", "CDS:Art204(1)"],
        "204(1-ter)": ["CDS:Art204(1)"], "204(2)": ["CDS:Art201"],
        "203(3)": ["L689:Art17"], "206(1)": ["CDS:Art202", "CDS:Art204", "L689:Art22", "L689:Art27"]}
    for source, targets in expected.items():
        assert set(targets) <= {r["target"] for r in by_id["CDS:Art" + source]["refs"]}
    assert not next(r["in_scope"] for r in by_id["CDS:Art206(1)"]["refs"] if r["target"] == "L689:Art22")
    assert "g) rilevazione" in by_id["CDS:Art201(1-bis)"]["text"]
    assert "L689:Art17(p8)" in by_id and "CDS:Art195(3-bis)" in by_id
    assert parse_label_sheet("\n".join(_answer_line(n) for n in by_id)).keys() == by_id.keys()
    assert [i["node_id"] for i in load(REVIEW / "traffic_item_candidates.json")] == list(by_id)


def test_cohort_uses_all_local_dates_and_stable_order(tmp_path):
    def trace(name, times):
        events = "".join(f'<event><string key="concept:name" value="Step{i}"/>'
                         f'<date key="time:timestamp" value="{t}"/></event>' for i, t in enumerate(times))
        return f'<trace><string key="concept:name" value="{name}"/>{events}</trace>'
    early, first = "2006-12-31T22:00:00Z", "2006-12-31T23:00:00Z"
    last, late = "2008-12-31T22:30:00Z", "2008-12-31T23:00:00Z"
    path = tmp_path / "test.xes"
    path.write_text("<log>" + trace("keep", [first, first, last]) + trace("early", [early, first])
                    + trace("late", [first, late]) + "</log>", encoding="utf8")
    events, cases = read_traces(path)
    assert cases["case:concept:name"].tolist() == ["keep"]
    assert events["concept:name"].tolist() == ["Step0", "Step1", "Step2"]


@pytest.mark.parametrize("dataset", TRAFFIC_DATASETS)
def test_process_projection_and_ontology_contract(dataset):
    graph = load(PROCESSED / f"{dataset}_process_graph.json")
    gamma = load(PROCESSED / f"gamma_{dataset}.json")
    assert not validate_graph(graph)
    assert gamma_from_kg(graph, dataset) == gamma
    profile = load(PROCESSED / f"{dataset}_process_profile.json")
    assert profile["years"] == [2007, 2008]
    onto = load(REVIEW / f"{dataset}_ontology.json")
    assert onto["dataset"] == profile["dataset"] == dataset
    assert set(onto["doctypes"]) == set(profile["activities"]) == set(gamma["valid_activities"])
    reduced_payment = "pagamento in misura ridotta"
    if dataset == "traffic_appeals":
        ordered_payment = "pagamento della somma ingiunta"
        assert doctype_terms(ordered_payment, onto)["Payment"] == [ordered_payment]
        assert "Payment" not in doctype_terms(reduced_payment, onto)
    else:
        assert doctype_terms(reduced_payment, onto)["Payment"] == [reduced_payment]
    with pytest.raises(ValueError):
        build_mapping_graph({**onto, "status": "draft"}, {"nodes": [], "edges": []}, graph)


def test_time_and_italian_entities():
    text = "entro centocinquanta giorni, giorni sessanta oppure due mesi; primo gennaio e ventitré marzo"
    assert {(150, "days"), (60, "days"), (2, "months")} <= set(extract_clause_numeric_entities(text))
    assert extract_clause_dates(text) == {(1, 1), (3, 23)}
    tz = ZoneInfo("Europe/Rome")
    a, b = (datetime(2008, 3, day, tzinfo=tz).timestamp() for day in (29, 31))
    assert within(a, a + 3600, TimeWindow(0, 0, "wd"), tz, True, False)
    assert b - a == 47 * 3600
    assert within(a, b, TimeWindow(2, 2, "d"), tz, calendar_periods=True, roll_weekends=False)
    assert not within(a, b, TimeWindow(0, 1, "d"), tz, calendar_periods=True, roll_weekends=False)


@pytest.mark.parametrize("config", ["X", "Y", "Y-noVac", "R", "Z", "N", "Y-noDuty"])
@pytest.mark.parametrize("dataset", TRAFFIC_DATASETS)
def test_generation_prompt_offline(config, dataset):
    paths = input_paths(config, dataset)
    assert all("traffic" in path.name for path in paths.values())
    assert paths["gamma"].name == f"gamma_{dataset}.json"
    assert paths["clauses"].name == "traffic_chunks.json"
    if config in ("Z", "N"):
        assert paths["ontology"].name == f"{dataset}_ontology.json"
        assert paths["mapping_graph"].name == f"{dataset}_mapping_graph.json"
    c = next(c for c in load(paths["clauses"]) if c["node_id"] == "CDS:Art203(2)")
    chunk = context_builder(config, dataset)(c)
    profile = profile_for(config, dataset)
    msgs = build_generation_messages(profile, chunk, load(paths["gamma"]), ["Response"], json.dumps)
    assert "Europe/Rome" in msgs[0]["content"] and c["text_it"] in msgs[-1]["content"]
    if dataset == "traffic_appeals":
        assert PREFECTURE_APPEAL_ENTRY in profile.judge_context and PREFECTURE_APPEAL_ENTRY in msgs[0]["content"]
    assert profile.abstain_enabled == (config != "Y-noDuty")
    assert ("norm_type" in msgs[0]["content"]) == (config == "N")
    if config == "Y":
        assert set(chunk["context_refs"]) == {"CDS:Art203(1)", "CDS:Art203(1-bis)"}


def test_grounding_engine_when_parquet_available():
    paths = input_paths("Y", "traffic")
    if not paths["log_events"].exists():
        pytest.skip("Rebuild locally from the XES to check the parquet files")
    events = pd.read_parquet(paths["log_events"])
    cases = pd.read_parquet(paths["log_cases"])
    assert set(events["case:concept:name"]) == set(cases["case:concept:name"])
    assert set(events["time:timestamp"].dt.tz_convert("Europe/Rome").dt.year) == {2007, 2008}
    engine = load_grounding("traffic").engine
    assert engine.num_cases == len(cases) and engine.timezone == "Europe/Rome"


def test_appeals_retains_every_event_of_every_selected_case():
    full = input_paths("Y", "traffic")
    appeals = input_paths("Y", "traffic_appeals")
    if not full["log_events"].exists() or not appeals["log_events"].exists():
        pytest.skip("Rebuild both local parquet datasets for the cross-cohort check")
    parent = pd.read_parquet(full["log_events"])
    cid = "case:concept:name"
    selected = parent.loc[parent["concept:name"].eq(PREFECTURE_APPEAL_ENTRY), cid].unique()
    events = pd.read_parquet(appeals["log_events"])
    cases = pd.read_parquet(appeals["log_cases"])
    pd.testing.assert_frame_equal(events, parent[parent[cid].isin(selected)].reset_index(drop=True))
    parent_cases = pd.read_parquet(full["log_cases"])
    pd.testing.assert_frame_equal(cases, parent_cases[parent_cases[cid].isin(selected)].reset_index(drop=True))
    assert len(selected) == len(cases) == 322
    assert len(events) == 2062
    engine = load_grounding("traffic_appeals").engine
    assert engine.num_cases == 322 and engine.timezone == "Europe/Rome" and not engine.roll_weekends
