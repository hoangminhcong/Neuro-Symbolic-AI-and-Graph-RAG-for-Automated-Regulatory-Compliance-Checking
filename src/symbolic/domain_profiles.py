"""Prompt profiles for process compliance generation and semantic verification."""

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


from ..datasets import TRAFFIC_DUTY_BEARERS


@dataclass(frozen=True)
class FewShotExample:
    clause_id: str
    clause_text: str
    activities: Tuple[str, ...]
    case_attributes: Tuple[Tuple[str, str], ...]  # (tên, kiểu Γ)
    event_attributes: Tuple[Tuple[str, str], ...]
    answer: Mapping[str, Any] = field(default_factory=dict)  # thứ tự khóa = thứ tự trong JSON gửi LLM


@dataclass(frozen=True)
class DomainProfile:
    name: str
    generator_system: str  # có chỗ '{templates}'
    clause_label: str
    show_attribute_types: bool
    examples: Tuple[FewShotExample, ...]
    judge_role: str
    judge_clause_phrase: str
    judge_context: str
    case_noun: str
    # Kiểm D (obligation_gate.py): LLM phân tích nghĩa vụ trước và được trả no_constraint. BPIC2017: tắt.
    abstain_enabled: bool = False
    duty_bearers: Tuple[str, ...] = ()


def _attr_list(attrs: Sequence[Tuple[str, str]], show_types: bool) -> List[str]:
    return [f"{n} ({t})" if show_types else n for n, t in attrs]


def _query(profile: DomainProfile, clause_id: str, text: str, activities: Sequence[str],
           case_attrs: Sequence[Tuple[str, str]], event_attrs: Sequence[Tuple[str, str]], final: bool) -> str:
    content = (
        f"{profile.clause_label} ({clause_id}): {text}\n"
        f"Allowed Activities: {list(activities)}\n"
        f"Allowed Case Attributes: {_attr_list(case_attrs, profile.show_attribute_types)}\n"
        f"Allowed Event Attributes: {_attr_list(event_attrs, profile.show_attribute_types)}"
    )
    return content + "\nReturn the DECLARE constraint as a valid JSON object." if final else content


def _schema_attrs(attrs: Mapping[str, Mapping[str, Any]]) -> List[Tuple[str, str]]:
    return [(name, str(meta.get("type", "String"))) for name, meta in attrs.items()]


def build_generation_messages(
    profile: DomainProfile,
    chunk: Mapping[str, Any],
    process_schema: Mapping[str, Any],
    allowed_templates: Sequence[str],
    dumps: Callable[[Any], str],
) -> List[Dict[str, str]]:
    """System + các cặp ví dụ few-shot + câu hỏi thật. `dumps` = json.dumps (giữ đúng định dạng cũ)."""
    system = profile.generator_system.replace("{templates}", str(list(allowed_templates)))
    messages = [{"role": "system", "content": system}]
    for ex in profile.examples:
        messages.append({"role": "user", "content": _query(
            profile, ex.clause_id, ex.clause_text, ex.activities, ex.case_attributes, ex.event_attributes,
            final=False)})
        messages.append({"role": "assistant", "content": dumps(dict(ex.answer))})
    messages.append({"role": "user", "content": _query(
        profile, chunk["article_id"], chunk["text"], process_schema["valid_activities"],
        _schema_attrs(process_schema["case_attributes"]), _schema_attrs(process_schema["event_attributes"]),
        final=True)})
    return messages


JUDGE_NOTES_USE = ("Use these notes only to judge whether each activity is the step the clause talks about; "
                   "they describe the event log, not the law.")


def build_judge_prompt(profile: DomainProfile, chunk: Mapping[str, Any], ast_json: str, verbalized: str,
                       notes: str = "") -> str:
    """notes (v2): ghi chú activity khai phá từ log; rỗng → prompt giữ nguyên từng byte như v1."""
    context = f"{profile.judge_context}\n" + (f"\n{notes}\n{JUDGE_NOTES_USE}\n" if notes else "")
    return (
        f"{profile.judge_role}\n"
        f"Compare the original {profile.judge_clause_phrase} with the back-translated business process constraint:\n"
        f"- Original Legal Clause ({chunk['article_id']}): \"{chunk['text']}\"\n"
        f"- Candidate AST JSON: {ast_json}\n"
        f"- Back-translated Constraint: \"{verbalized}\"\n"
        "\n"
        "Context:\n"
        f"{context}"
        "\n"
        "Provide compiler-style diagnostic feedback WITHOUT revealing any benchmark ground-truth answers.\n"
        'Return JSON only: {"verdict": "EQUIVALENT" | "REVERSED_ORDER" | "THRESHOLD_MISMATCH" | "BASELESS", '
        '"diagnostic_feedback": "..."}\n'
    )


# --------------------------------------------------------------------------- BPIC2017 (chữ y nguyên bản cũ)

_NO_CONDITION = {"activation_attr": None, "activation_op": None, "activation_val": None}

BPIC2017_PROFILE = DomainProfile(
    name="bpic2017",
    generator_system=(
        "You are a formal compliance assistant for financial workflows. "
        "Translate the cited EU Directive clause "
        "into a formal DECLARE constraint in JSON format.\n"
        "Allowed DECLARE templates: {templates}\n"
        "Return valid JSON with keys: article_id, template_name, activation_activity, target_activity, "
        "activation_attr, activation_op, activation_val, time_min, time_max, time_unit.\n"
        "IMPORTANT RULES:\n"
        "1. Only specify activation_attr, activation_op, activation_val, or time_max if explicitly stated in the directive clause; otherwise, you MUST set them to null.\n"
        "2. Numeric monetary thresholds (e.g. 500) belong to activation_val as a float (e.g. 500.0) with activation_op (e.g. '<=', '>=').\n"
        "3. Durations (e.g. 7 days) belong to time_max (e.g. 7) with time_unit ('s', 'm', 'h', 'd')."
    ),
    clause_label="Directive Clause",
    show_attribute_types=False,
    examples=(
        FewShotExample(
            clause_id="Article Example-1",
            clause_text="The creditor shall verify the identity of the consumer before granting the credit.",
            activities=("Identity_Verification", "Account_Opening"),
            case_attributes=(("case:RequestedAmount", "Float"),),
            event_attributes=(("Action", "String"),),
            answer={"article_id": "Article Example-1", "template_name": "Precedence",
                    "activation_activity": "Identity_Verification", "target_activity": "Account_Opening",
                    **_NO_CONDITION, "time_min": None, "time_max": None, "time_unit": None},
        ),
        FewShotExample(
            clause_id="Article Example-2",
            clause_text="For incoming transfers exceeding EUR 5,000, the bank shall notify the compliance officer within 3 days.",
            activities=("Receive_Transfer", "Notify_Officer"),
            case_attributes=(("case:CustomerSegment", "String"),),
            event_attributes=(("TransferAmount", "Float"),),
            answer={"article_id": "Article Example-2", "template_name": "Response",
                    "activation_activity": "Receive_Transfer", "target_activity": "Notify_Officer",
                    "activation_attr": "TransferAmount", "activation_op": ">", "activation_val": 5000.0,
                    "time_min": None, "time_max": 3, "time_unit": "d"},
        ),
    ),
    judge_role="You are a formal semantic compliance judge for financial process mining.",
    judge_clause_phrase="EU Directive 2008/48/EC legal clause",
    judge_context=(
        "In business process modeling for financial institutions, statutory principles are operationalized into concrete workflow steps and status transitions in the bank's IT system.\n"
        "- An operational workflow constraint that logically supports, facilitates, or implements the statutory obligation stated in the clause is a legitimate implementation and should be classified as EQUIVALENT.\n"
        "- Do NOT classify a constraint as BASELESS simply because IT activity names do not appear verbatim in the Directive text.\n"
        "- STRICTLY classify as BASELESS if and only if:\n"
        "   1. The transaction or domain is explicitly EXCLUDED from the Directive's scope by the clause;\n"
        "   2. The constraint introduces a quantitative threshold or deadline that is not stated in the clause;\n"
        "   3. The claimed rule contradicts the legal text (e.g. it turns a right granted to one party into an obligation imposed on that party)."
    ),
    case_noun="credit case",
)


_DECLARE_INSTRUCTIONS = (
    "Allowed DECLARE templates: {templates}\n"
    "Return valid JSON with keys: article_id, template_name, activation_activity, target_activity, "
    "activation_attr, activation_op, activation_val, extra_conditions, time_min, time_max, time_unit.\n"
    "IMPORTANT RULES:\n"
    "1. Only specify activation_attr, activation_op, activation_val, extra_conditions, or time_max if explicitly stated in the clause; otherwise, you MUST set them to null (extra_conditions to []).\n"
    "2. Numeric thresholds belong to activation_val as a number with activation_op (e.g. '<=', '>='). "
    "Case attributes (prefix 'case:') may be used as conditions; Boolean attributes are compared with == true or == false.\n"
    "3. Durations belong to time_max with the unit stated in the clause, never converted: time_unit 'd' (calendar days), "
    "'wd' (working days), 'w' (weeks), 'mo' (calendar months), 'h', 'm' or 's' (e.g. 'within two months' -> time_max 2, time_unit 'mo').\n"
    "4. If several conditions must hold together, put the first in activation_attr/activation_op/activation_val "
    "and the others in extra_conditions as a list of {\"attr\": ..., \"op\": ..., \"val\": ...}; all conditions are combined with AND. "
    "Conditions apply to the event that activates the constraint: the activation_activity for Existence, Response and similar "
    "templates, but the target_activity (the later event) for Precedence, Alternate Precedence, Chain Precedence and Not Precedence. "
    "A condition on a case attribute with Existence means EVERY case must contain such an event; to say 'cases with property X "
    "must contain A', use Responded Existence from an activity present in every case to A, with the condition on X.\n"
    "4b. If the same step is recorded by different activities (e.g. a different document type in different years), "
    "activation_activity or target_activity may be a group written as {Activity 1 | Activity 2}.\n"
    "5. A fixed calendar date uses the attribute \"date\" (the calendar date of the event) with a value "
    "\"year-MM-DD\" (year = the year of the case), \"year+1-MM-DD\" (the following year) or \"YYYY-MM-DD\" (a fixed year). "
    "A period between two dates is two conditions on \"date\"."
)

_NORM_RULE = (
    "\n8. In obligation_analysis also give \"norm_type\": one of [\"action_order\", \"deadline\", \"prohibition\", "
    "\"content_requirement\", \"calculation\", \"organisational\", \"penalty\", \"definition\"], \"action\": a verbatim "
    "quote of the action phrase the clause regulates, and \"deadline\": a verbatim quote of the period or date stated "
    "in the clause, or null. Norm types:\n"
    "- action_order: a step in processing a case must take place, or must take place before or after another step;\n"
    "- deadline: a step must take place within a period or by a date;\n"
    "- prohibition: a step must not take place, possibly under conditions (e.g. a prohibited procedural step);\n"
    "- content_requirement: what an application, declaration, document, check or report must contain, cover or identify;\n"
    "- calculation: how an amount, area, rate or reduction is calculated;\n"
    "- organisational: responsibilities, systems, registers, records, delegation, public bodies' general duties;\n"
    "- penalty: the size or computation of an administrative penalty or reduction;\n"
    "- definition: definitions, scope, or references to other provisions.\n"
    "Only action_order, deadline and prohibition can be expressed as a DECLARE constraint; for every other type set "
    "observable_in_log to false and return no_constraint.\n"
    "9. The template must match norm_type: action_order -> Existence, Init, Exactly1, Choice, Exclusive Choice, "
    "Responded Existence, Response, Alternate Response, Chain Response, Precedence, Alternate Precedence or "
    "Chain Precedence; deadline -> Response, Alternate Response, Chain Response, Precedence, Alternate Precedence or "
    "Chain Precedence with time_max, or Existence / Absence with a condition on \"date\" (a deadline 'A by date D' "
    "is Absence(A) with date > D); prohibition -> Absence, Not Responded Existence, Not Response, Not Precedence or "
    "Not Co-Existence."
)


_TRAFFIC_CONTEXT = (
    "One case is one road traffic fine processed by a local police force in Italy. "
    "The observation cohort contains complete observed traces within 2007–2008 (Europe/Rome). "
    "Use the Italian wording of the historical provisions as at 2009-01-01. "
    "Distinguish dispatch, receipt, issue, and recording dates. A right or an observed pattern alone "
    "does not impose a duty. Observation ending does not establish case closure."
)

_TRAFFIC_SYSTEM = (
    "Translate the Italian provision into a formal DECLARE constraint in JSON format. " + _TRAFFIC_CONTEXT + "\n"
    + _DECLARE_INSTRUCTIONS
    + "\nThis log has no case:year attribute. Use fixed calendar dates only when supported by the text."
)
TRAFFIC_PROFILE_NO_DUTY = DomainProfile(
    name="traffic-noduty", generator_system=_TRAFFIC_SYSTEM,
    show_attribute_types=True, judge_role="You are a formal semantic compliance judge for public administration process mining.",
    examples=(), clause_label="Italian traffic law provision", judge_clause_phrase="Italian traffic law provision",
    judge_context=_TRAFFIC_CONTEXT + " Evaluate the actor, action, conditions, temporal units and log evidence.",
    case_noun="traffic fine case",
)
TRAFFIC_PROFILE = replace(
    TRAFFIC_PROFILE_NO_DUTY, name="traffic", abstain_enabled=True, duty_bearers=TRAFFIC_DUTY_BEARERS,
    examples=(), generator_system=_TRAFFIC_SYSTEM + "\nInclude obligation_analysis with duty_bearer (one of "
    + ", ".join(TRAFFIC_DUTY_BEARERS) + "), observable_in_log (boolean) and evidence (verbatim Italian quote). "
    "For an unobservable obligation return only article_id, obligation_analysis and no_constraint: true.",
)
TRAFFIC_PROFILE_NORM = replace(TRAFFIC_PROFILE, name="traffic-norm",
                               generator_system=TRAFFIC_PROFILE.generator_system + _NORM_RULE)
