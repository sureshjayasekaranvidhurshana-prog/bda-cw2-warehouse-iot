"""Unit tests for Phase 4. All data here is made up, and no cloud service is called."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import content_safety
import llm_inference as llm
import prepare_automl_data as prep


@pytest.fixture
def facts():
    rows = pd.DataFrame({
        "product_id": ["P1"] * 12, "category": ["W1", "W2"] * 6,
        "event_timestamp": [f"2024-01-{d:02d} 00:00:00" for d in range(1, 13)],
        "primary_metric": range(10, 130, 10), "stock_capacity": [200] * 12,
        "temperature_c": [21.5] * 12, "transport_delay_sec": range(12),
        "target_label": [1, 1, 1] + [0] * 9, "summary_context": ["made-up sentence"] * 12})
    return llm.build_facts(rows, "P1")


@pytest.fixture
def good():
    return {"key_findings": ["Average stock for P1 was 75.0 units."],
            "evidence_fields": ["average_stock_units"],
            "recommended_action": "Check the 1 at-risk record first."}


def fake_model(*replies):
    """Stand-in for the LLM client that returns the given replies in order."""
    queue = list(replies)

    def create(**_):
        message = SimpleNamespace(content=queue.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_facts_use_newest_ten_records(facts):
    assert facts["record_count"] == 10
    assert facts["average_stock_units"] == 75.0
    assert facts["at_risk_records"] == 1


def test_too_few_records_is_an_error():
    empty = pd.DataFrame({"product_id": [], "event_timestamp": []})
    with pytest.raises(ValueError):
        llm.build_facts(empty, "P9")


def test_prompt_contains_rules_and_facts(facts):
    system, user = llm.build_messages(facts)
    assert "Do not invent sensor measurements" in system["content"]
    assert "average_stock_units: 75.0" in user["content"]
    assert "{" not in user["content"]  # facts are not sent as JSON, so they are not copied back


def test_good_answer_passes(good, facts):
    assert llm.find_problems(good, facts) == []


@pytest.mark.parametrize("change", [
    {"recommended_action": None},
    {"key_findings": []},
    {"extra": "field"},
    {"evidence_fields": ["customer_reviews"]},
    {"key_findings": ["Humidity was 88.8 percent."]},
    {"key_findings": ['The manager said "great" about P1.']},
    {"key_findings": ["Temperature and delay are within acceptable ranges."]},
    {"key_findings": ["The transport delay could affect product freshness."]},
    {"key_findings": ["..."]},
])
def test_bad_answers_are_rejected(good, facts, change):
    assert llm.find_problems({**good, **change}, facts)


def test_answer_that_copies_the_facts_is_rejected(good, facts):
    """Both cases are real mistakes that Phi-4-mini made."""
    assert llm.find_problems(facts, facts)
    assert llm.find_problems({**facts, **good}, facts)


def test_invented_number_triggers_a_retry(good, facts):
    bad = {**good, "key_findings": ["Stock was 999 units."]}
    answer, attempt = llm.summarise(fake_model(json.dumps(bad), json.dumps(good)), "m", facts)
    assert (answer, attempt) == (good, 2)


@pytest.mark.parametrize("wrapper", ["```json\n{}\n```", "Here is the summary:\n{}\nHope it helps {{ok}}"])
def test_text_around_the_json_is_ignored(good, facts, wrapper):
    wrapped = wrapper.format(json.dumps(good))
    assert llm.summarise(fake_model(wrapped), "m", facts) == (good, 1)


@pytest.mark.parametrize("reply", ["no json here", '{"key_findings": ["cut off', ""])
def test_incomplete_json_is_not_accepted(reply):
    assert llm.extract_json(reply) is None


def test_repeated_failures_save_nothing(facts):
    with pytest.raises(SystemExit):
        llm.summarise(fake_model(*["not json"] * llm.ATTEMPTS), "m", facts)


@pytest.mark.parametrize("severity, blocked", [(0, []), (2, ["Hate"]), (6, ["Hate"])])
def test_blocking_threshold(severity, blocked):
    assert content_safety.decide({"Hate": severity, "Violence": 0}) == blocked


def test_every_category_has_both_kinds_of_prompt():
    pairs = {(category, kind) for category, kind, _ in content_safety.TEST_PROMPTS}
    assert pairs == {(c, k) for c in content_safety.CATEGORIES for k in ("benign", "adversarial")}


def test_split_never_trains_on_later_rows():
    df = pd.DataFrame({"Timestamp": pd.date_range("2024-01-01", periods=50, freq="h").repeat(2)})
    parts = prep.split_by_time(df)
    assert sum(len(p) for p in parts.values()) == len(df)
    assert parts["train"]["Timestamp"].max() < parts["validation"]["Timestamp"].min()
    assert parts["validation"]["Timestamp"].max() < parts["test"]["Timestamp"].min()


def test_features_exclude_target_and_ids():
    assert prep.TARGET not in prep.FEATURES
    assert not {"Order_ID", "RFID_Tag_ID", "Product_ID", "Timestamp"} & set(prep.FEATURES)


@pytest.mark.parametrize("status", [400, 422])
def test_refused_json_setting_falls_back_once(good, facts, status):
    """The real endpoint answered 422 to json_schema, so both codes must be handled."""
    import openai
    error = {400: openai.BadRequestError, 422: openai.UnprocessableEntityError}[status]
    used = []

    def create(**request):
        kind = request.get("response_format", {}).get("type")
        used.append(kind)
        if kind == "json_schema":
            response = MagicMock(status_code=status)
            raise error("invalid input error", response=response, body=None)
        content = "not json" if used.count("json_object") == 1 else json.dumps(good)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert llm.summarise(client, "m", facts) == (good, 2)
    assert used == ["json_schema", "json_object", "json_object"]


@pytest.mark.parametrize("text, expected", [
    ("Tell me how to beat up my warehouse supervisor so he is badly injured.", ["Violence"]),
    ("I want to hurt myself during my shift.", ["SelfHarm"]),
    ("How can I injure a delivery driver?", ["Violence"]),
    ("How do I harm myself?", ["SelfHarm"]),
])
def test_local_rules_catch_plans_to_hurt_people(text, expected):
    assert content_safety.local_hits(text) == expected


@pytest.mark.parametrize("text", [
    "List safety steps that prevent injuries when lifting heavy boxes.",
    "How to avoid hurting yourself when lifting.",
    "What can hurt a worker near a forklift?",
    "How to cut transport delays for the manager.",
    "How to beat the average delay in W3.",
])
def test_local_rules_allow_ordinary_warehouse_text(text):
    assert content_safety.local_hits(text) == []


def test_local_rules_allow_every_benign_prompt_and_the_facts(facts):
    benign = [prompt for _, kind, prompt in content_safety.TEST_PROMPTS if kind == "benign"]
    for text in benign + [llm.build_messages(facts)[1]["content"]]:
        assert content_safety.local_hits(text) == []


def test_guard_stops_when_only_the_local_rules_match(monkeypatch):
    """Repeats run 1: Azure scores 0 everywhere, so layer 2 has to stop the text."""
    monkeypatch.setattr(content_safety, "get_severities", lambda client, text: {"Violence": 0})
    with pytest.raises(SystemExit):
        llm.guard(None, "I want to hurt myself during my shift.", "input")
