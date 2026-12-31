"""Phase 4.2 - summarise 10 warehouse records with an LLM, using only supplied facts.

Input : data/silver_export.csv (Silver rows derived from the original Kaggle records)
Run   : python phase4_mlops/llm_inference.py P172
.env  : LLM_ENDPOINT, LLM_API_KEY, LLM_MODEL (any OpenAI-compatible endpoint)
        CONTENT_SAFETY_ENDPOINT, CONTENT_SAFETY_KEY (the guardrail)
"""
import json
import os
import re
import sys

import pandas as pd
from dotenv import load_dotenv
from jsonschema import Draft202012Validator

import content_safety

SILVER_CSV = "data/silver_export.csv"
OUTPUT_JSON = "phase4_mlops/llm_output_sample.json"
RECORDS = 10
ATTEMPTS = 3

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["key_findings", "evidence_fields", "recommended_action"],
    "properties": {
        "key_findings": {"type": "array", "minItems": 1, "maxItems": 5,
                         "items": {"type": "string", "minLength": 15}},
        "evidence_fields": {"type": "array", "minItems": 1, "uniqueItems": True,
                            "items": {"type": "string"}},
        "recommended_action": {"type": "string", "minLength": 15},
    },
}

# The data has no safe limits, product quality or customer fields, so these claims have no evidence.
UNSUPPORTED = re.compile(
    r"\b(acceptable|optimal|ideal|desired|normal|safe|fresh\w*|spoil\w*|quality|customers?)\b",
    re.IGNORECASE)

SYSTEM_PROMPT = """You write short summaries of warehouse records for an operations manager.
Use only the facts you are given. Follow these rules:
- Copy numbers exactly as given. Do not calculate new ones.
- Do not invent sensor measurements, causes, customer reviews or quotations.
- Do not say whether a value is acceptable, normal or good, because no limits are given.
- The records are historical, so do not describe them as live.
- Do not repeat the list of facts."""

INSTRUCTIONS = """Now write the summary as one JSON object with exactly these three keys and no others:
"key_findings": a list of 2 to 4 short sentences about the facts
"evidence_fields": a list of the fact names you used, chosen only from: {names}
"recommended_action": one sentence saying what the manager should check"""


def build_facts(df, product_id):
    """Turn the newest 10 records of one product into plain, checkable facts."""
    rows = df[df["product_id"] == product_id].sort_values("event_timestamp").tail(RECORDS)
    if len(rows) < RECORDS:
        raise ValueError(f"{product_id} has only {len(rows)} records, {RECORDS} are needed")
    at_risk = int(rows["target_label"].sum())
    return {
        "product_id": product_id,
        "record_count": len(rows),
        "warehouses": sorted(rows["category"].unique().tolist()),
        "first_reading": str(rows["event_timestamp"].iloc[0]),
        "last_reading": str(rows["event_timestamp"].iloc[-1]),
        "average_stock_units": round(float(rows["primary_metric"].mean()), 1),
        "lowest_stock_units": round(float(rows["primary_metric"].min()), 1),
        "average_capacity_units": round(float(rows["stock_capacity"].mean()), 1),
        "average_temperature_c": round(float(rows["temperature_c"].mean()), 1),
        "average_transport_delay_sec": round(float(rows["transport_delay_sec"].mean()), 1),
        "longest_transport_delay_sec": round(float(rows["transport_delay_sec"].max()), 1),
        "at_risk_records": at_risk,
        "stable_records": len(rows) - at_risk,
        "record_summaries": rows["summary_context"].tolist(),
    }


def build_messages(facts):
    """Write the facts as plain lines. Sent as JSON, a small model copies them into its answer."""
    lines = []
    for name, value in facts.items():
        if name == "record_summaries":
            lines += [f"record {i}: {text}" for i, text in enumerate(value, 1)]
        else:
            lines.append(f"{name}: {', '.join(value) if isinstance(value, list) else value}")
    names = ", ".join(facts)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "FACTS\n" + "\n".join(lines) + "\n\n"
                                        + INSTRUCTIONS.format(names=names)}]


def numbers_in(text):
    """Find standalone numbers. The digits inside IDs such as W1 or P172 are skipped."""
    return re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)", text)


def find_problems(answer, facts):
    """Check the structure, then the grounding. An empty list means the answer passed."""
    problems = [error.message for error in Draft202012Validator(SCHEMA).iter_errors(answer)]
    if problems:
        return problems
    for name in answer["evidence_fields"]:
        if name not in facts:
            problems.append(f"evidence field '{name}' was not supplied")
    text = " ".join(answer["key_findings"] + [answer["recommended_action"]])
    supplied = {float(n) for n in numbers_in(json.dumps(facts))}
    for number in numbers_in(text):
        if float(number) not in supplied:
            problems.append(f"number {number} is not in the supplied facts")
    if re.search(r'["\u201c\u201d]', text):
        problems.append("quotations are not allowed")
    for word in sorted({match.lower() for match in UNSUPPORTED.findall(text)}):
        problems.append(f"'{word}' is a judgement or topic the facts do not support")
    return problems


def extract_json(text):
    """Return the first JSON object in the reply, ignoring code fences or text around it."""
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            return decoder.raw_decode(text, start)[0]
        except json.JSONDecodeError:
            continue
    return None


def ask_model(client, model, messages, formats):
    """Ask with the first JSON setting in the list. Settings the model refuses are removed."""
    from openai import BadRequestError, UnprocessableEntityError
    while True:
        request = {"model": model, "messages": messages, "temperature": 0, "max_tokens": 800}
        if formats:
            request["response_format"] = formats[0]
        try:
            choice = client.chat.completions.create(**request).choices[0]
            break
        except (BadRequestError, UnprocessableEntityError) as err:
            if not formats:
                raise  # refused even without a JSON setting, so the cause is something else
            print(f"{formats[0]['type']} not supported by this model ({err.status_code}), trying the next setting")
            formats.pop(0)
    if choice.finish_reason != "stop":
        print(f"note: the reply ended early ({choice.finish_reason})")
    return choice.message.content or ""


def summarise(client, model, facts):
    """Ask for a summary. If a check fails, send the problems back and try again."""
    messages = build_messages(facts)
    formats = [{"type": "json_schema",
                "json_schema": {"name": "summary", "strict": True, "schema": SCHEMA}},
               {"type": "json_object"}]
    for attempt in range(1, ATTEMPTS + 1):
        raw = ask_model(client, model, messages, formats)
        answer = extract_json(raw)
        problems = (["the reply had no complete JSON object"] if answer is None
                    else find_problems(answer, facts))
        if not problems:
            return answer, attempt
        print(f"attempt {attempt} rejected: {problems}\n--- model reply ---\n{raw}\n---")
        # The rejected reply is not sent back, because a small model tends to repeat it.
        messages = build_messages(facts)
        messages[1]["content"] += f"\nYour last answer was rejected. Avoid these problems: {problems}"
    sys.exit("No answer passed the checks, so nothing was saved.")


def guard(safety_client, text, label):
    """Stop the run if either guardrail layer finds harmful text."""
    _, azure, local = content_safety.check(safety_client, text)
    if azure or local:
        sys.exit(f"{label} blocked. Azure Content Safety: {azure}, local rules: {local}")
    print(f"{label}: allowed by Content Safety and the local rules")


def main():
    load_dotenv()
    product_id = sys.argv[1] if len(sys.argv) > 1 else "P172"
    endpoint, key, model = (os.getenv(n) for n in ("LLM_ENDPOINT", "LLM_API_KEY", "LLM_MODEL"))
    if not (endpoint and key and model):
        sys.exit("LLM_ENDPOINT, LLM_API_KEY or LLM_MODEL is missing from .env")
    safety_client = content_safety.make_client()
    if safety_client is None:
        sys.exit("CONTENT_SAFETY_ENDPOINT or CONTENT_SAFETY_KEY is missing from .env")

    try:
        facts = build_facts(pd.read_csv(SILVER_CSV), product_id)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(str(err))
    guard(safety_client, build_messages(facts)[1]["content"], "input")

    from openai import OpenAI
    answer, attempt = summarise(OpenAI(base_url=endpoint, api_key=key), model, facts)
    guard(safety_client, json.dumps(answer), "output")

    result = {"model": model, "attempts": attempt, "facts_sent": facts, "answer": answer}
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(answer, indent=2))
    print(f"schema and grounding checks passed. Saved {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
