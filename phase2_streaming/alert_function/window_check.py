import json

THRESHOLD = 0.75   # coursework threshold, not a real operational policy

def check_windows(text):
    """Turn newline-delimited JSON into results, one per 10-second window."""
    results = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            w = json.loads(line)
            risk = float(w["AvgMetricValue"])
        except (ValueError, KeyError, TypeError) as err:
            results.append({"status": "INVALID", "error": repr(err)})
            continue
        results.append({
            "status": "ALERT" if risk > THRESHOLD else "OK",
            "warehouse": w.get("category"),
            "window_end": w.get("window_end"),
            "avg_risk": round(risk, 4),
            "threshold": THRESHOLD,
        })
    return results

if __name__ == "__main__":
    sample = '{"category":"W3","window_end":"t1","AvgMetricValue":0.6967}\n'
    sample += '{"category":"TEST","window_end":"t2","AvgMetricValue":0.9}\n'
    sample += 'not json'
    for r in check_windows(sample):
        print(r)
