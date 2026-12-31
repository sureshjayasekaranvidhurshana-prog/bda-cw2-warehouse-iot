import csv
import glob
from datetime import datetime, timezone

def risk_ratio(stock, capacity):
    if capacity <= 0:
        return 1.0                      # no usable capacity: treat as highest risk
    return round(min(1.0, max(0.0, 1 - stock / capacity)), 4)

def choose_type(row, risk):
    if risk > 0.75:
        return "alert"
    if float(row["Order_Fulfillment_Time_sec"]) > 300:
        return "pack"
    if float(row["Order_Quantity"]) >= 10:
        return "pick"
    return "rfid_scan"

def to_event(row, number):
    risk = risk_ratio(float(row["Current_Stock_Level"]), float(row["Stock_Capacity"]))
    return {
        "event_id": f"evt-{number:06d}",
        "product_id": row["Product_ID"],
        "category": row["Warehouse_ID"],
        "event_type": choose_type(row, risk),
        "metric_value": risk,
        "latency_ms": int(float(row["Transport_Delay_sec"]) * 1000),
        "event_timestamp": datetime.now(timezone.utc).isoformat(),
    }

if __name__ == "__main__":
    with open(glob.glob("data/*.csv")[0]) as f:
        rows = list(csv.DictReader(f))
    print("Rows in file:", len(rows))
    for n in (1, 2, 200):
        print(to_event(rows[n - 1], n))
