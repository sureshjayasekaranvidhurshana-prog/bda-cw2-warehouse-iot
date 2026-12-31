"""Phase 3.1 - load Gold documents into Azure Cosmos DB and measure Request Units.

Input : data/gold_export.csv, exported from the Phase 1 Gold Delta table
        (one row per warehouse + product, 300 rows expected).
Target: database "globalmart", container "products", partition key /product_id.
Run   : python phase3_serving/cosmos_load_benchmark.py
"""
import asyncio
import csv
import os
import statistics
import sys
import time
from collections import Counter

from azure.cosmos.aio import CosmosClient
from azure.cosmos.exceptions import CosmosHttpResponseError
from dotenv import load_dotenv

GOLD_CSV = "data/gold_export.csv"
MAX_DOCS = 1000        # limit set by the coursework brief
PARALLEL_UPSERTS = 20  # how many upserts may be in flight at once
REPEATS = 5            # each read is measured this many times


def build_documents(path):
    """Turn each Gold row into one Cosmos DB document."""
    docs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rate = float(row["at_risk_rate"])
            docs.append({
                # A product can be in several warehouses, so id needs both parts.
                "id": f'{row["category"]}_{row["product_id"]}',
                "product_id": row["product_id"],
                "category": row["category"],                             # warehouse
                "primary_metric": float(row["avg_stock_level_units"]),       # units
                "secondary_metric": float(row["avg_fulfillment_time_sec"]),  # seconds
                # DERIVED: 1 when at least half of the source records were at risk.
                "target_label": 1 if rate >= 0.5 else 0,
                "at_risk_rate": rate,
                "record_count": int(row["record_count"]),
            })
    return docs[:MAX_DOCS]


def print_key_analysis(docs):
    """Compare /product_id and /category as partition keys, using the real data."""
    print("\n--- Partition key check ---")
    for key in ("product_id", "category"):
        counts = Counter(d[key] for d in docs)
        largest = max(counts.values())
        average = len(docs) / len(counts)
        print(f"/{key:<11} distinct={len(counts):<4} largest={largest:<4} "
              f"average={average:<7.1f} skew={largest / average:.2f} "
              f"largest share={largest / len(docs):.1%}")


async def bulk_upsert(container, docs):
    """Upsert all documents concurrently and add up the RU charge."""
    limit = asyncio.Semaphore(PARALLEL_UPSERTS)
    charges, failures = [], []

    async def upsert_one(doc):
        async with limit:
            try:
                result = await container.upsert_item(doc)
                headers = result.get_response_headers()
                charges.append(float(headers["x-ms-request-charge"]))
            except CosmosHttpResponseError as err:
                failures.append((doc["id"], err.status_code))

    start = time.perf_counter()
    await asyncio.gather(*(upsert_one(d) for d in docs))
    seconds = time.perf_counter() - start

    print("\n--- Bulk upsert ---")
    print(f"upserted={len(charges)} failed={len(failures)} time={seconds:.2f}s")
    if charges:
        print(f"total RU={sum(charges):.2f} average RU per document="
              f"{statistics.mean(charges):.2f}")
    if failures:
        print("first failures:", failures[:5])
        sys.exit("Stopping: fix the failed upserts before benchmarking.")


async def run_query(container, sql, parameters, partition_key=None):
    """Run one query. Returns (RU added up over every page, rows returned)."""
    charges = []

    def on_page(headers, _):
        charges.append(float(headers["x-ms-request-charge"]))

    options = {"response_hook": on_page}
    if partition_key is not None:
        options["partition_key"] = partition_key
    # With no partition_key, the async SDK queries every partition.
    rows = [r async for r in container.query_items(
        query=sql, parameters=parameters, **options)]
    return sum(charges), len(rows)


async def benchmark(container, docs):
    sample = docs[0]
    times = sorted(d["secondary_metric"] for d in docs)
    threshold = times[int(len(times) * 0.9)]  # roughly the slowest 10%

    async def point_read():
        item = await container.read_item(sample["id"], partition_key=sample["product_id"])
        return float(item.get_response_headers()["x-ms-request-charge"]), 1

    async def single_partition():
        return await run_query(
            container,
            "SELECT c.id, c.category, c.primary_metric FROM c WHERE c.product_id = @p",
            [{"name": "@p", "value": sample["product_id"]}],
            partition_key=sample["product_id"])

    async def cross_partition():
        return await run_query(
            container,
            "SELECT c.id, c.product_id, c.secondary_metric FROM c "
            "WHERE c.secondary_metric >= @t",
            [{"name": "@t", "value": threshold}])

    tests = [("(a) point read", point_read),
             ("(b) projected single-partition query", single_partition),
             ("(c) cross-partition query", cross_partition)]

    print(f"\n--- RU benchmark ({REPEATS} runs each) ---")
    print(f"document={sample['id']}  slow-order threshold={threshold} seconds")
    print(f"{'operation':<38}{'mean RU':>9}{'min':>8}{'max':>8}{'rows':>6}{'median ms':>11}")
    for name, operation in tests:
        await operation()  # warm-up, not counted
        charges, millis, rows = [], [], 0
        for _ in range(REPEATS):
            start = time.perf_counter()
            charge, rows = await operation()
            millis.append((time.perf_counter() - start) * 1000)
            charges.append(charge)
        print(f"{name:<38}{statistics.mean(charges):>9.2f}{min(charges):>8.2f}"
              f"{max(charges):>8.2f}{rows:>6}{statistics.median(millis):>11.1f}")


async def main():
    load_dotenv()
    endpoint, key = os.getenv("COSMOS_ENDPOINT"), os.getenv("COSMOS_KEY")
    if not endpoint or not key:
        sys.exit("COSMOS_ENDPOINT or COSMOS_KEY is missing from .env")
    if not os.path.exists(GOLD_CSV):
        sys.exit(f"{GOLD_CSV} not found. Run this from the BDA CW folder.")

    docs = build_documents(GOLD_CSV)
    if not docs:
        sys.exit(f"{GOLD_CSV} has no rows.")
    print(f"documents={len(docs)} "
          f"derived target_label counts={dict(Counter(d['target_label'] for d in docs))}")
    print_key_analysis(docs)

    async with CosmosClient(endpoint, credential=key) as client:
        container = client.get_database_client("globalmart").get_container_client("products")
        await bulk_upsert(container, docs)
        await benchmark(container, docs)


if __name__ == "__main__":
    asyncio.run(main())
