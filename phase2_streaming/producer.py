import asyncio
import csv
import glob
import json
import os
import signal
import sys
from dotenv import load_dotenv
from azure.eventhub import EventData
from azure.eventhub.aio import EventHubProducerClient
from azure.eventhub.exceptions import EventHubError
from event_mapping import to_event

PER_SECOND = 10
MAX_TRIES = 3

async def send_with_retry(producer, events):
    for attempt in range(1, MAX_TRIES + 1):
        try:
            await producer.send_batch(events)
            return True
        except EventHubError as err:
            print(f"Send failed (try {attempt}/{MAX_TRIES}): {err}")
            await asyncio.sleep(2 ** attempt)
    return False

async def main(total):
    load_dotenv()
    with open(glob.glob("data/*.csv")[0]) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["Timestamp"])[:total]

    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGINT, stop.set)

    producer = EventHubProducerClient.from_connection_string(
        os.environ["EVENTHUB_CONN_STR"], eventhub_name=os.environ["EVENTHUB_NAME"])
    sent = failed = 0
    print(f"Replaying {len(rows)} Kaggle rows; event_timestamp is the replay time")
    async with producer:
        for start in range(0, len(rows), PER_SECOND):
            if stop.is_set():
                print("Ctrl+C received, stopping cleanly")
                break
            pause = asyncio.create_task(asyncio.sleep(1))
            events = []
            for i, row in enumerate(rows[start:start + PER_SECOND], start + 1):
                event = EventData(json.dumps(to_event(row, i)))
                event.properties = {"origin": "replayed", "source_timestamp": row["Timestamp"]}
                events.append(event)
            if await send_with_retry(producer, events):
                sent += len(events)
            else:
                failed += len(events)
            print(f"sent={sent} failed={failed}")
            await pause
    print(f"Finished. sent={sent} failed={failed}")

if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 600))
