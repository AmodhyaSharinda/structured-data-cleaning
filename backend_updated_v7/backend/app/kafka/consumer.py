from kafka import KafkaConsumer
import pandas as pd
import json
import time
import os
import re
from pathlib import Path

# NOTE:
# Use an absolute output path anchored to the backend project folder.
# This avoids "worked once" issues when the server is started from a
# different working directory (CWD) or restarted.
BACKEND_DIR = Path(__file__).resolve().parents[2]  # -> backend/

TOPIC = os.getenv("KAFKA_TOPIC", "raw-data-topic")
BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
BATCH_SIZE = int(os.getenv("KAFKA_BATCH_SIZE", "500"))

OUTPUT_DIR = Path(os.getenv("KAFKA_BATCH_DIR", str(BACKEND_DIR / "consumed_batches")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_BATCH_RE = re.compile(r"batch_(\d+)\.csv$")


def _next_batch_index() -> int:
    """Continue numbering batches across restarts (prevents overwriting batch_0.csv)."""
    indices = []
    for p in OUTPUT_DIR.glob("batch_*.csv"):
        m = _BATCH_RE.search(p.name)
        if m:
            try:
                indices.append(int(m.group(1)))
            except Exception:
                pass
    return (max(indices) + 1) if indices else 0

def run_consumer():
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        auto_offset_reset=os.getenv("KAFKA_AUTO_OFFSET_RESET", "earliest"),
        consumer_timeout_ms=1000,
        value_deserializer=lambda x: json.loads(x.decode('utf-8'))
    )
    print("Kafka consumer started...")

    batch = []
    file_count = _next_batch_index()

    while True:
        for msg in consumer:
            batch.append(msg.value)

            if len(batch) >= BATCH_SIZE:
                df_batch = pd.DataFrame(batch)
                batch_file = OUTPUT_DIR / f"batch_{file_count}.csv"
                # Atomic write to avoid partially read files
                tmp = OUTPUT_DIR / f".batch_{file_count}.csv.tmp"
                df_batch.to_csv(tmp, index=False)
                tmp.replace(batch_file)
                print(f"Saved batch {file_count} with {len(df_batch)} rows to {batch_file}")
                batch.clear()
                file_count += 1

        # If there are remaining messages less than BATCH_SIZE
        if batch:
            df_batch = pd.DataFrame(batch)
            batch_file = OUTPUT_DIR / f"batch_{file_count}.csv"
            tmp = OUTPUT_DIR / f".batch_{file_count}.csv.tmp"
            df_batch.to_csv(tmp, index=False)
            tmp.replace(batch_file)
            print(f"Saved final batch {file_count} with {len(df_batch)} rows to {batch_file}")
            batch.clear()
            file_count += 1

        time.sleep(2)  # Poll interval

if __name__ == "__main__":
    run_consumer()