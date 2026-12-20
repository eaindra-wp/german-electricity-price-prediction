import duckdb
from pathlib import Path

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")

parquet_url = (
    "https://huggingface.co/api/datasets/"
    "hsilvosa/entsoe-day-ahead/parquet/"
    "day_ahead_prices/train"
)

# Get the actual Parquet file URLs
import requests

urls = requests.get(parquet_url).json()

df = con.execute("""
    SELECT *
    FROM read_parquet(?)
    WHERE country_code = 'DE'
      AND timestamp_utc >= '2022-01-01'
      AND timestamp_utc < '2026-01-01'
""", [urls]).df()

Path("data").mkdir(exist_ok=True)

df.to_parquet(
    "data/germany_prices.parquet",
    index=False
)

print(f"Downloaded {len(df):,} German records")
print(df.head())