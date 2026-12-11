"""Phase 3, task 3: data/processed/slots.parquet (T = 17,568 rows) with calendar and weather."""
from cbr.config import load_config
from cbr.data.slots import build_slots, load_weather

cfg = load_config()
ext, proc = cfg["paths"]["external"], cfg["paths"]["processed"]
tz = cfg["data"]["local_timezone"]
w = load_weather([ext / "weather_2024_hourly_utc.csv"], tz)
y = cfg["data"]["year"]
slots = build_slots(f"{y}-01-01", f"{y}-12-31", w, cfg["time"]["slot_minutes"])
assert len(slots) == 17568, len(slots)
assert not slots[["temp_c", "precip_mm", "wind_kmh"]].isna().any().any()
slots.to_parquet(proc / "slots.parquet", index=False)
print(len(slots), "slots;", int(slots["is_holiday"].sum() / 48), "holidays")
