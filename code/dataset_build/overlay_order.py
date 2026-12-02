"""Overlap order of the map sheets: more recent sheet set first, then overlay_id ascending; the first sheet wins."""
import csv
import build_paths as BP
INDEX = f"{BP.SOURCE_MAPS}/index.csv"
_Y = None


def year_of():
    global _Y
    if _Y is None:
        _Y = {r["overlay_id"]: int(r["sheet_set_year"]) for r in csv.DictReader(open(INDEX, encoding="utf-8-sig")) if r["sheet_set_year"].isdigit()}
    return _Y


def order_key(overlay_id):
    return (-year_of()[overlay_id], overlay_id)


def ordered(overlay_ids):
    return sorted(overlay_ids, key=order_key)


if __name__ == "__main__":
    Y = year_of(); o = ordered([k for k in Y if not k.startswith("2018_geopdf")]); print(len(o), o[:3], o[-3:])
