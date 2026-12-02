"""Rename the station columns of the scene table to station_name_en and station_code (usage: r12b_station_names.py <in.csv> <station_names.csv> <out.csv>)."""
import csv, io, sys
src, names, out = sys.argv[1:4]
NM = {r["station_code"]: r["station_name_en"] for r in csv.DictReader(open(names, encoding="utf-8-sig"))}
rd = csv.reader(open(src, encoding="utf-8", newline="")); h = next(rd); rows = list(rd)
it, ist = h.index("tide_station"), h.index("station")
h = [{"tide_station": "station_name_en", "station": "station_code"}.get(c, c) for c in h]
for r in rows: r[it] = NM[r[ist]] if r[ist] in NM else "none"
buf = io.StringIO(); w = csv.writer(buf, lineterminator="\r\n"); w.writerow(h); w.writerows(rows)
open(out, "w", encoding="utf-8", newline="").write(buf.getvalue())
