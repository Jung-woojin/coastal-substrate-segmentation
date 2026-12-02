"""Kept cells of scenario C to the tile grid table (usage: t3_tiles_final.py <t2_cells_final.csv> <out.csv>)."""
import csv, sys
src, out = sys.argv[1], sys.argv[2]; rows = []
for r in csv.DictReader(open(src, encoding="utf-8")):
    if r["C_status"] != "kept": continue
    rr, cc = int(r["tile_id"][6:11]), int(r["tile_id"][13:18])
    rows.append(dict(tile_id=r["tile_id"], row=rr, col=cc, ulx=f"{255210.0 + 2560.0 * cc}", uly=f"{4194740.0 - 2560.0 * rr}", region=r["C_region"],
                     sat_nodata=r["C_sat_nodata"], gt_ignore=r["C_gt_ignore"], dominant=r["C_dominant"]))
rows.sort(key=lambda x: x["tile_id"])
with open(out, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows))
