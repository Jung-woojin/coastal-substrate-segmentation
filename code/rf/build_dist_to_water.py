import os as _ros, sys as _rsys
_rcd = _ros.path.dirname(_ros.path.abspath(__file__))
while not _ros.path.exists(_ros.path.join(_rcd, "runcfg.py")) and _rcd != "/": _rcd = _ros.path.dirname(_rcd)
_rsys.path.insert(0, _rcd); import runcfg as _RC
import os, sys, json
sys.path.insert(0, _ros.path.dirname(_ros.path.abspath(__file__)))
import numpy as np
import water_common as C
from scipy.ndimage import distance_transform_cdt
SID=int(os.environ["SHARD_ID"]); SN=int(os.environ["SHARD_N"])
tiles=[t for i,t in enumerate(C.ALL_TILES) if i%SN==SID]
agg=dict(n=0, non_ignore=0, evaluated=0, stored_w=0, pred_w=0, agree=0, fp=0, fn=0,
         cheb_cdt_mismatch=0, cheb_cdt_compared=0)
for t in tiles:
    x=C.indices(t); raw=C.gt_raw(t)
    d=C.cheb_dist(x["water"])
    nodwin=C.window_any(x["nodata9"])
    np.savez_compressed(f"{C.R2}/dist_to_water/{t}.npz",
        d=d.astype(np.uint8), ndwi=x["ndwi"], ndvi=x["ndvi"],
        ndwi_valid=x["ndwi_valid"], ndvi_valid=x["ndvi_valid"],
        nodata9=x["nodata9"], water=x["water"], nodwin=nodwin)
    non_ign=raw!=255; ok=non_ign & x["ndwi_valid"]
    sw=raw==254; pw=x["water"]
    agg["n"]+=1; agg["non_ignore"]+=int(non_ign.sum()); agg["evaluated"]+=int(ok.sum())
    agg["stored_w"]+=int((ok&sw).sum()); agg["pred_w"]+=int((ok&pw).sum())
    agg["agree"]+=int((ok&(pw==sw)).sum())
    agg["fp"]+=int((ok&pw&~sw).sum()); agg["fn"]+=int((ok&~pw&sw).sum())
    if x["water"].any():
        cdt=distance_transform_cdt(~x["water"], metric="chessboard").astype(np.int64)
        cdt[cdt>C.DMAX]=255
        agg["cheb_cdt_compared"]+=int(cdt.size); agg["cheb_cdt_mismatch"]+=int((cdt!=d).sum())
    else:
        agg["cheb_cdt_compared"]+=int(d.size); agg["cheb_cdt_mismatch"]+=int((d!=255).sum())
json.dump(agg, open(f"{C.R2}/dist_to_water/_selftest_shard{SID:03d}.json","w"))
print(f"shard {SID}: {agg['n']} tiles", flush=True)
