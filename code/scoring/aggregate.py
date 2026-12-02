# -*- coding: utf-8 -*-
"""LORO and comparison-split tables with bootstrap intervals from the per-run matrices of derive.py."""
import os, sys, csv, json, math, time, statistics
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
CW = C.CW
T0 = time.time(); OUTD = C.OUT_ROOT; TB = f"{OUTD}/tables"; os.makedirs(TB, exist_ok=True)
B = 10000; S10 = C.S10; FOLDS = C.FOLDS4
NM, SUB, DBN6 = C.NM, C.SUB, ["1", "2", "3-5", "6-10", "11-64", ">64"]
LV = {"a": "(a) tile", "b": "(b) 4x4 block"}
UPP = [f"r50_upp_imagenet_{CW}", f"r50_upp_ssl4eo_{CW}", f"r50_upp_random_{CW}"]; IM_, SS_, RN_ = UPP
DL3 = [f"r50_dlv3p_imagenet_{CW}", f"r50_dlv3p_ssl4eo_{CW}", f"r50_dlv3p_random_{CW}"]; CNX2 = [f"cnxt_dlv3p_imagenet_{CW}", f"cnxt_dlv3p_random_{CW}"]; SEG2 = [f"segf_b2_imagenet_{CW}", f"segf_b2_random_{CW}"]
MODEL10 = UPP + DL3 + CNX2 + SEG2
RFF, RFS = "rf_pixel", "rf_substrate_only"; RFX = ["rf_tuned", "rf_context"]; RFC = "rf_context"
NOTES = []; ALIAS = {}
def note(s): NOTES.append(s); print("[note]", s, flush=True)
def ms(v, n=2):
    v = [float(x) for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v: return ""
    return f"{statistics.fmean(v):.{n}f} ± {statistics.stdev(v):.{n}f}" if len(v) > 1 else f"{v[0]:.{n}f}"
def wcsv(name, rows): C.wcsv(f"{TB}/{name}", rows)
def GRP(c):
    if c in UPP: return "UNet++ R50"
    if c in DL3: return "DeepLabv3+ R50"
    if c in CNX2: return "DeepLabv3+ ConvNeXt-T"
    if c in SEG2: return "SegFormer MiT-B2"
    if c == "rf_tuned": return "RF (tuned)"
    if c.startswith("rf"): return "RF"
    return ""
def SRC(c): return "substrate-conditioned matrix of the stored RF prediction (argmax of fp16 probabilities)" if c == RFS else ("RF test outputs" if c.startswith("rf") else "final inference of the trainer (fp32)")
load_split = C.load_split
# tile index (fold order, by name within a fold)
TBF = {f: sorted(load_split(f)["tiles"]["test"]) for f in FOLDS}
TILES = [t for f in FOLDS for t in TBF[f]]; NT = len(TILES); REG = np.array([i for i, f in enumerate(FOLDS) for _ in TBF[f]]); MT = C.manifest_tiles(); assert NT == len(MT) and set(TILES) == set(MT)
TIDX = {t: i for i, t in enumerate(TILES)}
KEYS = ("cm_raw", "oracle", "cm_raw_db", "comm_raw")
class _Z(dict):
    files = property(lambda self: list(self.keys()))
def load_run(rid):
    p = f"{C.DER}/{rid}.npz"
    if not os.path.exists(p): return None
    with np.load(p) as z: return _Z({k: z[k] for k in z.files})
def load_cfg(cfg):
    """dict(key -> (10, NT, ...)), hard{(s, f)}, strata (10, 3, 6, 4); None unless all 10 seeds x 4 folds exist."""
    real = []
    for s in S10:
        zs = {f: load_run(f"{f}__{cfg}__seed{s}") for f in FOLDS}
        if all(z is not None for z in zs.values()): real.append((s, zs))
    if len(real) < 10: return None
    seeds = real
    D = {}; HARD = {}; STR = np.zeros((10, 3, 6, 4), np.int64); has5 = "cm_raw" in seeds[0][1][FOLDS[0]].files
    for si, (s, zs) in enumerate(seeds):
        for f in FOLDS:
            z = zs[f]; tl = [str(t) for t in z["tiles"]]; assert tl == TBF[f], (cfg, f); ix = [TIDX[t] for t in tl]
            for k in KEYS:
                if k not in z.files:
                    if k == "oracle": raise RuntimeError(f"no oracle matrix {cfg}")
                    if not has5 and k == "cm_raw":                            # rf_substrate_only: stored tile_cm (only the target-substrate rows are meaningful)
                        a = z["cm_art"]
                    else: continue
                else: a = z[k]
                if k not in D: D[k] = np.zeros((10, NT) + a.shape[1:], np.int64)
                D[k][si, ix] = a
            if has5: HARD[(si, f)] = z["hard"]; STR[si] += z["strata"]
            if has5 and not bool(z["raw_eq"]): raise RuntimeError(f"recounted matrix differs from the stored one {cfg} {f} {s}")
    return dict(D=D, HARD=HARD, STR=STR, has5=has5, n_real=len(real))
CFGS = MODEL10 + [RFF, RFS] + RFX
DATA = {}
for c in CFGS:
    r = load_cfg(c)
    if r is not None: DATA[c] = r
MISSING = [c for c in CFGS if c not in DATA]
if MISSING: raise RuntimeError(f"incomplete configurations: {MISSING}")
SENS = [("S1 Scratch, encoder learning rate x5", f"s1_r50_upp_random_enclr_x5_{CW}", RN_), ("S2 ImageNet, encoder learning rate x0.1", f"s2_r50_upp_imagenet_enclr_x0.1_{CW}", IM_),
        ("S3 SSL4EO, encoder learning rate x0.1", f"s3_r50_upp_ssl4eo_enclr_x0.1_{CW}", SS_), ("S4 SSL4EO, reflectance input", f"s4_r50_upp_ssl4eo_reflectance_{CW}", SS_)]
for _, c, _ in SENS:                                                          # sensitivity settings: only with all 10 seeds x 4 folds
    r = load_cfg(c)
    if r is not None: DATA[c] = r
    else: note(f"sensitivity {c}: incomplete, left out")
SCFG = [c for _, c, _ in SENS if c in DATA]
AVG = list(MODEL10)
print(f"read {len(DATA)} configurations {time.time() - T0:.0f}s", flush=True)
def met5(M):
    M = M.astype(float); tp = np.diag(M); col = M.sum(0); row = M.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(row + col - tp > 0, tp / (row + col - tp), np.nan); pr = np.where(col > 0, tp / col, np.nan); rc = np.where(row > 0, tp / row, np.nan)
    sup = row[1:5]
    return dict(sub_miou=100 * np.nanmean(iou[1:5]), miou5=100 * np.nanmean(iou), sub_fwiou=100 * np.nansum(iou[1:5] * sup / sup.sum()),
                **{f"iou_{NM[c]}": 100 * iou[c] for c in range(5)}, **{f"prec_{NM[c]}": 100 * pr[c] for c in range(5)}, **{f"rec_{NM[c]}": 100 * rc[c] for c in range(5)},
                omission=M[1:5, 0].sum(), commission=M[0, 1:5].sum(), confusion=M[1:5, 1:5].sum() - np.trace(M[1:5, 1:5]), gt_sub=sup.sum(), gt_bg=row[0], pred_sub=M[:, 1:5].sum())
def to45(cm5_or_o, kind):
    """4 x 5 matrix over the target substrate rows: 'op' = rows 1-4 of the 5 x 5 matrix (operating condition), 'or' = the 4 x 4 oracle matrix with an empty background column."""
    if kind == "op": return cm5_or_o.reshape(cm5_or_o.shape[:-1] + (5, 5))[..., 1:5, :].reshape(cm5_or_o.shape[:-1] + (20,))
    o = cm5_or_o.reshape(cm5_or_o.shape[:-1] + (4, 4)); z = np.zeros(o.shape[:-1] + (5,), o.dtype); z[..., 1:] = o; return z.reshape(cm5_or_o.shape[:-1] + (20,))
def met45(M):
    M = np.asarray(M, float).reshape(4, 5); o = {}
    for k in range(4):
        tp = M[k, k + 1]; row = M[k].sum(); col = M[:, k + 1].sum()
        o[f"rec_{SUB[k]}"] = 100 * tp / row if row else np.nan; o[f"iou_{SUB[k]}"] = 100 * tp / (row + col - tp) if (row + col - tp) else np.nan
    o["macro_recall"] = float(np.nanmean([o[f"rec_{c}"] for c in SUB])); o["macro_iou"] = float(np.nanmean([o[f"iou_{c}"] for c in SUB])); return o
def b_miou(M):
    M = M.reshape(-1, 5, 5); tp = np.diagonal(M, axis1=1, axis2=2); den = M.sum(1) + M.sum(2) - tp
    with np.errstate(invalid="ignore", divide="ignore"): return 100 * np.nanmean(np.where(den > 0, tp / den, np.nan)[:, 1:5], axis=1)
def b_miou5(M):
    M = M.reshape(-1, 5, 5); tp = np.diagonal(M, axis1=1, axis2=2); den = M.sum(1) + M.sum(2) - tp
    with np.errstate(invalid="ignore", divide="ignore"): return 100 * np.nanmean(np.where(den > 0, tp / den, np.nan), axis=1)
def b_budget(M):
    M = M.reshape(-1, 5, 5); return 100 * (M[:, 1:5, 0].sum(1) + M[:, 0, 1:5].sum(1)) / M[:, 1:5, :].sum((1, 2))
def b_macro45(M):
    M = M.reshape(-1, 4, 5); tp = np.stack([M[:, k, k + 1] for k in range(4)], 1); den = M.sum(2) + np.stack([M[:, :, k + 1].sum(1) for k in range(4)], 1) - tp
    with np.errstate(invalid="ignore", divide="ignore"): return 100 * np.nanmean(np.where(den > 0, tp / den, np.nan), axis=1)
def rc_(t): return int(t[6:11]), int(t[13:18])
def pval(d): return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
def holm(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); adj = [0.0] * m; prev = 0.0
    for r, i in enumerate(order): a = min(1.0, max(prev, (m - r) * ps[i])); adj[i] = a; prev = a
    return adj
VALID = (sum(DATA[c]["D"]["cm_raw"][0] for c in DATA if c != RFS).sum(1) > 0)
WC = {}
def weights(level):
    if level in WC: return WC[level]
    rng = np.random.default_rng(0); Wt = np.zeros((B, NT)); nunits = []
    for ri in range(len(FOLDS)):
        tl = [i for i in range(NT) if REG[i] == ri and VALID[i]]
        if level == "a": units = [[i] for i in tl]
        else:
            k = 4 if level == "b" else 8; g = {}
            for i in tl: g.setdefault((rc_(TILES[i])[0] // k, rc_(TILES[i])[1] // k), []).append(i)
            units = [g[u] for u in sorted(g)]
        n = len(units); nunits.append(n); ui = rng.integers(0, n, size=(B, n))
        cnt = np.bincount((np.repeat(np.arange(B), n) * n + ui.ravel()), minlength=B * n).reshape(B, n).astype(float)
        U = np.zeros((n, NT))
        for u, mem in enumerate(units): U[u, mem] = 1
        Wt += cnt @ U
    si = rng.integers(0, 10, size=(B, 10)); Ws = np.bincount(np.repeat(np.arange(B), 10) * 10 + si.ravel(), minlength=B * 10).reshape(B, 10).astype(float)
    WC[level] = (Wt, Ws, nunits); return WC[level]
def arm(arr, fn, level, region=None):
    Wt, Ws, _ = weights(level); W = Wt if region is None else Wt * (REG == region)[None, :]
    if arr.ndim == 2: return fn(W @ arr.astype(float))
    V = np.stack([fn(W @ arr[s].astype(float)) for s in range(arr.shape[0])], 1); return (Ws * V).sum(1) / arr.shape[0]
def seedpt(arr, fn, region=None):
    m = np.ones(NT, bool) if region is None else (REG == region)
    if arr.ndim == 2: return [float(fn(arr[m].sum(0)[None].astype(float))[0])] * 10
    return [float(fn(arr[s][m].sum(0)[None].astype(float))[0]) for s in range(arr.shape[0])]
# LORO tables (model output scored as is)
KEY = "cm_raw"; RUNINFO = {}
t1 = time.time()
def CM(c): return DATA[c]["D"][KEY]
def contrast(name, family, plus, minus, fn=b_miou, kind="cm", region=None, extra=None, tost=None):
    getarr = lambda c: (CM(c) if kind == "cm" else c) if isinstance(c, str) else c
    P = [getarr(c) for c in plus]; Mi = [getarr(c) for c in minus]
    pts = np.array([sum(x) for x in zip(*[seedpt(a, fn, region) for a in P])]) - np.array([sum(x) for x in zip(*[seedpt(a, fn, region) for a in Mi])])
    five = kind == "cm" and fn is b_miou and not any(c == RFS for c in list(plus) + list(minus) if isinstance(c, str))
    if five:
        pts5 = np.array([sum(x) for x in zip(*[seedpt(a, b_miou5, region) for a in P])]) - np.array([sum(x) for x in zip(*[seedpt(a, b_miou5, region) for a in Mi])])
    out = []
    for lv in LV:
        d = sum(arm(a, fn, lv, region) for a in P) - sum(arm(a, fn, lv, region) for a in Mi)
        lo, hi = np.percentile(d, [2.5, 97.5]); l9, h9 = np.percentile(d, [5, 95]); nu = weights(lv)[2]
        if five:
            d5 = sum(arm(a, b_miou5, lv, region) for a in P) - sum(arm(a, b_miou5, lv, region) for a in Mi)
            lo5, hi5 = np.percentile(d5, [2.5, 97.5]); l95, h95 = np.percentile(d5, [5, 95])
            x5 = dict(point_pp_5cls=float(pts5.mean()), seed_diff_sd_5cls=float(pts5.std(ddof=1)), n_positive_5cls=int((pts5 > 0).sum()), ci95_lo_5cls=float(lo5), ci95_hi_5cls=float(hi5), ci90_lo_5cls=float(l95), ci90_hi_5cls=float(h95))
        else: x5 = {k: "–" for k in ("point_pp_5cls", "seed_diff_sd_5cls", "n_positive_5cls", "ci95_lo_5cls", "ci95_hi_5cls", "ci90_lo_5cls", "ci90_hi_5cls")}
        out.append(dict(contrast=name, family=family, level=LV[lv], n_units=(nu[region] if region is not None else sum(nu)), units_by_region="|".join(map(str, nu)),
                        block_lt10_any=(any(x < 10 for x in nu) if region is None else nu[region] < 10) and lv != "a",
                        point_pp=float(pts.mean()), seed_diff_sd=float(pts.std(ddof=1)), n_positive=int((pts > 0).sum()), ci95_lo=float(lo), ci95_hi=float(hi), ci90_lo=float(l9), ci90_hi=float(h9),
                        p_boot=pval(d), **({"p_tost": float(max((d <= -tost).mean(), (d >= tost).mean()))} if tost else {}), **(extra or {}), **x5))
    return out, pts
# scores (pooled and per held-out region)
S61 = []; PER = {}
for c in [x for x in CFGS + SCFG if x in DATA]:
    cm = CM(c)
    for scope in ["pooled"] + FOLDS:
        m = np.ones(NT, bool) if scope == "pooled" else (REG == FOLDS.index(scope))
        rr = [met5(cm[s][m].sum(0).reshape(5, 5)) for s in range(10)]
        if c == RFS:
            for x in rr: x["miou5"] = float("nan"); x["iou_background"] = x["prec_background"] = x["rec_background"] = float("nan")
        PER[(c, scope)] = rr
        S61.append(dict(config=c, scope=scope, n=10, **{k: ("–" if (c == RFS and (k == "miou5" or k.endswith("_background"))) else ms([x[k] for x in rr])) for k in ("sub_miou", "miou5", "sub_fwiou") + tuple(f"{p}_{n}" for p in ("iou", "prec", "rec") for n in NM)},
                        per_seed_sub_miou="|".join(f"{x['sub_miou']:.4f}" for x in rr), per_seed_miou5="|".join(f"{x['miou5']:.4f}" for x in rr), n_eval_px=int(cm[0][m].sum()),
                        n_sub_px=int(cm[0][m].reshape(-1, 5, 5)[:, 1:5, :].sum()), group=GRP(c), source=SRC(c), alias=ALIAS.get(c, "")))
    fm = [[PER[(c, f)][s]["sub_miou"] for f in FOLDS] for s in range(10)]; fm5 = [[PER[(c, f)][s]["miou5"] for f in FOLDS] for s in range(10)]
    S61.append(dict(config=c, scope="fold_mean (simple mean of the four folds)", n=10, sub_miou=ms([np.mean(x) for x in fm]), miou5=("–" if c == RFS else ms([np.mean(x) for x in fm5])), group=GRP(c), source=SRC(c), alias=ALIAS.get(c, "")))
wcsv("loro_scores.csv", S61)
# contrasts between configurations
Cr = []
dIM, dSS, dRN = DL3
FAM = [("UNet++ initialisation (Holm)", [("UNet++ ImageNet − Scratch", [IM_], [RN_]), ("UNet++ SSL4EO − Scratch", [SS_], [RN_]), ("UNet++ SSL4EO − ImageNet", [SS_], [IM_])]),
       ("DeepLabv3+ R50 initialisation", [("DeepLabv3+ R50 ImageNet − Scratch", [dIM], [dRN]), ("DeepLabv3+ R50 SSL4EO − Scratch", [dSS], [dRN]), ("DeepLabv3+ R50 SSL4EO − ImageNet", [dSS], [dIM])]),
       ("other encoders initialisation", [("ConvNeXt-T ImageNet − Scratch", [CNX2[0]], [CNX2[1]]), ("SegFormer ImageNet − Scratch", [SEG2[0]], [SEG2[1]])]),
       ("architecture (ImageNet initialisation)", [("DeepLabv3+ R50 − UNet++", [dIM], [IM_]), ("ConvNeXt-T − R50 (DeepLabv3+)", [CNX2[0]], [dIM]), ("SegFormer − UNet++", [SEG2[0]], [IM_])]),
       ("model − context RF", [(f"{c} − {RFC}", [c], [RFC]) for c in MODEL10])]
for fam, L in FAM:
    for nm, p, m in L: Cr += contrast(nm, fam, p, m)[0]
for lv in LV.values():                                                    # Holm: the three UNet++ contrasts only, per level
    rr = [r for r in Cr if r["family"] == FAM[0][0] and r["level"] == lv]
    for r, a in zip(rr, holm([r["p_boot"] for r in rr])): r["p_holm"] = a
for r in Cr:
    r.setdefault("p_holm", ""); r["significant_tile_holm"] = (r["level"] == LV["a"] and r["p_holm"] < 0.05) if r["p_holm"] != "" else ""
wcsv("loro_contrasts.csv", Cr)
F7 = []                                                                   # sensitivity setting − its base configuration (same fold and seed)
for nm, c, base in SENS:
    if c in DATA: F7 += [dict(r, sensitivity_config=c, base_config=base) for r in contrast(f"{nm} − base ({base})", "sensitivity", [c], [base])[0]]
wcsv("loro_sensitivity.csv", F7)
# configuration x fold decomposition
DEC = []; RNG = []
def decomposition(cfgs, tag, key="sub_miou"):
    Y = np.array([[[PER[(c, f)][s][key] for s in range(10)] for f in FOLDS] for c in cfgs])
    if key != "sub_miou": tag = f"{tag} (5 classes)"
    gm = Y.mean(); mc = Y.mean((1, 2)); mf = Y.mean((0, 2)); mcf = Y.mean(2); nC, nF, nS = Y.shape
    ss = dict(config=nF * nS * ((mc - gm) ** 2).sum(), fold=nC * nS * ((mf - gm) ** 2).sum(), config_x_fold=nS * ((mcf - mc[:, None] - mf[None, :] + gm) ** 2).sum(), seed_residual=((Y - mcf[:, :, None]) ** 2).sum())
    tot = ((Y - gm) ** 2).sum()
    for k, v in ss.items(): DEC.append(dict(config_set=tag, n_configs=nC, component=k, sum_sq=float(v), share_pct=100 * float(v) / tot))
    for j, f in enumerate(FOLDS):
        RNG.append(dict(config_set=tag, kind="range between configurations within a fold (max−min of config means)", which=f, range_pp=float(mcf[:, j].max() - mcf[:, j].min()), max_config=cfgs[int(mcf[:, j].argmax())], min_config=cfgs[int(mcf[:, j].argmin())]))
    for i, c in enumerate(cfgs):
        RNG.append(dict(config_set=tag, kind="range between regions within a configuration (max−min of fold means)", which=c, range_pp=float(mcf[i].max() - mcf[i].min()), max_config=FOLDS[int(mcf[i].argmax())], min_config=FOLDS[int(mcf[i].argmin())]))
    pooled = np.array([statistics.fmean(x[key] for x in PER[(c, "pooled")]) for c in cfgs])
    RNG.append(dict(config_set=tag, kind="summary", which="mean range between regions / largest difference between configurations (pooled)", range_pp=float(np.mean([mcf[i].max() - mcf[i].min() for i in range(nC)])), max_config=f"pooled max−min between configurations = {pooled.max() - pooled.min():.4f}", min_config=""))
decomposition(UPP, "UNet++ 3"); decomposition(UPP, "UNet++ 3", "miou5"); decomposition(MODEL10, "models 10"); decomposition(MODEL10, "models 10", "miou5")
wcsv("loro_config_fold_decomposition.csv", DEC + RNG)
wcsv("loro_config_by_fold.csv", [dict(config=c, **{k: v for f in FOLDS for k, v in ((f, ms([x["sub_miou"] for x in PER[(c, f)]])), (f"{f}_5cls", ms([x["miou5"] for x in PER[(c, f)]])))},
                                      pooled=ms([x["sub_miou"] for x in PER[(c, "pooled")]]), pooled_5cls=ms([x["miou5"] for x in PER[(c, "pooled")]]),
                                      best_fold=FOLDS[int(np.argmax([statistics.fmean(x["sub_miou"] for x in PER[(c, f)]) for f in FOLDS]))],
                                      worst_fold=FOLDS[int(np.argmin([statistics.fmean(x["sub_miou"] for x in PER[(c, f)]) for f in FOLDS]))]) for c in AVG + [RFF] + RFX if c in DATA])
# error composition (omission, commission, confusion)
EB = []
for c in [x for x in AVG + [RFF] + RFX if x in DATA]:
    Ms = [CM(c)[s].sum(0).reshape(5, 5) for s in range(10)]; P = sum(Ms); m = met5(P); err = m["omission"] + m["commission"] + m["confusion"]
    EB.append(dict(config=c, group=GRP(c), error_px=int(err), omission_px=int(m["omission"]), commission_px=int(m["commission"]), confusion_px=int(m["confusion"]), gt_sub_px_x10=int(m["gt_sub"]), gt_bg_px_x10=int(m["gt_bg"]),
                   omission_pct_of_gt_sub=100 * m["omission"] / m["gt_sub"], commission_pct_of_gt_sub=100 * m["commission"] / m["gt_sub"], confusion_pct_of_gt_sub=100 * m["confusion"] / m["gt_sub"],
                   substrate_background_pct_of_errors=100 * (m["omission"] + m["commission"]) / err, omission_pct_of_errors=100 * m["omission"] / err, commission_pct_of_errors=100 * m["commission"] / err, confusion_pct_of_errors=100 * m["confusion"] / err,
                   pred_over_gt_sub_area=ms([met5(x)["pred_sub"] / met5(x)["gt_sub"] for x in Ms], 3), bg_pred_as_sub_pct=100 * m["commission"] / m["gt_bg"]))
wcsv("loro_error_balance.csv", EB)
# substrate-background error budget (LORO pooled)
BB = []
lcfg = [c for c in AVG + [RFF] + RFX if c in DATA]
A_ = {c: {lv: arm(CM(c), b_budget, lv) for lv in LV} for c in lcfg}
for c in lcfg:
    pts = seedpt(CM(c), b_budget)
    for lv in LV:
        lo, hi = np.percentile(A_[c][lv], [2.5, 97.5]); BB.append(dict(split="LORO pooled", kind="configuration", item=c, level=LV[lv], point_pct=float(np.mean(pts)), seed_sd=float(np.std(pts, ddof=1)), ci95_lo=float(lo), ci95_hi=float(hi)))
wcsv("loro_boundary_budget.csv", BB)
# confusion pairs by region (sand -> mud, mud -> sand), % of the target row
CP = []
for c in [x for x in AVG + [RFF] + RFX if x in DATA]:
    for scope in ["pooled"] + FOLDS:
        m = np.ones(NT, bool) if scope == "pooled" else (REG == FOLDS.index(scope))
        Ms = [CM(c)[s][m].sum(0).reshape(5, 5).astype(float) for s in range(10)]
        CP.append(dict(config=c, scope=scope, sand_to_mud_pct=ms([100 * x[1, 3] / x[1].sum() if x[1].sum() else float("nan") for x in Ms]),
                       mud_to_sand_pct=ms([100 * x[3, 1] / x[3].sum() if x[3].sum() else float("nan") for x in Ms]),
                       sand_to_mud_share_of_confusion_pct=ms([100 * x[1, 3] / (x[1:5, 1:5].sum() - np.trace(x[1:5, 1:5])) for x in Ms]),
                       mud_to_sand_share_of_confusion_pct=ms([100 * x[3, 1] / (x[1:5, 1:5].sum() - np.trace(x[1:5, 1:5])) for x in Ms]), gt_sand_px=int(Ms[0][1].sum()), gt_mud_px=int(Ms[0][3].sum())))
wcsv("loro_confusion_pairs_by_region.csv", CP)
# target-substrate conditions: oracle-gated (argmax of the four substrate channels) and operating (five-class prediction on target substrate pixels)
OR = []; ORC = {}
def orc_rows(name, arr45, cond, grp=""):
    ORC[(name, cond)] = arr45
    for scope in ["pooled"] + FOLDS:
        m = np.ones(NT, bool) if scope == "pooled" else (REG == FOLDS.index(scope))
        rr = [met45(arr45[s][m].sum(0)) for s in range(arr45.shape[0])]
        OR.append(dict(config=name, condition=cond, scope=scope, n_px=int(arr45[0][m].sum()), n_seeds=10, group=grp, source=SRC(name) if cond == "oracle-gated" else "test outputs (fp32)",
                       **{k: ms([x[k] for x in rr]) for k in ("macro_iou", "macro_recall") + tuple(f"iou_{c}" for c in SUB) + tuple(f"rec_{c}" for c in SUB)}, miou_5cls="–"))
for c in [x for x in AVG + [RFF] + RFX if x in DATA]:
    orc_rows(c, to45(DATA[c]["D"]["oracle"], "or"), "oracle-gated", GRP(c)); orc_rows(c, to45(CM(c), "op"), "operating", GRP(c))
if RFS in DATA: orc_rows(RFS, to45(DATA[RFS]["D"]["oracle"], "or"), "oracle-gated", GRP(RFS))
wcsv("loro_oracle_operating.csv", OR)
BEST = IM_                                                                # representative configuration: UNet++ ImageNet, chosen in advance
OC = []
if BEST and RFS in DATA:
    rows, _ = contrast(f"{BEST}(oracle) − {RFS}", "oracle (discrimination)", [ORC[(BEST, "oracle-gated")]], [ORC[(RFS, "oracle-gated")]], fn=b_macro45, kind="arr")
    for r in rows: r["best_config_rule"] = "representative configuration fixed (UNet++ ImageNet)"; r["holm"] = "not applied (outside the family)"; r["source"] = "RF side = stored RF prediction (argmax of fp16 probabilities)"
    OC += rows
OC += [dict(r, holm="descriptive") for r in contrast("UNet++ SSL4EO(oracle) − ImageNet(oracle)", "oracle descriptive", [ORC[(SS_, "oracle-gated")]], [ORC[(IM_, "oracle-gated")]], fn=b_macro45, kind="arr")[0]]
wcsv("loro_oracle_contrasts.csv", OC)
BD = []
for c in [x for x in AVG + [RFF] + RFX if x in DATA]:
    full = [x["sub_miou"] for x in PER[(c, "pooled")]]; op = [met45(to45(CM(c), "op")[s].sum(0))["macro_iou"] for s in range(10)]; orl = [met45(to45(DATA[c]["D"]["oracle"], "or")[s].sum(0))["macro_iou"] for s in range(10)]
    BD.append(dict(config=c, group=GRP(c), full_task_sub_miou=ms(full), full_task_miou_5cls=ms([x["miou5"] for x in PER[(c, "pooled")]]), operating_macro_iou=ms(op), oracle_macro_iou=ms(orl),
                   operating_minus_full=ms(np.array(op) - np.array(full)), oracle_minus_operating=ms(np.array(orl) - np.array(op)), oracle_minus_full=ms(np.array(orl) - np.array(full))))
wcsv("loro_boundary_decomposition.csv", BD)
# errors by distance to the NDWI water mask W: waterline band (outside W, <= 2 px) and interior (> 2 px), and by distance stratum
DBK = "cm_raw_db"; C6 = []; A1 = []
for c in [x for x in AVG + [RFF] + RFX if x in DATA and DBK in DATA[x]["D"]]:
    A = DATA[c]["D"][DBK]                                                 # (10, NT, 6, 25)
    for zone, bins in (("waterline band (outside W, <= 2 px)", [1]), ("interior (> 2 px)", [2, 3, 4, 5])):
        Ms = [A[s][:, bins].sum((0, 1)).reshape(5, 5) for s in range(10)]; gall = [CM(c)[s].sum(0).reshape(5, 5)[1:5].sum() for s in range(10)]
        mm = [met5(x) for x in Ms]
        C6.append(dict(config=c, scope="pooled", zone=zone, gt_sub_px_per_seed=int(Ms[0][1:5].sum()), sub_miou=ms([x["sub_miou"] for x in mm]), miou5=ms([x["miou5"] for x in mm]),
                       **{f"iou_{k}": ms([x[f"iou_{k}"] for x in mm]) for k in SUB}, omission_pct=ms([100 * x["omission"] / x["gt_sub"] for x in mm]),
                       commission_px=ms([x["commission"] for x in mm]), commission_pct_of_zone_gt_sub=ms([100 * x["commission"] / x["gt_sub"] for x in mm]),
                       confusion_pct=ms([100 * x["confusion"] / x["gt_sub"] for x in mm]), commission_pct_of_all_gt_sub=ms([100 * x["commission"] / g for x, g in zip(mm, gall)]),
                       share_of_all_commission_pct=ms([100 * x["commission"] / max(1, met5(CM(c)[s].sum(0).reshape(5, 5))["commission"]) for s, x in enumerate(mm)])))
    for bi, bn in enumerate(C.DBN):
        Ms = [A[s][:, bi].sum(0).reshape(5, 5) for s in range(10)]; gall = [CM(c)[s].sum(0).reshape(5, 5)[1:5].sum() for s in range(10)]
        A1.append(dict(config=c, d_bin=bn, commission_pct_of_gt_sub=ms([100 * x[0, 1:5].sum() / g for x, g in zip(Ms, gall)]), omission_pct_of_gt_sub=ms([100 * x[1:5, 0].sum() / g for x, g in zip(Ms, gall)]),
                       confusion_pct_of_gt_sub=ms([100 * (x[1:5, 1:5].sum() - np.trace(x[1:5, 1:5])) / g for x, g in zip(Ms, gall)]), gt_sub_px_per_seed=int(Ms[0][1:5].sum()),
                       gt_sub_share_pct=100 * Ms[0][1:5].sum() / gall[0], gt_bg_px_per_seed=int(Ms[0][0].sum()), pred_sub_px=ms([x[:, 1:5].sum() for x in Ms])))
wcsv("loro_band_interior.csv", C6); wcsv("loro_error_by_water_distance.csv", A1)
# raw legend code (map category) of commission errors
A4 = []; CK = "comm_raw"
for c in [x for x in AVG + [RFF] + RFX if x in DATA and CK in DATA[x]["D"]]:
    A = DATA[c]["D"][CK]; gs = [CM(c)[s].sum(0).reshape(5, 5)[1:5].sum() for s in range(10)]; tot = [A[s].sum() for s in range(10)]
    for j, code in enumerate(C.CODES):
        A4.append(dict(config=c, raw_code=code, name=C.CODE_NAME[code], commission_pct_of_gt_sub=ms([100 * A[s][:, j].sum() / gs[s] for s in range(10)]),
                       share_of_commission_pct=ms([100 * A[s][:, j].sum() / tot[s] if tot[s] else float("nan") for s in range(10)])))
wcsv("loro_commission_by_map_category.csv", A4)
# recall by distance stratum (oracle-gated pred4 and operating pred5)
STR = []
for c in [x for x in AVG + [RFF] + RFX if x in DATA and DATA[x]["has5"]]:
    S = DATA[c]["STR"]; seedv = {(cond, i): [] for cond in ("oracle", "operating") for i in range(6)}
    for s in range(10):
        for i in range(6):
            for cond, j in (("oracle", 1), ("operating", 2)):
                rec = [100 * S[s, j, i, k] / S[s, 0, i, k] for k in range(4) if S[s, 0, i, k] > 0]; seedv[(cond, i)].append(float(np.mean(rec)) if rec else float("nan"))
    tot = S[0, 0]
    for i in range(6):
        STR.append(dict(config=c, d_bin=DBN6[i], n_px=int(tot[i].sum()), **{f"share_{SUB[k]}": (100 * tot[i, k] / tot[i].sum() if tot[i].sum() else "") for k in range(4)},
                        oracle_macro_recall=ms(seedv[("oracle", i)]), operating_macro_recall=ms(seedv[("operating", i)])))
wcsv("loro_distance_strata_recall.csv", STR)
# class analysis of the representative configuration
if BEST:
    Ms = [CM(BEST)[s].sum(0).reshape(5, 5) for s in range(10)]; P = sum(Ms).astype(float); RN = P / P.sum(1, keepdims=True)
    CLS = [dict(config=BEST, item="gravel", precision=ms([met5(x)["prec_gravel"] for x in Ms]), recall=ms([met5(x)["rec_gravel"] for x in Ms]), iou=ms([met5(x)["iou_gravel"] for x in Ms]),
                pred_over_gt_area=ms([x[:, 2].sum() / x[2].sum() for x in Ms], 3), **{f"pred_gravel_origin_{NM[k]}_pct": 100 * P[k, 2] / P[:, 2].sum() for k in range(5)})]
    for k in range(5):
        CLS.append(dict(config=BEST, item=f"row-normalised target {NM[k]}", precision=ms([met5(x)[f"prec_{NM[k]}"] for x in Ms]), recall=ms([met5(x)[f"rec_{NM[k]}"] for x in Ms]), iou=ms([met5(x)[f"iou_{NM[k]}"] for x in Ms]),
                        **{f"to_{NM[j]}_pct": 100 * RN[k, j] for j in range(5)}))
    wcsv("loro_class_analysis_best.csv", CLS)
    with open(f"{TB}/loro_confusion_{BEST}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["gt\\pred"] + NM + ["row_total"] + [f"rownorm_{n}" for n in NM])
        for k in range(5): w.writerow([NM[k]] + [int(x) for x in P[k]] + [int(P[k].sum())] + [f"{100 * x / P[k].sum():.4f}" for x in P[k]])
RUNINFO["loro_sec"] = round(time.time() - t1, 1)
print(f"LORO tables done {time.time() - t1:.0f}s", flush=True)
# run-level rows
RL = []
def run_rows(rid, cfg, split, seed, z, kind):
    row = dict(run_id=rid, split_kind=kind, split=split, config=cfg, seed=seed, n_tiles=len(z["tiles"]), source=SRC(cfg), alias=ALIAS.get(cfg, ""))
    k = KEY if KEY in z.files else "cm_art"; M = z[k].reshape(-1, 5, 5).sum(0); m = met5(M)
    row.update({q: (round(float(m[q]), 6) if not (cfg == RFS and (q == "miou5" or q.endswith("background"))) else "") for q in ("sub_miou", "miou5", "sub_fwiou") + tuple(f"iou_{n}" for n in NM)})
    o = met45(to45(z["oracle"].sum(0)[None], "or")[0]); row["oracle_macro_iou"] = round(float(o["macro_iou"]), 6)
    return row
for c in CFGS:
    if c not in DATA or c in ALIAS: continue
    for f in FOLDS:
        for s in S10:
            rid = f"{f}__{c}__seed{s}"; z = load_run(rid)
            if z is None: continue
            RL.append(run_rows(rid, c, f, s, z, "LORO"))
# comparison splits (random, size-matched random, block)
# Gap of split s = split model − LORO model of seed s on the same test tiles. The size-matched random splits share the test tiles of the
# random split with the same seed, so they use the same bootstrap weights.
t2 = time.time()
SPK = {"random": ("random_s{s}", "random"), "sizematched": ("random_sizematched_s{s}", "size-matched random"), "block": ("block_s{s}", "block")}
SPLF = {(k, s): load_split(pat.format(s=s)) for k, (pat, _) in SPK.items() for s in S10}
for s in S10: assert sorted(SPLF[("random", s)]["tiles"]["test"]) == sorted(SPLF[("sizematched", s)]["tiles"]["test"])
def tl(z): return [str(t) for t in z["tiles"]]
AVAIL = {}
for kind in SPK:
    for c in UPP:
        r = {}
        for s in S10:
            rid = f"{SPK[kind][0].format(s=s)}__{c}__seed{s}"; z = load_run(rid)
            if z is None: raise RuntimeError(f"{rid}: no derived matrices")
            assert tl(z) == sorted(SPLF[(kind, s)]["tiles"]["test"]), rid
            if not bool(z["raw_eq"]): raise RuntimeError(f"recounted matrix differs from the stored one {rid}")
            r[s] = (rid, z)
        AVAIL[(kind, c)] = r
for (kind, c), d in AVAIL.items():
    for s, (rid, z) in d.items():
        RL.append(run_rows(rid, c, rid.split("__")[0], s, z, SPK[kind][1]))
def loro_on(cfg, KEY, tiles, si): return DATA[cfg]["D"][KEY][si][[TIDX[t] for t in tiles]]
def ntr(kind, s, region=None):
    t = SPLF[(kind, s)]["tiles"]["train"]; return len(t) if region is None else sum(REG[TIDX[x]] == region for x in t)
INIT3 = [("ImageNet − Scratch", IM_, RN_), ("SSL4EO − Scratch", SS_, RN_), ("SSL4EO − ImageNet", SS_, IM_)]
P1 = []; P5 = []; ABS = []; T6S = []; TAE = []; SWC = {}; VS = {}; B7 = []
for kind in SPK:
    PT = {}
    for c in UPP:
        ds, d5, absr = [], [], []
        for si, s in enumerate(S10):
            rid, z = AVAIL[(kind, c)][s]; A = z[KEY].sum(0).reshape(5, 5); L_ = loro_on(c, KEY, tl(z), si).sum(0).reshape(5, 5)
            ma, ml = met5(A), met5(L_); ds.append(ma["sub_miou"] - ml["sub_miou"]); d5.append(ma["miou5"] - ml["miou5"]); absr.append((ma, ml))
        PT[c] = (np.array(ds), np.array(d5))
        ABS.append(dict(split=SPK[kind][1], config=c, n_train_by_split="|".join(str(ntr(kind, s)) for s in S10), n_test="|".join(sorted({str(len(SPLF[(kind, s)]["tiles"]["test"])) for s in S10})),
                        split_sub_miou=ms([a["sub_miou"] for a, _ in absr]), split_miou5=ms([a["miou5"] for a, _ in absr]), **{f"split_iou_{n}": ms([a[f"iou_{n}"] for a, _ in absr]) for n in NM},
                        loro_same_tiles_sub_miou=ms([l["sub_miou"] for _, l in absr]), loro_same_tiles_miou5=ms([l["miou5"] for _, l in absr]), **{f"loro_same_tiles_iou_{n}": ms([l[f"iou_{n}"] for _, l in absr]) for n in NM},
                        loro_pooled_sub_miou=ms([x["sub_miou"] for x in [met5(DATA[c]["D"][KEY][s].sum(0).reshape(5, 5)) for s in range(10)]]),
                        loro_pooled_miou5=ms([x["miou5"] for x in [met5(DATA[c]["D"][KEY][s].sum(0).reshape(5, 5)) for s in range(10)]]),
                        gap_sub_miou=ms(ds), gap_miou5=ms(d5), per_split_sub_miou="|".join(f"{a['sub_miou']:.4f}" for a, _ in absr), per_split_miou5="|".join(f"{a['miou5']:.4f}" for a, _ in absr)))
        op = [met45(to45(AVAIL[(kind, c)][s][1][KEY].sum(0)[None], "op")[0]) for s in S10]; orc = [met45(to45(AVAIL[(kind, c)][s][1]["oracle"].sum(0)[None], "or")[0]) for s in S10]
        T6S.append(dict(split=SPK[kind][1], config=c, operating_macro_iou=ms([x["macro_iou"] for x in op]), oracle_macro_iou=ms([x["macro_iou"] for x in orc]),
                        oracle_minus_operating=ms([b["macro_iou"] - a["macro_iou"] for a, b in zip(op, orc)]), **{f"operating_iou_{k}": ms([x[f"iou_{k}"] for x in op]) for k in SUB},
                        **{f"oracle_iou_{k}": ms([x[f"iou_{k}"] for x in orc]) for k in SUB},
                        per_split_operating="|".join(f"{x['macro_iou']:.4f}" for x in op), per_split_oracle="|".join(f"{x['macro_iou']:.4f}" for x in orc)))
        if kind == "block":                                               # block splits: sand IoU and recall on the West (Taean) test tiles vs LORO on the same tiles
            rr = []
            for si, s in enumerate(S10):
                rid, z = AVAIL[(kind, c)][s]; tiles = tl(z); m = np.array([REG[TIDX[t]] == 0 for t in tiles])
                if not m.any(): rr.append(None); continue
                A = z[KEY][m].sum(0).reshape(5, 5); L_ = loro_on(c, KEY, [t for t, q in zip(tiles, m) if q], si).sum(0).reshape(5, 5)
                rr.append((met5(A), met5(L_), int(m.sum())))
            ok = [x for x in rr if x]
            TAE.append(dict(config=c, n_splits_with_west_test=len(ok), west_test_tiles_by_split="|".join(str(x[2]) if x else "0" for x in rr),
                            west_train_tiles_by_split="|".join(str(ntr("block", s, 0)) for s in S10),
                            block_sand_iou=ms([a["iou_sand"] for a, _, _ in ok]), loro_sand_iou=ms([l["iou_sand"] for _, l, _ in ok]), sand_iou_recovery_pp=ms([a["iou_sand"] - l["iou_sand"] for a, l, _ in ok]),
                            block_sand_recall=ms([a["rec_sand"] for a, _, _ in ok]), loro_sand_recall=ms([l["rec_sand"] for _, l, _ in ok]), sand_recall_recovery_pp=ms([a["rec_sand"] - l["rec_sand"] for a, l, _ in ok])))
    for lv in LV:
        if (kind, lv) not in SWC:
            if kind == "sizematched": SWC[(kind, lv)] = SWC[("random", lv)]   # same test tiles -> same weights
            else:
                rng = np.random.default_rng(0); si_ = rng.integers(0, 10, size=(B, 10)); WSP = {}
                for s in S10:
                    tiles = tl(AVAIL[(kind, UPP[0])][s][1])
                    regs = np.array([REG[TIDX[t]] for t in tiles]); valid = np.array([bool(VALID[TIDX[t]]) for t in tiles]); Wsum = np.zeros((B * 10, len(tiles)))
                    for ri in range(len(FOLDS)):
                        tq = [i for i in range(len(tiles)) if regs[i] == ri and valid[i]]
                        if not tq: continue
                        if lv == "a": units = [[i] for i in tq]
                        else:
                            g = {}
                            for i in tq: g.setdefault((rc_(tiles[i])[0] // 4, rc_(tiles[i])[1] // 4), []).append(i)
                            units = [g[u] for u in sorted(g)]
                        n = len(units); ui = rng.integers(0, n, size=(B, 10, n)).reshape(B * 10, n)
                        cnt = np.bincount(np.repeat(np.arange(B * 10), n) * n + ui.ravel(), minlength=B * 10 * n).reshape(B * 10, n).astype(float)
                        U = np.zeros((n, len(tiles)))
                        for u, mem in enumerate(units): U[u, mem] = 1
                        Wsum += cnt @ U
                    WSP[s] = (Wsum, tiles)
                SWC[(kind, lv)] = (si_, WSP)
        si_, WSP = SWC[(kind, lv)]
        for c in UPP:
            for met, fn, pt in (("sub_miou", b_miou, PT[c][0]), ("miou5", b_miou5, PT[c][1])):
                Vs = np.zeros((B, 10)); Vl = np.zeros((B, 10))
                for si, s in enumerate(S10):
                    rid, z = AVAIL[(kind, c)][s]; Wsum, tiles = WSP[s]; assert tiles == tl(z)
                    a = fn(Wsum @ z[KEY].astype(float)).reshape(B, 10); l = fn(Wsum @ loro_on(c, KEY, tiles, si).astype(float)).reshape(B, 10)
                    pick = si_ == si; Vs[pick] = a[pick]; Vl[pick] = l[pick]
                VS[(kind, lv, c, met)] = Vs.mean(1)
                d = Vs.mean(1) - Vl.mean(1); lo, hi = np.percentile(d, [2.5, 97.5])
                P1.append(dict(split=SPK[kind][1], config=c, role="UNet++ 3 (Holm family)", level=LV[lv], metric=met, point_pp=float(pt.mean()), seed_sd=float(pt.std(ddof=1)),
                               n_positive=int((pt > 0).sum()), ci95_lo=float(lo), ci95_hi=float(hi), p_boot=(pval(d) if met == "sub_miou" else ""), _d=d))
        rr = [r for r in P1 if r["split"] == SPK[kind][1] and r["level"] == LV[lv] and r["metric"] == "sub_miou"]
        for r, a in zip(rr, holm([r["p_boot"] for r in rr])): r["p_holm"] = a; r["significant_holm_05"] = a < 0.05
        for nm, x, y in INIT3:                                            # initialisation contrasts within a split (same split bootstrap)
            row = dict(split=SPK[kind][1], contrast=nm, level=LV[lv])
            for met, fn in (("sub_miou", b_miou), ("miou5", b_miou5)):
                pt = np.array([fn(AVAIL[(kind, x)][s][1][KEY].sum(0)[None].astype(float))[0] - fn(AVAIL[(kind, y)][s][1][KEY].sum(0)[None].astype(float))[0] for s in S10])
                d = VS[(kind, lv, x, met)] - VS[(kind, lv, y, met)]; lo, hi = np.percentile(d, [2.5, 97.5])
                row.update({f"{met}_diff_pp": float(pt.mean()), f"{met}_split_sd": float(pt.std(ddof=1)), f"{met}_n_positive": int((pt > 0).sum()), f"{met}_ci95_lo": float(lo), f"{met}_ci95_hi": float(hi), f"{met}_p_boot": pval(d)})
            B7.append(row)
    for c in UPP:                                                         # gap by region (point estimate, SD over splits)
        for ri, f in enumerate(FOLDS):
            vals = []; ns = []
            for si, s in enumerate(S10):
                rid, z = AVAIL[(kind, c)][s]; tiles = tl(z); m = np.array([REG[TIDX[t]] == ri for t in tiles]); ns.append(int(m.sum()))
                if not m.any(): continue
                A = z[KEY][m].sum(0).reshape(5, 5); L_ = loro_on(c, KEY, [t for t, q in zip(tiles, m) if q], si).sum(0).reshape(5, 5)
                vals.append((met5(A)["sub_miou"] - met5(L_)["sub_miou"], met5(A)["miou5"] - met5(L_)["miou5"]))
            P5.append(dict(split=SPK[kind][1], config=c, region=f, n_test_tiles_by_split="|".join(map(str, ns)), n_train_tiles_by_split="|".join(str(ntr(kind, s, ri)) for s in S10),
                           n_splits_with_region=len(vals), delta_sub_miou=ms([v[0] for v in vals]), delta_miou5=ms([v[1] for v in vals])))
# paired differences between split kinds (same seed position, difference of the gaps in the same bootstrap replicate).
# random − size-matched random share the test tiles, so the LORO term cancels (= direct difference of the two models).
P3 = []
PAIRK = [("random", "sizematched", "random − size-matched random (training size)"), ("sizematched", "block", "size-matched random − block (spatial separation)"), ("random", "block", "random − block (total)")]
for c in UPP:
    for lv in LV.values():
        for met in ("sub_miou", "miou5"):
            for ka, kb, nm in PAIRK:
                a = [r for r in P1 if r["split"] == SPK[ka][1] and r["config"] == c and r["level"] == lv and r["metric"] == met][0]
                b = [r for r in P1 if r["split"] == SPK[kb][1] and r["config"] == c and r["level"] == lv and r["metric"] == met][0]
                d = a["_d"] - b["_d"]; lo, hi = np.percentile(d, [2.5, 97.5])
                P3.append(dict(config=c, comparison=nm, level=lv, metric=met, delta_vs_loro_a=a["point_pp"], delta_vs_loro_b=b["point_pp"], diff_pp=a["point_pp"] - b["point_pp"],
                               ci95_lo=float(lo), ci95_hi=float(hi), p_boot=pval(d), same_test_tiles=(ka, kb) == ("random", "sizematched"), note="descriptive"))
for r in P1: r.pop("_d", None)
wcsv("split_scores.csv", ABS); wcsv("split_gap_vs_loro.csv", P1); wcsv("split_pair_differences.csv", P3); wcsv("split_gap_by_region.csv", P5)
wcsv("split_within_init_contrasts.csv", B7); wcsv("split_operating_oracle.csv", T6S); wcsv("split_block_west_sand_recovery.csv", TAE)
del SWC, VS
RUNINFO["split_sec"] = round(time.time() - t2, 1); print(f"split comparison done {time.time() - t2:.0f}s", flush=True)
C.wcsv(f"{OUTD}/run_level.csv", RL)
json.dump(dict(folds=FOLDS, n_tiles=NT, configs=sorted(DATA), missing=MISSING, notes=NOTES, runinfo=RUNINFO, n_run_rows=len(RL), B=B,
               source="final inference of the trainer (fp32 tile_cm, tile_oracle_cm, pred5, pred4) -> derive.py; random forests: rf_outputs.py; substrate-only RF oracle matrix from its stored prediction",
               sec=round(time.time() - T0, 1)), open(f"{OUTD}/meta.json", "w"), indent=1)
print(f"aggregate done {time.time() - T0:.0f}s | tables {len(os.listdir(TB))} | run rows {len(RL)}", flush=True)
