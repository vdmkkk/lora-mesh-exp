"""Г1–Г6 for every imported period (data/derived/<period>/) and a cross-period summary.

    python -m analysis.import_archive --dump data/dumps/node_packet_caches_<date>.zip   # once per dump
    python -m analysis.import_archive --collector                                        # refresh ours
    python -m analysis.periods                    # -> results/periods/<period>/ + results/periods/summary.md

Node attributes come from the packets of the same period (NODEINFO, MAP_REPORT, POSITION), so
no map snapshot is needed. Gateways on LongFast are dropped: a gateway decodes only its own preset.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import common as c
from . import primary as pr

OUT = c.RESULTS / "periods"
SUMMER = ("06", "07", "08")  # months with full foliage


# ---------------------------------------------------------------- loading

def gateway_presets(pk):
    """Gateway -> 'LongFast' / 'MediumFast' by the channel names of its uploads."""
    ch = pk.loc[pk["channel_id"].isin(["MediumFast", "LongFast"]), ["gw", "channel_id"]]
    cnt = ch.groupby(["gw", "channel_id"]).size().unstack(fill_value=0)
    for col in ("MediumFast", "LongFast"):
        if col not in cnt:
            cnt[col] = 0
    return np.where(cnt["LongFast"] > cnt["MediumFast"], "LongFast", "MediumFast"), cnt.index


def _mode(x):
    m = x.mode()
    return m.iloc[0] if len(m) else None


def nodes_from_period(d, mq):
    """Per-node attributes from the period's own packets (same columns as common.load_nodes)."""
    pos = pd.read_parquet(d / "positions.parquet").drop_duplicates(["node", "id", "src"])
    pos = pos[pos["lat"].between(-90, 90) & pos["lon"].between(-180, 180) & ~((pos["lat"] == 0) & (pos["lon"] == 0))]
    med = pos.groupby("node")[["lat", "lon"]].median()
    pos = pos.join(med, on="node", rsuffix="_med")
    pos["dev_km"] = c.haversine_km(pos["lat"], pos["lon"], pos["lat_med"], pos["lon_med"])
    g = pos.groupby("node")
    spread, n_pos = g["dev_km"].max(), g.size()
    alt = pos[pos["alt"].between(-100, 2000)].groupby("node")["alt"].median()
    prec = pos[pos["prec"] > 0].groupby("node")["prec"].agg(_mode)

    ni = pd.read_parquet(d / "nodeinfo.parquet")
    hw = ni[ni["hw"].notna() & (ni["hw"] != "UNSET")].groupby("node")["hw"].agg(_mode)
    last = ni.sort_values("t").groupby("node").last()
    mr = ni[ni["src"] == "map_report"].sort_values("t").groupby("node")[["region", "preset", "fw"]].last()

    ids = pd.Index(sorted(set(mq["from"]) | set(mq["gw"]) | set(med.index) | set(ni["node"])), name="node_id")
    df = pd.DataFrame(index=ids)
    df["node_id"] = ids
    df["hw"] = hw.reindex(ids).fillna("UNKNOWN")
    df["model"] = np.where(df["hw"].isin(c.MAIN_MODELS), df["hw"], "OTHER")
    df["hw_class"] = np.select([df["hw"].isin(c.POCKET), df["hw"].isin(c.BOARD)], ["pocket", "board"], "other")
    df["platform"] = c.platform(df["hw"].to_numpy())
    df["role_name"] = last["role"].reindex(ids)
    df["region_name"] = mr["region"].reindex(ids)
    df["preset"] = mr["preset"].reindex(ids)
    df["lat"], df["lon"] = med["lat"].reindex(ids), med["lon"].reindex(ids)
    bits = prec.reindex(ids)
    df["pos_err_m"] = [c.precision_m(b) if pd.notna(b) else np.nan for b in bits]
    df["dist_center_km"] = c.haversine_km(df["lat"], df["lon"], *c.CENTER)
    has = df["lat"].notna().to_numpy()
    df["ground_m"] = np.nan
    if has.any():
        df.loc[has, "ground_m"] = c.dem_heights(df.loc[has, "lat"].round(4).to_numpy(),
                                                df.loc[has, "lon"].round(4).to_numpy())
    hag = alt.reindex(ids) - df["ground_m"]
    df["hag_m"] = hag.where((hag > -30) & (hag < 350))
    df["n_pos"], df["spread_km"] = n_pos.reindex(ids).fillna(0), spread.reindex(ids)
    df["mobile"] = df["spread_km"] > np.maximum(1.0, 2 * df["pos_err_m"].fillna(0) / 1000)
    return df


def traceroute_links_mqtt(d):
    """Directed one-hop links with SNR from TRACEROUTE packets (requests and replies).

    Request (want_response): chain [from] + route with snr_towards (path so far).
    Reply: forward chain [to] + route + [from] with snr_towards; return chain [from] + route_back
    (+ [to] when snr_back is one longer) with snr_back - as in the map's traceroute records.
    """
    tr = pd.read_parquet(d / "traceroutes.parquet").rename(columns={"from": "frm"})
    rows, routes, seen = [], [], set()
    for r in tr.itertuples(index=False):
        route, st = list(r.route), list(r.snr_towards)
        back, sb = list(r.route_back), list(r.snr_back)
        if r.want_response:
            chains = [([r.frm] + route, st, "q")]
        else:
            chains = [([r.to] + route + [r.frm], st, "f"),
                      ([r.frm] + back + ([r.to] if len(sb) == len(back) + 1 else []), sb, "b")]
            if len(st) == len(route) + 1 and (r.id, "f") not in seen:
                seen.add((r.id, "f"))
                routes.append({"packet_id": r.id, "dir": "f", "src": r.to, "dst": r.frm, "relays": route})
            if len(sb) == len(back) + 1 and (r.id, "b") not in seen:
                seen.add((r.id, "b"))
                routes.append({"packet_id": r.id, "dir": "b", "src": r.frm, "dst": r.to, "relays": back})
        for chain, snrs, tag in chains:
            for k, snr in enumerate(snrs[:len(chain) - 1]):
                rows.append((chain[k], chain[k + 1], snr, r.t, f"{r.id}:{tag}:{k}"))
    df = pd.DataFrame(rows, columns=["tx", "rx", "snr", "t", "key"]).drop_duplicates("key")
    ok = ((df["tx"] != c.BROADCAST) & (df["rx"] != c.BROADCAST) & (df["tx"] != df["rx"])
          & df["snr"].notna() & (df["snr"] > c.UNKNOWN_SNR))
    return df[ok].assign(source="traceroute"), routes


def neighbour_links_mqtt(d):
    nb = pd.read_parquet(d / "neighbours.parquet").drop_duplicates(["reporter", "neighbour", "id"])
    df = pd.DataFrame({"tx": nb["neighbour"], "rx": nb["reporter"], "snr": nb["snr"].astype(float), "t": nb["t"]})
    return df[(df["tx"] != df["rx"]) & (df["tx"] != c.BROADCAST)].assign(source="neighbourinfo")


def load_period(name):
    d = c.DERIVED / name
    pk = pd.read_parquet(d / "packets.parquet").rename(columns={"transport": "transport_mechanism"})
    preset, gws = gateway_presets(pk)
    lf = set(gws[preset == "LongFast"])
    n_lf_rows = int(pk["gw"].isin(lf).sum())
    pk = pk[~pk["gw"].isin(lf)]
    mq = c.prepare_mqtt(pk.drop(columns=["channel_id"]))
    del pk
    nodes = nodes_from_period(d, mq)
    tr, routes = traceroute_links_mqtt(d)
    nb = neighbour_links_mqtt(d)
    zero = mq[(mq["hops"] == 0) & ~mq["self"]]
    pairs = pd.concat([tr[["tx", "rx"]], nb[["tx", "rx"]], pd.DataFrame({"tx": zero["from"], "rx": zero["gw"]})])
    neigh = {}
    for a, b in pairs.drop_duplicates().itertuples(index=False):
        neigh.setdefault(int(b), set()).add(int(a))
        neigh.setdefault(int(a), set()).add(int(b))
    ml = c.mqtt_links(mq, neigh)
    obs = pd.concat([tr, nb, ml], ignore_index=True)
    obs["tx"], obs["rx"] = obs["tx"].astype("int64"), obs["rx"].astype("int64")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return dict(full=Path(name), nodes=nodes, tr=tr, nb=nb, mq=mq, ml=ml, obs=obs, routes=routes, neigh=neigh,
                meta=meta, n_longfast_gw=len(lf), n_longfast_rows=n_lf_rows)


def period_label(mq):
    t0, t1 = (datetime.fromtimestamp(x, timezone.utc) for x in (mq["t"].min(), mq["t"].max()))
    return f"{t0:%d.%m}–{t1:%d.%m.%Y}", t0, t1


# ---------------------------------------------------------------- one period

def run_period(name):
    t_start = time.time()
    D = load_period(name)
    label, t0, t1 = period_label(D["mq"])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    ov = pr.overview(D)
    ov["snapshot"] = label
    r5, gw_noise = pr.h5(D, out, None)
    r1, L = pr.h1_h3(D, out)
    r2, _ = pr.h2(D, out, gw_noise)
    r4 = pr.h4(D, out, L)
    n_fit = r4.get("n_cens", r4.get("n_fe"))
    if r5.get("zones") is not None and n_fit:
        r5, _ = pr.h5(D, out, n_fit)
    cc = r4.get("cens_coefs")
    if cc is not None:
        t = cc[cc["term"].str.startswith(("tx_model_", "rx_model_"))]
        hw = pd.DataFrame({"side": t["term"].str[:2], "model": t["term"].str.split("_model_").str[1],
                           "coef": t["coef"], "lo": t["ci_lo"], "hi": t["ci_hi"]})
        pr.plot_hardware(hw, out, "цензурированная модель MQTT")
    else:
        pr.plot_hardware(r1["hw_linklist"], out, "списки линий, смещено к 0 отбором")
    r6 = pr.h6(D, out)
    src = (f"| период (MQTT ONEmesh, `msh/RU/MSK`) | {label}; источник `{D['meta']['source']}`; "
           f"шлюзов LongFast исключено: {D['n_longfast_gw']} ({D['n_longfast_rows']} записей) |")
    pr.write_summary(out, ov, r1, r2, r4, r5, r6, title=f"НИР7 — Г1–Г6 за период {label}", source=src)
    allres = {"overview": ov, "g1_g3": r1, "g2": r2, "g4": r4, "g5": r5, "g6": r6}
    (out / "numbers.json").write_text(json.dumps({k: pr._jsonable(v) for k, v in allres.items()},
                                                 ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    plt.close("all")
    print(f"{name}: {label}, {time.time() - t_start:.0f} s", flush=True)
    return dict(name=name, label=label, t0=t0, t1=t1, ov=ov, r1=r1, r2=r2, r4=r4, r5=r5, r6=r6)


# ---------------------------------------------------------------- across periods

def _coef(r4, term):
    cc = r4.get("cens_coefs")
    if cc is None or term not in set(cc["term"]):
        return np.nan, np.nan
    row = cc.set_index("term").loc[term]
    return row["coef"], row["se"]


def pooled(est, se):
    """Inverse-variance weighted mean, its SE and Cochran's Q heterogeneity p-value."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    if ok.sum() == 0:
        return np.nan, np.nan, np.nan
    w = 1 / se[ok] ** 2
    m = (w * est[ok]).sum() / w.sum()
    q = (w * (est[ok] - m) ** 2).sum()
    p = stats.chi2.sf(q, ok.sum() - 1) if ok.sum() > 1 else np.nan
    return m, np.sqrt(1 / w.sum()), p


def season_contrast(rows, est_key, se_key):
    """Summer (Jun–Aug) minus autumn (Sep–Oct), inverse-variance means; z-test."""
    s = [(r[est_key], r[se_key]) for r in rows if r["month"] in SUMMER]
    a = [(r[est_key], r[se_key]) for r in rows if r["month"] not in SUMMER]
    if not s or not a:
        return np.nan, np.nan, np.nan
    ms, ss, _ = pooled(*zip(*s))
    ma, sa, _ = pooled(*zip(*a))
    d, se = ms - ma, np.hypot(ss, sa)
    return d, se, 2 * stats.norm.sf(abs(d / se)) if se > 0 else np.nan


def jaccard_top(c1, c2, frac=0.1):
    def top(cn):
        k = max(1, int(round(frac * len(cn))))
        return set(cn.sort_values(ascending=False).index[:k])
    a, b = top(c1), top(c2)
    return len(a & b) / len(a | b) if a | b else np.nan


def _design(P, cols, period_fe=True, models=True, classes=False):
    """Design matrix for pooled censored models: const, given columns, period dummies, hardware dummies."""
    parts, names = [np.ones(len(P))], ["const"]
    for col in cols:
        parts.append(P[col].to_numpy(float))
        names.append(col)
    if period_fe:
        pdm = pd.get_dummies(P["period"], drop_first=True, dtype=float)
        parts += [pdm.to_numpy()]
        names += [f"period_{x}" for x in pdm.columns]
    if models:
        cats = [pr.BASE_MODEL] + [m for m in c.MAIN_MODELS + ["OTHER"] if m != pr.BASE_MODEL]
        dm = pd.get_dummies(P[["tx_model", "rx_model"]].fillna("OTHER").astype(pd.CategoricalDtype(cats)),
                            drop_first=True, dtype=float)
        keep = [x for x in dm.columns if (dm[x] > 0).sum() >= 50 and P.loc[dm[x] > 0, "direct"].sum() >= 8]
        parts += [dm[keep].to_numpy()]
        names += keep
    if classes:
        cm = pd.get_dummies(P[["tx_hw_class", "rx_hw_class"]].astype(pd.CategoricalDtype(["board", "pocket", "other"])),
                            drop_first=True, dtype=float)
        parts += [cm.to_numpy()]
        names += list(cm.columns)
    return np.column_stack(parts), names


def _fit(P, X, names):
    lo, hi = pr.SNR_TRUNC
    b, sg, V, _ = pr.tobit2(P["y"].to_numpy(float), P["left"].to_numpy(), P["right"].to_numpy(), X, lo, hi,
                            groups=(P["tx"].to_numpy(), P["rx"].to_numpy()))
    V = V[:-1, :-1]
    se = np.sqrt(np.diag(V))
    tab = pd.DataFrame({"term": names, "coef": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
                        "p": 2 * stats.norm.sf(np.abs(b / se))})
    return tab, V, sg


def _fit_probit(P, X, names):
    tab, V = pr.link_probit(P, X, names)
    return tab, V


def equiv(tab, term, slope="lg_d"):
    """Effect of `term` as an equivalent distance factor 10^(coef/slope) (both in sigma units: robust)."""
    r = tab.set_index("term")
    return 10 ** (r.loc[term, "coef"] / r.loc[slope, "coef"])


def wald(tab, V, prefix):
    """Joint test that all coefficients whose name starts with `prefix` are zero."""
    idx = [i for i, t in enumerate(tab["term"]) if t.startswith(prefix)]
    if not idx:
        return np.nan, 0
    b, Vs = tab["coef"].to_numpy()[idx], V[np.ix_(idx, idx)]
    w = float(b @ np.linalg.pinv(Vs) @ b)
    return stats.chi2.sf(w, len(idx)), len(idx)


def pooled_models(results):
    """Censored link models on all periods together (period fixed effects, clusters = physical nodes)."""
    frames = [R["r4"]["_pairs"].assign(period=R["name"], summer=float(R["t0"].strftime("%m") in SUMMER))
              for R in results if R["r4"].get("_pairs") is not None]
    P = pd.concat(frames, ignore_index=True)
    P["lg_d"] = np.log10(P["d_km"])
    P["lg_d_summer"] = P["lg_d"] * P["summer"]
    P.to_parquet(c.DERIVED / "pooled_pairs.parquet")  # raw ids: local only, for analysis.report_figures
    out = {"n_pairs": len(P), "n_linked": int(P["direct"].sum()), "n_nodes": len(set(P["tx"]) | set(P["rx"]))}
    # Г4: common slope with a summer interaction.
    X, names = _design(P, ["lg_d", "lg_d_summer"])
    t4, V4, s4 = _fit(P, X, names)
    t4.to_csv(OUT / "pooled_g4.csv", index=False)
    r = t4.set_index("term")
    out.update(n_autumn=-r.loc["lg_d", "coef"] / 10, n_autumn_se=r.loc["lg_d", "se"] / 10,
               dn_summer=-r.loc["lg_d_summer", "coef"] / 10, dn_summer_se=r.loc["lg_d_summer", "se"] / 10,
               dn_summer_p=r.loc["lg_d_summer", "p"], sigma=s4)
    out["n_summer"] = out["n_autumn"] + out["dn_summer"]
    i, j = names.index("lg_d"), names.index("lg_d_summer")
    out["n_summer_se"] = np.sqrt(V4[i, i] + V4[j, j] + 2 * V4[i, j]) / 10
    # Г3: hardware classes (pocket / other vs boards with external antennas).
    X, names = _design(P, ["lg_d", "lg_d_summer"], models=False, classes=True)
    t3, V3, _ = _fit(P, X, names)
    t3.to_csv(OUT / "pooled_g3_classes.csv", index=False)
    r = t3.set_index("term")
    for sd in ("tx", "rx"):
        k = f"{sd}_hw_class_pocket"
        if k in r.index:
            out[f"pocket_{sd}"], out[f"pocket_{sd}_se"], out[f"pocket_{sd}_p"] = r.loc[k, "coef"], r.loc[k, "se"], r.loc[k, "p"]
    out["pocket_pairs"] = int(((P["tx_hw_class"] == "pocket") | (P["rx_hw_class"] == "pocket")).sum())
    out["pocket_linked"] = int((((P["tx_hw_class"] == "pocket") | (P["rx_hw_class"] == "pocket")) & P["direct"]).sum())
    out["pocket_nodes"] = len(set(P.loc[P["tx_hw_class"] == "pocket", "tx"]) | set(P.loc[P["rx_hw_class"] == "pocket", "rx"]))
    out["t3_models"] = t4[t4["term"].str.contains("_model_")]
    # Г3/Г5: MCU platform (nRF52 vs ESP32) and form factor (pocket vs board) separately, both link ends.
    for sd in ("tx", "rx"):
        P[f"{sd}_nrf52"] = (P[f"{sd}_platform"] == "nrf52").astype(float)
        P[f"{sd}_pocket"] = (P[f"{sd}_hw_class"] == "pocket").astype(float)
        P[f"{sd}_other_platform"] = (P[f"{sd}_platform"] == "other").astype(float)
    cols = ["lg_d", "lg_d_summer", "tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket", "tx_other_platform",
            "rx_other_platform"]
    X, names = _design(P, cols, models=False)
    tp, Vp, _ = _fit(P, X, names)
    tp.to_csv(OUT / "pooled_platform.csv", index=False)
    out["platform"] = tp.set_index("term").loc[["tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket"]]
    out["n_rx_nrf52"] = int(P.loc[P["rx_platform"] == "nrf52", "rx"].nunique())
    out["n_rx_esp32"] = int(P.loc[P["rx_platform"] == "esp32", "rx"].nunique())
    out["models_wald_p_tx"], out["models_k_tx"] = wald(t4, V4, "tx_model_")
    out["models_wald_p_rx"], out["models_k_rx"] = wald(t4, V4, "rx_model_")
    # Г1: heights of both ends next to the device models.
    H = P.dropna(subset=["tx_hag_m", "rx_hag_m"]).reset_index(drop=True)
    for sd in ("tx", "rx"):
        H[f"lg_h_{sd}"] = np.log10(H[f"{sd}_hag_m"].clip(lower=2))
    out.update(h_pairs=len(H), h_linked=int(H["direct"].sum()))
    X, names = _design(H, ["lg_d", "lg_d_summer", "lg_h_tx", "lg_h_rx"])
    t1, V1, _ = _fit(H, X, names)
    t1.to_csv(OUT / "pooled_g1_height.csv", index=False)
    r = t1.set_index("term")
    q25, q75 = np.log10(np.percentile(H[["tx_hag_m", "rx_hag_m"]].clip(lower=2).to_numpy().ravel(), [25, 75]))
    i, j = names.index("lg_h_tx"), names.index("lg_h_rx")
    out.update(h_tx=r.loc["lg_h_tx", "coef"], h_tx_se=r.loc["lg_h_tx", "se"], h_rx=r.loc["lg_h_rx", "coef"],
               h_rx_se=r.loc["lg_h_rx", "se"], hag_q25=10 ** q25, hag_q75=10 ** q75,
               h_iqr=(r.loc["lg_h_tx", "coef"] + r.loc["lg_h_rx", "coef"]) * (q75 - q25),
               h_iqr_se=np.sqrt(V1[i, i] + V1[j, j] + 2 * V1[i, j]) * (q75 - q25))
    out["h_models"] = t1[t1["term"].str.contains("_model_")]
    out["h_models_wald_p_tx"], _ = wald(t1, V1, "tx_model_")

    # The same designs as probits of "link median above the limit": robust to the shape of the SNR tail.
    pb = {}
    X, names = _design(P, ["lg_d", "lg_d_summer"])
    t, V = _fit_probit(P, X, names)
    t.to_csv(OUT / "pooled_probit_g4.csv", index=False)
    r = t.set_index("term")
    i, j = names.index("lg_d"), names.index("lg_d_summer")
    pb.update(b_autumn=r.loc["lg_d", "coef"], b_autumn_se=r.loc["lg_d", "se"], db_summer=r.loc["lg_d_summer", "coef"],
              db_summer_se=r.loc["lg_d_summer", "se"], db_summer_p=r.loc["lg_d_summer", "p"],
              b_summer=r.loc["lg_d", "coef"] + r.loc["lg_d_summer", "coef"],
              b_summer_se=np.sqrt(V[i, i] + V[j, j] + 2 * V[i, j]))
    pb["models"] = t[t["term"].str.contains("_model_")]
    pb["models_wald_p_tx"], pb["models_k_tx"] = wald(t, V, "tx_model_")
    pb["models_wald_p_rx"], pb["models_k_rx"] = wald(t, V, "rx_model_")
    X, names = _design(P, ["lg_d", "lg_d_summer"], models=False, classes=True)
    t, V = _fit_probit(P, X, names)
    t.to_csv(OUT / "pooled_probit_classes.csv", index=False)
    pb["classes"] = t.set_index("term")
    X, names = _design(P, cols, models=False)
    t, V = _fit_probit(P, X, names)
    t.to_csv(OUT / "pooled_probit_platform.csv", index=False)
    pb["platform"] = t.set_index("term").loc[["tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket"]]
    pb["platform_equiv"] = {k: equiv(t, k) for k in pb["platform"].index}
    X, names = _design(H, ["lg_d", "lg_d_summer", "lg_h_tx", "lg_h_rx"])
    t, V = _fit_probit(H, X, names)
    t.to_csv(OUT / "pooled_probit_g1_height.csv", index=False)
    r = t.set_index("term")
    i, j = names.index("lg_h_tx"), names.index("lg_h_rx")
    both = r.loc["lg_h_tx", "coef"] + r.loc["lg_h_rx", "coef"]
    pb.update(h_b=r.loc["lg_d", "coef"], h_tx=r.loc["lg_h_tx", "coef"], h_tx_se=r.loc["lg_h_tx", "se"],
              h_tx_p=r.loc["lg_h_tx", "p"], h_rx=r.loc["lg_h_rx", "coef"], h_rx_se=r.loc["lg_h_rx", "se"],
              h_both=both, h_both_se=np.sqrt(V[i, i] + V[j, j] + 2 * V[i, j]),
              h_both_equiv=10 ** (both / r.loc["lg_d", "coef"]))
    pb["h_models"] = t[t["term"].str.contains("_model_")]
    pb["h_models_wald_p_tx"], _ = wald(t, V, "tx_model_")
    out["probit"] = pb
    return out


def summarize(results):
    fmt, fci = pr.fmt, pr.fmt_ci
    rows = []
    for R in results:
        r1, r2, r4, r5, r6, ov = R["r1"], R["r2"], R["r4"], R["r5"], R["r6"], R["ov"]
        pocket, pocket_se = _coef(r4, "tx_model_HELTEC_MESH_POCKET")
        techo, techo_se = _coef(r4, "tx_model_T_ECHO")
        v4rx, v4rx_se = _coef(r4, "rx_model_HELTEC_V4")
        rows.append(dict(
            name=R["name"], label=R["label"], month=R["t0"].strftime("%m"), days=(R["t1"] - R["t0"]).total_seconds() / 86400,
            packets=ov["mqtt_records"], gateways=ov["gateways"], n_pk=r4.get("n_pk"), n_pk_direct=r4.get("n_pk_direct"),
            n_cens=r4.get("n_cens", np.nan), n_cens_se=r4.get("n_cens_se", np.nan), sigma_cens=r4.get("sigma_cens", np.nan),
            probit_b=r4.get("probit_b", np.nan), probit_b_se=r4.get("probit_b_se", np.nan),
            sigma_nir6=r4.get("sigma_at_nir6", np.nan), n_above=r4.get("n_pk_pairs_linked", np.nan),
            n_pairs=r4.get("n_pk_pairs", np.nan),
            h_iqr=r4.get("cens_h_iqr", np.nan), h_iqr_se=r4.get("cens_h_iqr_se", np.nan),
            hw_range=r4.get("cens_hw_range_tx", np.nan),
            pocket=pocket, pocket_se=pocket_se, techo=techo, techo_se=techo_se, v4rx=v4rx, v4rx_se=v4rx_se,
            r2_cv=r2.get("r2_cv", np.nan), pairs=r2.get("n_pairs_gc", np.nan), v4_v3_q=r2.get("v4_minus_v3", np.nan),
            v4_offset=r5.get("v4_offset", np.nan), noise_base=r5.get("noise_median_base", np.nan),
            excess=r5.get("excess_median_base", np.nan), noise_10km=r5.get("noise_per_10km", np.nan),
            gini=r6.get("gini_tr", np.nan), top10=r6.get("top10_tr", np.nan), gini_mqtt=r6.get("gini_mqtt", np.nan),
            top10_mqtt=r6.get("top10_mqtt", np.nan), lcc_bb=r6.get("lcc_rel_10", np.nan),
            lcc_rand=r6.get("lcc_rand_10", np.nan),
            **{f"zone_n::{k.split('::')[1]}": v for k, v in r4.items() if k.startswith("n_cens_zone::")},
        ))
    T = pd.DataFrame(rows)
    T.drop(columns=["name"]).to_csv(OUT / "periods_table.csv", index=False)

    L = []
    w = L.append
    w("# НИР7 — гипотезы по периодам июнь–октябрь 2026\n")
    w(f"Сформировано {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC (`analysis/periods.py`). Данные: архивные дампы "
      "ONEmesh (`msh/RU/MSK`) и наш сборщик; шлюзы LongFast исключены. Подробности по каждому периоду — "
      "`<период>/summary.md`.\n")
    w("| период | суток | пакетов (LoRa) | шлюзов | пакетов в цензур. модели (прямых) |\n|---|---|---|---|---|")
    th = lambda x: f"{int(x or 0):,}".replace(",", "\u202f")  # noqa: E731  thousands with a narrow space
    for r in rows:
        w(f"| {r['label']} | {fmt(r['days'])} | {th(r['packets'])} | {r['gateways']} | "
          f"{th(r['n_pk'])} ({th(r['n_pk_direct'])}) |")

    def table(title, cols):
        w(f"\n## {title}\n")
        w("| период | " + " | ".join(h for h, _ in cols) + " |\n|---|" + "---|" * len(cols))
        for r in rows:
            w(f"| {r['label']} | " + " | ".join(f(r) for _, f in cols) + " |")

    pm = lambda k, s, nd=1: (lambda r: f"{fmt(r.get(k, np.nan), nd)} ± {fmt(r.get(s, np.nan), nd)}")  # noqa: E731
    one = lambda k, nd=1, mul=1: (  # noqa: E731
        lambda r: fmt(r.get(k) * mul if pd.notna(r.get(k, np.nan)) else np.nan, nd))

    table("Г4. Затухание (цензурированная модель MQTT)",
          [("пар (медиана выше порога)", lambda r: f"{fmt(r['n_pairs'], 0)} ({fmt(r['n_above'], 0)})"),
           ("пробит: наклон на декаду, σ-ед.", pm("probit_b", "probit_b_se", 2)), ("σ при n = 2,08, дБ", one("sigma_nir6")),
           ("Тобит: n ± SE", pm("n_cens", "n_cens_se", 2)), ("Тобит: σ, дБ", one("sigma_cens"))]
          + [(f"n, {z}", one(f"zone_n::{z}", 2)) for z in ("центр (<7 км)", "середина (7–15 км)", "периферия (>15 км)")
             if f"zone_n::{z}" in T])
    m, se, p = pooled(T["n_cens"], T["n_cens_se"])
    d, dse, dp = season_contrast(rows, "n_cens", "n_cens_se")
    w(f"\nСреднее по периодам: **n = {fmt(m, 2)} ± {fmt(se, 2)}** (НИР6: 2,08); различие между периодами — "
      f"Q-тест Кокрена {pr.p_txt(p)}. Лето − осень: {fmt(d, 2)} ± {fmt(dse, 2)} ({pr.p_txt(dp)}).")
    w(f"Средняя σ: {fmt(T['sigma_cens'].mean())} дБ (НИР6: 3,57 дБ).")
    m, se, p = pooled(T["probit_b"], T["probit_b_se"])
    w(f"Пробит (устойчивая часть модели): наклон {fmt(m, 2)} ± {fmt(se, 2)} σ-ед. на декаду расстояния, Q-тест "
      f"{pr.p_txt(p)}; при n = 2,08 это σ = {fmt(-20.8 / m)} дБ. Тобит отдельно n и σ определяет неустойчиво: выше "
      "порога лишь ~1 % пар.")

    table("Г1. Высота против модели устройства (цензурированная модель)",
          [("высота Q25→Q75 на обоих концах, дБ", pm("h_iqr", "h_iqr_se")), ("размах моделей передатчика, дБ", one("hw_range"))])
    m, se, p = pooled(T["h_iqr"], T["h_iqr_se"])
    w(f"\nСреднее: эффект высоты **{fmt(m)} ± {fmt(se)} дБ** против среднего размаха моделей "
      f"{fmt(T['hw_range'].mean())} дБ; Q-тест {pr.p_txt(p)}.")

    table("Г3. Карманные устройства как передатчик (относительно Heltec V3), дБ",
          [("MeshPocket", pm("pocket", "pocket_se")), ("T-Echo", pm("techo", "techo_se")),
           ("Heltec V4 как приёмник", pm("v4rx", "v4rx_se"))])
    for key, nm in (("pocket", "MeshPocket"), ("techo", "T-Echo")):
        m, se, p = pooled(T[key], T[f"{key}_se"])
        d, dse, dp = season_contrast(rows, key, f"{key}_se")
        w(f"\n{nm}: среднее **{fmt(m)} ± {fmt(se)} дБ** (Q-тест {pr.p_txt(p)}); лето − осень {fmt(d)} ± {fmt(dse)} "
          f"({pr.p_txt(dp)}).")

    table("Г2. Асимметрия линий", [("пар в компоненте", lambda r: fmt(r["pairs"], 0)), ("R² вне выборки", one("r2_cv", 2)),
                                   ("V4 − V3 по q, дБ", one("v4_v3_q"))])
    table("Г5. Шум на шлюзах", [("сдвиг RSSI V4, дБ", one("v4_offset")), ("медиана шума (не V4), дБм", one("noise_base")),
                               ("над kTB+NF, дБ", one("excess")), ("на 10 км от центра, дБ", one("noise_10km"))])

    # Г6: concentration and persistence of the backbone across periods.
    table("Г6. «Хребет»", [("Джини (трассировки)", one("gini", 2)), ("топ-10 %, %", one("top10", 0, 100)),
                          ("Джини (MQTT)", one("gini_mqtt", 2)), ("ЛКК после −10 % хребта / случайно, %",
                                                                 lambda r: f"{fmt(100 * r['lcc_bb'], 0)} / {fmt(100 * r['lcc_rand'], 0)}")])
    counts = [R["r6"].get("_relay_counts") for R in results]
    jac = [jaccard_top(a, b) for a, b in zip(counts[:-1], counts[1:]) if a is not None and b is not None]
    if jac:
        w(f"\nУстойчивость «хребта»: доля общих узлов в топ-10 % соседних периодов (Жаккар) — "
          + ", ".join(fmt(j, 2) for j in jac) + ".")

    # Pooled models across periods.
    po = pooled_models(results)
    w("\n## Объединённые модели по всем периодам\n")
    w(f"Цензурированная модель по линиям на всех периодах сразу: {po['n_pairs']} пар отправитель–шлюз "
      f"({po['n_linked']} с медианой SNR выше порога), {po['n_nodes']} узлов; сдвиг уровня для каждого периода, "
      "общий наклон с поправкой на лето, ошибки кластеризованы по физическим узлам (отправитель и шлюз).\n")
    pb = po["probit"]
    pn = {"tx_nrf52": "передатчик на nRF52", "rx_nrf52": "приёмник на nRF52", "tx_pocket": "передатчик карманный",
          "rx_pocket": "приёмник карманный"}
    w("**Пробит «медиана SNR линии выше порога»** (устойчивая часть цензурированной модели; коэффициенты в долях σ, "
      "эффект как эквивалентное изменение расстояния 10^(γ/b)):\n")
    w(f"- **Г4.** Наклон осенью b = **{fmt(pb['b_autumn'], 2)} ± {fmt(pb['b_autumn_se'], 2)}**, летом "
      f"**{fmt(pb['b_summer'], 2)} ± {fmt(pb['b_summer_se'], 2)}** (разница {fmt(pb['db_summer'], 2)} ± "
      f"{fmt(pb['db_summer_se'], 2)}, {pr.p_txt(pb['db_summer_p'])}). b = −10 n / σ: при n = 2,08 σ = "
      f"{fmt(-20.8 / pb['b_autumn'])} дБ осенью; при σ = 3,57 дБ (НИР6) n = {fmt(-pb['b_autumn'] * 3.57 / 10, 2)}.")
    w("- **Платформа и форм-фактор:** " + "; ".join(
        f"{pn[t]} {fmt(r['coef'], 2)} ± {fmt(r['se'], 2)} ({pr.p_txt(r['p'])}; ×{fmt(pb['platform_equiv'][t], 2)} "
        "расстояния)" for t, r in pb["platform"].iterrows()) + ".")
    pc = pb["classes"]
    if "tx_hw_class_pocket" in pc.index:
        w(f"- **Г3.** Карманные как передатчик {fmt(pc.loc['tx_hw_class_pocket', 'coef'], 2)} ± "
          f"{fmt(pc.loc['tx_hw_class_pocket', 'se'], 2)} ({pr.p_txt(pc.loc['tx_hw_class_pocket', 'p'])}), как приёмник "
          f"{fmt(pc.loc['rx_hw_class_pocket', 'coef'], 2)} ± {fmt(pc.loc['rx_hw_class_pocket', 'se'], 2)} "
          f"({pr.p_txt(pc.loc['rx_hw_class_pocket', 'p'])}).")
    w(f"- **Г1.** lg h передатчика {fmt(pb['h_tx'], 2)} ± {fmt(pb['h_tx_se'], 2)} ({pr.p_txt(pb['h_tx_p'])}), приёмника "
      f"{fmt(pb['h_rx'], 2)} ± {fmt(pb['h_rx_se'], 2)}; декада высоты на обоих концах = ×"
      f"{fmt(pb['h_both_equiv'], 2)} расстояния. Модели передатчика в той же модели: Вальд "
      f"{pr.p_txt(pb['h_models_wald_p_tx'])}; без высот (все линии) — передатчик {pr.p_txt(pb['models_wald_p_tx'])}, "
      f"приёмник {pr.p_txt(pb['models_wald_p_rx'])}.\n")
    w("**Тобит (шкала в дБ; неустойчив к спецификации, см. отчёт):**\n")
    w(f"- **Г4.** n осенью (сен–окт) = **{fmt(po['n_autumn'], 2)} ± {fmt(po['n_autumn_se'], 2)}**, летом (июн–авг) = "
      f"**{fmt(po['n_summer'], 2)} ± {fmt(po['n_summer_se'], 2)}**; разница {fmt(po['dn_summer'], 2)} ± "
      f"{fmt(po['dn_summer_se'], 2)} ({pr.p_txt(po['dn_summer_p'])}). σ между линиями {fmt(po['sigma'])} дБ "
      "(НИР6: n = 2,08, σ = 3,57 дБ).")
    w(f"- **Г1.** Линий с высотой обоих концов {po['h_pairs']} ({po['h_linked']} с медианой SNR выше порога). lg h передатчика "
      f"{fmt(po['h_tx'])} ± {fmt(po['h_tx_se'])}, приёмника {fmt(po['h_rx'])} ± {fmt(po['h_rx_se'])} дБ/декаду; подъём "
      f"обоих концов {fmt(po['hag_q25'], 0)} → {fmt(po['hag_q75'], 0)} м: **{fmt(po['h_iqr'])} ± {fmt(po['h_iqr_se'])} дБ**. "
      f"Модели передатчика в той же модели: совместный тест Вальда {pr.p_txt(po['h_models_wald_p_tx'])}; поправки — "
      + "; ".join(f"{c.SHORT.get(t.split('_model_')[1], t)} {fmt(r.coef)} {fci(r.ci_lo, r.ci_hi)}"
                  for t, r in zip(po["h_models"]["term"], po["h_models"].itertuples()) if t.startswith("tx_")) + ".")
    w(f"- **Модели устройств** (все линии, без высот): совместный тест Вальда для передатчика "
      f"{pr.p_txt(po['models_wald_p_tx'])} ({po['models_k_tx']} моделей), для приёмника {pr.p_txt(po['models_wald_p_rx'])}; "
      + "; ".join(f"{c.SHORT.get(t.split('_model_')[1], t)} как {'передатчик' if t.startswith('tx') else 'приёмник'} "
                  f"{fmt(r.coef)} {fci(r.ci_lo, r.ci_hi)}" for t, r in zip(po["t3_models"]["term"], po["t3_models"].itertuples()))
      + ".")
    if "pocket_tx" in po:
        w(f"- **Г3.** Карманные устройства (MeshPocket, T1000-E, T-Echo и др.; {po['pocket_nodes']} узлов, "
          f"{po['pocket_pairs']} пар, {po['pocket_linked']} с медианой SNR выше порога) относительно плат с внешней антенной: как "
          f"передатчик **{fmt(po['pocket_tx'])} ± {fmt(po['pocket_tx_se'])} дБ** ({pr.p_txt(po['pocket_tx_p'])})"
          + (f", как приёмник {fmt(po['pocket_rx'])} ± {fmt(po['pocket_rx_se'])} дБ ({pr.p_txt(po['pocket_rx_p'])})"
             if "pocket_rx" in po else "") + ".")
    pf = po["platform"]
    nm = {"tx_nrf52": "передатчик на nRF52", "rx_nrf52": "приёмник на nRF52", "tx_pocket": "передатчик карманный",
          "rx_pocket": "приёмник карманный"}
    w(f"- **Платформа и форм-фактор раздельно** (база — плата на ESP32 с внешней антенной; шлюзов на nRF52 "
      f"{po['n_rx_nrf52']}, на ESP32 {po['n_rx_esp32']}): " + "; ".join(
          f"{nm[t]} {fmt(r['coef'])} ± {fmt(r['se'])} дБ ({pr.p_txt(r['p'])})" for t, r in pf.iterrows()) + ".")
    w("\nТаблицы: `pooled_g4.csv`, `pooled_g1_height.csv`, `pooled_g3_classes.csv`, `pooled_platform.csv`; пробит — "
      "`pooled_probit_*.csv`.")

    # Figure: n and the pocket penalty by period.
    pr.style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(T))
    axs[0].errorbar(x, T["probit_b"], yerr=1.96 * T["probit_b_se"], fmt="o", color=pr.BLUE, ms=6, capsize=3, lw=1.5,
                    label="b, 95 % ДИ")
    axs[0].axhline(-20.8 / 3.57, color=pr.AQUA, ls="--", lw=1.5, label="НИР6: −10·2,08/3,57 = −5,8")
    axs[0].set_ylabel("наклон пробита b, σ на декаду")
    axs[0].set_title("а) Г4: убывание вероятности линии по периодам", fontsize=10, loc="left")
    axs[0].legend(loc="best", fontsize=8)
    axs[0].set_xticks(x, T["label"].str.replace(".2026", "", regex=False), rotation=20, fontsize=8)
    pf = po["probit"]["platform"]
    labels = {"tx_nrf52": "nRF52\nпередатчик", "rx_nrf52": "nRF52\nприёмник", "tx_pocket": "карманный\nпередатчик",
              "rx_pocket": "карманный\nприёмник"}
    for i, (t, r) in enumerate(pf.iterrows()):
        col, mk = (pr.BLUE, "o") if t.startswith("tx") else (pr.ORANGE, "s")
        axs[1].errorbar([i], [r["coef"]], yerr=[[r["coef"] - r["ci_lo"]], [r["ci_hi"] - r["coef"]]], fmt=mk, color=col,
                        ms=7, capsize=3, lw=1.5)
    axs[1].axhline(0, color=pr.MUTED, lw=1)
    axs[1].set_xticks(range(len(pf)), [labels[t] for t in pf.index], fontsize=8)
    axs[1].set_xlim(-0.6, len(pf) - 0.4)
    axs[1].set_ylabel("Δ индекса пробита, доли σ")
    axs[1].set_xlabel("база сравнения — плата на ESP32 с внешней антенной", fontsize=8, color=pr.MUTED)
    axs[1].set_title("б) Г3: платформа и форм-фактор (все периоды, 95 % ДИ)", fontsize=10, loc="left")
    fig.savefig(OUT / "fig_periods.png")
    plt.close(fig)
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", help="period folder names (default: all in data/derived)")
    args = ap.parse_args()
    names = args.only or sorted(p.name for p in c.DERIVED.iterdir() if (p / "meta.json").exists())
    names = sorted(names, key=lambda n: (n == "collector", n))  # dumps by date, ours last
    pr.style()
    results = [run_period(n) for n in names]
    if len(results) > 1:
        summarize(results)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
