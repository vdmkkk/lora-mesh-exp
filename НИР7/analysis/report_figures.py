"""Figures and numbers for the НИР7 report (results/report/), built from the period results.

    python -m analysis.periods            # first: results/periods/ and data/derived/pooled_pairs.parquet
    python -m analysis.report_figures     # -> results/report/fig_*.png, report_numbers.json

Figures carry no titles: captions live in the report (build_nir7.py).
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from meshtastic.protobuf import mesh_pb2  # noqa: E402
from scipy import stats  # noqa: E402

from . import common as c  # noqa: E402
from . import periods as per  # noqa: E402
from . import primary as pr  # noqa: E402

PER = c.RESULTS / "periods"
OUT = c.RESULTS / "report"
SNAPSHOT = "20261016_2139"  # map state at the start of our collection (first full snapshot)
BLUE, ORANGE, AQUA, INK, MUTED = pr.BLUE, pr.ORANGE, pr.AQUA, pr.INK, pr.MUTED
VIOLET = "#7b5cc4"
PERIOD_COLORS = ["#1b5e20", "#43a047", "#9ccc65", "#ef6c00", "#c62828", "#6a1b9a"]
fmt = pr.fmt


def periods():
    """Period folders in chronological order with their numbers.json."""
    names = sorted((p.name for p in PER.iterdir() if (p / "numbers.json").exists()),
                   key=lambda n: (n == "collector", n))
    return [(n, json.loads((PER / n / "numbers.json").read_text(encoding="utf-8"))) for n in names]


def short_label(label):
    return label.replace(".2026", "")


def wilson(k, n, z=1.96):
    centre = (k + z ** 2 / 2) / (n + z ** 2)
    half = z * np.sqrt(k * (n - k) / n + z ** 2 / 4) / (n + z ** 2)
    return centre - half, centre + half


# ---------------------------------------------------------------- 1. pipeline

def fig_pipeline(num):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fc", ec=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.1))

    # row 1: the network and its public data path
    node_label = num.get("pipeline_node_label", "Узлы Meshtastic\nМосквы (~1,6 тыс.,\nMEDIUM_FAST)")
    box(1, 44, 21, 12, node_label)
    gateway_range = num.get("pipeline_gateway_range", "130–220")
    box(27, 44, 21, 12, f"MQTT-шлюзы\n({gateway_range} за период):\nкопия пакета + SNR, RSSI")
    box(53, 44, 21, 12, "Брокер ONEmesh\nmsh/RU/MSK\n(~2,3 пакета/с)")
    box(77, 50, 22, 8, "Архив ONEmesh:\n5 дампов, 12.06–16.10", fc="#fdf0ea", ec=ORANGE)
    collector_label = num.get("pipeline_collector_label", "с 16.10")
    box(77, 38.5, 22, 8, f"Собственный\nсборщик ({collector_label})", fc="#fdf0ea", ec=ORANGE)
    arrow(22.6, 50, 26.4, 50)
    arrow(48.6, 50, 52.4, 50)
    arrow(74.6, 51, 77.4, 54)
    arrow(74.6, 49, 77.4, 42.5)
    # row 2: processing
    box(66, 18, 33, 12, "Импорт: только заголовки и служебные\nполя, отбор радиоприёма (LoRa),\nдедупликация, анонимизация → parquet")
    arrow(88.5, 37.8, 84, 30.7)
    box(33, 18, 28, 12, f"Атрибуты узлов: модель,\nплатформа, координаты,\nвысота (SRTM), подвижность")
    arrow(65.4, 24, 61.6, 24)
    box(1, 18, 27, 12, "Модели Г1–Г6 по 6 периодам\n+ объединённые модели\n(цензурированная модель линии)")
    arrow(32.4, 24, 28.6, 24)
    # row 3: outputs
    box(1, 1, 30, 10, "Прогноз: поправки железа,\nзатухание, шум, «хребет»", fc="#eaf7f1", ec=AQUA)
    box(36, 1, 30, 10, "Рекомендации по аппаратной\nконфигурации узла", fc="#eaf7f1", ec=AQUA)
    box(71, 1, 28, 10, "Границы применимости\nи прогнозы для НИР8", fc="#eaf7f1", ec=AQUA)
    arrow(14.5, 17.4, 14.5, 11.6)
    arrow(31.6, 6, 35.4, 6)
    arrow(66.6, 6, 70.4, 6)
    fig.savefig(OUT / "fig_pipeline.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2. the network

def fig_network(num, snapshot_path=None):
    snapshot_path = Path(snapshot_path) if snapshot_path else c.RAW / "onemesh" / "full" / SNAPSHOT / "nodes.json"
    snapshot_time = datetime.strptime(snapshot_path.parent.name, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
    # Capture folders have minute precision: use the end of that minute for the 24h window.
    window_end = snapshot_time + timedelta(minutes=1)
    nodes = pd.DataFrame(json.loads(snapshot_path.read_text(encoding="utf-8")))
    nodes["model"] = nodes["hardware_model"].map(lambda v: c.enum_name(mesh_pb2.HardwareModel, v) if pd.notna(v) else None)
    cnt = nodes["model"].fillna("UNSET").value_counts()
    num["snapshot_nodes"] = len(nodes)
    num["snapshot_models"] = {k: int(v) for k, v in cnt.items()}
    num["snapshot_source"] = str(snapshot_path.relative_to(c.ROOT))
    num["snapshot_utc"] = snapshot_time.isoformat()
    num["snapshot_activity_window_start_utc"] = (window_end - timedelta(days=1)).isoformat()
    num["snapshot_activity_window_end_utc"] = window_end.isoformat()
    updated = pd.to_datetime(nodes["updated_at"], utc=True, errors="coerce")
    num["snapshot_nodes_updated_24h"] = int(updated.between(
        window_end - timedelta(days=1), window_end, inclusive="left").sum())
    top = [m for m in c.MAIN_MODELS if m in cnt.index]
    rest = cnt.drop(top).sum()
    num["snapshot_unknown_models"] = int(cnt.get("UNSET", 0))
    share_main = cnt[top].sum() / cnt.drop([x for x in ("UNSET",) if x in cnt.index]).sum()
    num["share_main_models"] = float(share_main)
    lat, lon = nodes["latitude"] / 1e7, nodes["longitude"] / 1e7
    ok = lat.between(54, 57.5) & lon.between(35, 40.5)
    x = (lon[ok] - c.CENTER[1]) * 111.32 * np.cos(np.radians(c.CENTER[0]))
    y = (lat[ok] - c.CENTER[0]) * 110.57
    num["snapshot_nodes_coords"] = int(ok.sum())
    d = np.hypot(x, y)
    num["zone_counts"] = {"center": int((d < 7).sum()), "middle": int(((d >= 7) & (d <= 15)).sum()),
                          "periphery": int((d > 15).sum())}

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axs[0]
    labels = [c.SHORT[m] for m in top] + ["прочие/неизв."]
    vals = [cnt[m] for m in top] + [rest]
    cols = [ORANGE if m in c.POCKET else (VIOLET if m in c.NRF52 else BLUE) for m in top] + ["#9e9e9e"]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 8, i, str(v), va="center", fontsize=8, color=INK)
    ax.set_xlabel("число узлов")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="плата, ESP32"), Patch(color=VIOLET, label="плата, nRF52"),
                       Patch(color=ORANGE, label="карманное, nRF52")], loc="center right", fontsize=7.5)
    ax.set_title("а)", loc="left", fontsize=10)
    ax = axs[1]
    hb = ax.hexbin(x, y, gridsize=34, extent=(-45, 45, -45, 45), mincnt=1, cmap="Blues", bins="log", lw=0.2)
    for r, lab in ((7, "7 км"), (15, "15 км")):
        ax.add_patch(Circle((0, 0), r, fill=False, ec=ORANGE, lw=1.2, ls="--"))
        ax.text(0, r + 1.2, lab, color=ORANGE, fontsize=8, ha="center")
    ax.set_xlim(-45, 45)
    ax.set_ylim(-45, 45)
    ax.set_aspect("equal")
    ax.set_xlabel("восток, км от центра")
    ax.set_ylabel("север, км от центра")
    cb = fig.colorbar(hb, ax=ax, shrink=0.85)
    cb.set_label("узлов в ячейке", fontsize=8)
    ax.set_title("б)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_network.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 3. synthetic check of the censored design

def simulate(rng, d_pool, n_true, a=-20.0, sigma=13.0, m=6000, pk_sd=2.5, loss=0.06, lo=-16.0, hi=10.0):
    """Sender-gateway links with known path loss, observed the way MQTT shows them.

    Distances are drawn from the real pairs; each link sends 20-120 packets; a copy is decoded directly
    if its SNR is above the limit (and is not lost to a collision); the SNR estimate saturates at hi.
    """
    d = rng.choice(d_pool, m)
    link = a - 10 * n_true * np.log10(d) + rng.normal(0, sigma, m)
    npk = rng.integers(20, 121, m)
    k, med_dec, med_all = np.zeros(m, int), np.full(m, np.nan), np.full(m, lo)
    for t in range(m):
        s = link[t] + rng.normal(0, pk_sd, npk[t])
        dec = (s > lo) & (rng.random(npk[t]) > loss)
        k[t] = dec.sum()
        if k[t]:
            med_dec[t] = np.median(np.minimum(s[dec], hi))
            v = np.sort(np.where(dec, np.minimum(s, hi), -np.inf))[::-1][int(np.ceil(npk[t] / 2)) - 1]
            med_all[t] = max(v, lo)
    return pd.DataFrame({"d": d, "link": link, "k": k, "med_dec": med_dec, "med_all": med_all})


def tobit_n(y, d, lo=-16.0, hi=10.0):
    y = np.clip(y, lo, hi)
    X = np.column_stack([np.ones(len(d)), np.log10(d)])
    b, sg, _, _ = pr.tobit2(y, y <= lo, y >= hi, X, lo, hi)
    return -b[1] / 10, sg


def estimators(S, lo=-16.0):
    obs = S[S["k"] > 0]
    naive = -np.polyfit(np.log10(obs["d"]), obs["med_dec"], 1)[0] / 10
    n_dec, s_dec = tobit_n(np.where(S["k"] > 0, S["med_dec"], lo), S["d"].to_numpy())
    n_all, s_all = tobit_n(S["med_all"].to_numpy(), S["d"].to_numpy())
    return dict(naive=naive, dec=n_dec, s_dec=s_dec, all=n_all, s_all=s_all, linked=(S["k"] > 0).mean())


def fig_synthetic(num):
    d_pool = pd.read_parquet(c.DERIVED / "pooled_pairs.parquet")["d_km"].to_numpy()
    rng = np.random.default_rng(2026)
    rows = []
    for n_true, a in ((2.0, -20.0), (3.0, -10.0)):
        for _ in range(20):
            rows.append(dict(n_true=n_true, **estimators(simulate(rng, d_pool, n_true, a=a))))
    R = pd.DataFrame(rows)
    g = R.groupby("n_true").agg(["mean", "std"])
    num["synthetic"] = {f"{k:.1f}": {f"{a}_{b}": float(v) for (a, b), v in row.items()} for k, row in g.iterrows()}

    S = simulate(np.random.default_rng(5), d_pool, 3.0, a=-10.0)
    e = estimators(S)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    sub = S.sample(2500, random_state=1)
    hid = sub["k"] == 0
    ax.scatter(sub.loc[hid, "d"], sub.loc[hid, "link"], s=4, color="#c9c9c9", lw=0, label="линия без прямых копий")
    ax.scatter(sub.loc[~hid, "d"], sub.loc[~hid, "med_dec"], s=7, color=BLUE, lw=0, alpha=0.85,
               label="есть прямые копии (медиана их SNR)")
    dd = np.logspace(np.log10(0.3), np.log10(100), 50)
    obs = S[S["k"] > 0]
    pn = np.polyfit(np.log10(obs["d"]), obs["med_dec"], 1)
    ax.plot(dd, -10 - 30 * np.log10(dd), color=INK, lw=1.5, label="истинная зависимость, n = 3,0")
    ax.plot(dd, np.polyval(pn, np.log10(dd)), color=ORANGE, lw=1.8, ls="--", label=f"МНК по наблюдаемым: n = {fmt(e['naive'], 2)}")
    ax.axhline(-16, color=MUTED, lw=1, ls=":")
    ax.text(0.32, -14.8, "порог −16 дБ", fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_ylim(-80, 25)
    ax.set_xlabel("расстояние, км")
    ax.set_ylabel("SNR линии, дБ")
    ax.legend(loc="lower left", fontsize=6.8)
    ax.set_title("а)", loc="left", fontsize=10)
    ax = axs[1]
    pos = np.arange(2)
    for key, col, lab, off in (("naive", ORANGE, "МНК по наблюдаемым линиям", -0.2),
                               ("dec", VIOLET, "цензурир., медиана прямых копий", 0.0),
                               ("all", BLUE, "цензурир., медиана всех копий", 0.2)):
        ax.errorbar(pos + off, g[(key, "mean")], yerr=1.96 * g[(key, "std")], fmt="o", color=col, ms=5, capsize=3,
                    label=lab)
    ax.scatter(pos, g.index, marker="_", s=300, color=INK, lw=2, label="истинное n", zorder=3)
    ax.set_xticks(pos, [f"истинное n = {fmt(v, 1)}" for v in g.index], fontsize=8)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 4.6)
    ax.set_ylabel("оценка показателя n")
    ax.legend(loc="upper left", fontsize=6.6, markerscale=0.7)
    ax.set_title("б)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_synthetic.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 4. Г4

N_REF = pr.NIR6["n"]  # effects in sigma units are shown in dB at n = 2.08: x sigma* = -10 n / b


def load_pairs():
    P = pd.read_parquet(c.DERIVED / "pooled_pairs.parquet")
    for sd in ("tx", "rx"):
        P[f"{sd}_nrf52"] = (P[f"{sd}_platform"] == "nrf52").astype(float)
        P[f"{sd}_pocket"] = (P[f"{sd}_hw_class"] == "pocket").astype(float)
        P[f"{sd}_other_platform"] = (P[f"{sd}_platform"] == "other").astype(float)
    return P


def sensitivity(num, P):
    """Probit slope vs Tobit (n, sigma) under alternative samples: which part of the model is stable."""
    H = P.dropna(subset=["tx_hag_m", "rx_hag_m"])
    specs = [("все пары (основной расчёт)", P), ("расстояние ≤ 30 км", P[P["d_km"] <= 30]),
             ("расстояние ≤ 15 км", P[P["d_km"] <= 15]), ("≥ 50 пакетов на пару", P[P["n"] >= 50]),
             ("известна высота обоих концов", H)]
    rows = []
    for lab, S in specs:
        S = S.reset_index(drop=True)
        X, names = per._design(S, ["lg_d", "lg_d_summer"])
        tp, _ = pr.link_probit(S, X, names)
        tt, _, sg = per._fit(S, X, names)
        bp, bt = tp.set_index("term").loc["lg_d"], tt.set_index("term").loc["lg_d"]
        Xp, names_p = per._design(S, ["lg_d", "lg_d_summer", "tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket",
                                      "tx_other_platform", "rx_other_platform"], models=False)
        pf = pr.link_probit(S, Xp, names_p)[0].set_index("term")
        rows.append(dict(spec=lab, pairs=len(S), above=int(S["direct"].sum()), b=float(bp["coef"]), b_se=float(bp["se"]),
                         n_tobit=float(-bt["coef"] / 10), n_tobit_se=float(bt["se"] / 10), sigma_tobit=float(sg),
                         nrf52_tx=float(pf.loc["tx_nrf52", "coef"]), nrf52_tx_se=float(pf.loc["tx_nrf52", "se"]),
                         pocket_tx=float(pf.loc["tx_pocket", "coef"]), pocket_tx_se=float(pf.loc["tx_pocket", "se"])))
    num["sensitivity"] = rows


def fig_g4(num, P):
    T = pd.read_csv(PER / "periods_table.csv", dtype={"month": str})
    X, names = per._design(P, ["lg_d", "lg_d_summer"])
    tab, V = pr.link_probit(P, X, names)
    r = tab.set_index("term")
    b_aut, b_aut_se = r.loc["lg_d", "coef"], r.loc["lg_d", "se"]
    i, j = names.index("lg_d"), names.index("lg_d_summer")
    b_sum, b_sum_se = b_aut + r.loc["lg_d_summer", "coef"], np.sqrt(V[i, i] + V[j, j] + 2 * V[i, j])
    sig_star = -10 * N_REF / b_aut
    num.update(b_autumn=float(b_aut), b_autumn_se=float(b_aut_se), b_summer=float(b_sum), b_summer_se=float(b_sum_se),
               db_summer_p=float(r.loc["lg_d_summer", "p"]), sigma_star=float(sig_star),
               sigma_star_ci=[float(-10 * N_REF / (b_aut - 1.96 * b_aut_se)), float(-10 * N_REF / (b_aut + 1.96 * b_aut_se))],
               n_at_nir6_sigma=float(-b_aut * pr.NIR6["sigma"] / 10), summer_ratio=float(b_sum / b_aut))
    num["pooled_pairs"] = int(len(P))
    num["pooled_linked"] = int(P["direct"].sum())
    num["pooled_any_direct"] = int(P["linked"].sum())
    num["pooled_packets"] = int(P["n"].sum())
    num["pooled_packets_direct"] = int(P["k"].sum())
    num["pooled_nodes"] = int(len(set(P["tx"]) | set(P["rx"])))
    num["pooled_tx"], num["pooled_rx"] = int(P["tx"].nunique()), int(P["rx"].nunique())
    num["pooled_dist_median_km"] = float(P["d_km"].median())

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axs[0]
    x = np.arange(len(T))
    summer = T["month"].isin(per.SUMMER).to_numpy()
    for sel, col, lab in ((summer, AQUA, "лето (июнь–август)"), (~summer, BLUE, "осень (сентябрь–октябрь)")):
        ax.errorbar(x[sel], T.loc[sel, "probit_b"], yerr=1.96 * T.loc[sel, "probit_b_se"], fmt="o", color=col, ms=6,
                    capsize=3, label=lab)
    ax.axhspan(b_aut - 1.96 * b_aut_se, b_aut + 1.96 * b_aut_se, color=BLUE, alpha=0.10, lw=0)
    ax.axhspan(b_sum - 1.96 * b_sum_se, b_sum + 1.96 * b_sum_se, color=AQUA, alpha=0.12, lw=0)
    ax.set_xticks(x, [short_label(v) for v in T["label"]], rotation=30, fontsize=7.5, ha="right")
    ax.set_ylabel("наклон b, доли σ на декаду расстояния")
    ax.set_ylim(-3, 0)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_title("а)", loc="left", fontsize=10)

    ax = axs[1]
    lo = pr.SNR_TRUNC[0]
    P = P.assign(p_model=stats.norm.cdf(X @ tab["coef"].to_numpy()))
    bins = np.array([0.3, 1, 2, 4, 8, 16, 32, 64, 100])
    gb = P.groupby(pd.cut(P["d_km"], bins), observed=True)
    bd = pd.DataFrame({"pairs": gb.size(), "above": gb["direct"].sum(), "p_model": gb["p_model"].mean(),
                       "p_packet": gb["k"].sum() / gb["n"].sum()})
    bd = bd[bd["pairs"] >= 10]
    xm = np.array([np.sqrt(iv.left * iv.right) for iv in bd.index])
    p_obs = bd["above"] / bd["pairs"]
    lo_ci, hi_ci = wilson(bd["above"], bd["pairs"])
    dd = np.logspace(np.log10(0.3), 2, 100)
    noise = c.THERMAL_250K + pr.NF_DB
    snr6 = pr.P_TX_RU - (pr.NIR6["pl0"] + 10 * pr.NIR6["n"] * np.log10(dd / pr.NIR6["d0_km"])) - noise
    ax.plot(dd, stats.norm.sf((lo - snr6) / pr.NIR6["sigma"]), color=MUTED, ls="--", lw=1.4,
            label="модель НИР6 (n = 2,08, σ = 3,57 дБ)")
    ax.errorbar(xm, p_obs, yerr=[p_obs - lo_ci, hi_ci - p_obs], fmt="o", color=BLUE, ms=5, capsize=3,
                label="наблюдение (95 % ДИ)")
    ax.plot(xm, bd["p_model"], "-s", color=ORANGE, ms=4, lw=1.5, label="пробит-модель")
    ax.plot(xm, bd["p_packet"], ":^", color=AQUA, ms=4, lw=1.4, label="доля копий, принятых напрямую")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("расстояние отправитель – шлюз, км")
    ax.set_ylabel("вероятность прямой линии")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("б)", loc="left", fontsize=10)
    num["link_by_distance"] = [dict(lo=float(iv.left), hi=float(iv.right), pairs=int(r_.pairs), p_obs=float(r_.above / r_.pairs),
                                    p_model=float(r_.p_model), p_packet=float(r_.p_packet))
                               for iv, r_ in bd.iterrows()]
    fig.savefig(OUT / "fig_g4.png", dpi=200)
    plt.close(fig)

    # reference link (both ends Heltec V3) for the calibration figure: autumn / summer periods averaged
    fe = {k.replace("period_", ""): v for k, v in r["coef"].items() if k.startswith("period_")}
    names_p = sorted(set(P["period"]))
    fe.update({n: 0.0 for n in names_p if n not in fe})
    months = P.groupby("period")["summer"].first()
    num["probit_ref"] = {"autumn": [float(r.loc["const", "coef"] + np.mean([fe[n] for n in names_p if months[n] == 0])), float(b_aut)],
                         "summer": [float(r.loc["const", "coef"] + np.mean([fe[n] for n in names_p if months[n] == 1])), float(b_sum)]}


def fig_calibration(num):
    lo = pr.SNR_TRUNC[0]
    dd = np.logspace(np.log10(0.3), np.log10(50), 300)
    noise = c.THERMAL_250K + pr.NF_DB
    snr6 = pr.P_TX_RU - (pr.NIR6["pl0"] + 10 * pr.NIR6["n"] * np.log10(dd / pr.NIR6["d0_km"])) - noise
    num["nir6_snr_1km"] = float(np.interp(1.0, dd, snr6))
    curves = {"autumn": stats.norm.cdf(num["probit_ref"]["autumn"][0] + num["probit_ref"]["autumn"][1] * np.log10(dd)),
              "summer": stats.norm.cdf(num["probit_ref"]["summer"][0] + num["probit_ref"]["summer"][1] * np.log10(dd)),
              "nir6": stats.norm.sf((lo - snr6) / pr.NIR6["sigma"])}
    out = {}
    for k, pcur in curves.items():
        out[k] = {f"{d_:g}": float(np.interp(d_, dd, pcur)) for d_ in (0.3, 0.5, 1, 2, 5, 10, 20)}
        out[k]["d50_km"] = float(np.interp(0.5, pcur[::-1], dd[::-1]))
        out[k]["d10_km"] = float(np.interp(0.1, pcur[::-1], dd[::-1]))
    num["calibration"] = out
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axs[0]
    for k, col, ls, lab in (("autumn", BLUE, "-", "Москва, осень: пробит, обе платы Heltec V3"),
                            ("nir6", ORANGE, "--", "НИР6: n = 2,08, σ = 3,57 дБ, P = 20 дБм")):
        ax.plot(dd, curves[k], color=col, ls=ls, lw=1.8, label=lab)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("расстояние, км")
    ax.set_ylabel("вероятность прямой линии")
    ax.legend(loc="upper right", fontsize=6.8)
    ax.set_title("а)", loc="left", fontsize=10)
    ax = axs[1]
    nn = np.linspace(1.5, 4.5, 50)
    b, bse = num["b_autumn"], num["b_autumn_se"]
    ax.fill_between(nn, -10 * nn / (b - 1.96 * bse), -10 * nn / (b + 1.96 * bse), color=BLUE, alpha=0.15, lw=0)
    ax.plot(nn, -10 * nn / b, color=BLUE, lw=1.8, label="σ = −10 n / b (осень, 95 % ДИ)")
    ax.plot([pr.NIR6["n"]], [pr.NIR6["sigma"]], "D", color=ORANGE, ms=7, label="НИР6 (Bor et al.)")
    ax.errorbar([num["tobit_n_autumn"]], [num["tobit_sigma"]], xerr=[[1.96 * num["tobit_n_autumn_se"]]], fmt="s",
                color=VIOLET, ms=6, capsize=3, label="Тобит (все пары)")
    ax.set_xlabel("показатель затухания n")
    ax.set_ylabel("разброс между линиями σ, дБ")
    ax.set_ylim(0, 40)
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("б)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_calibration.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 5. Г1, Г3: hardware and height

def forest(ax, labels, est, lo, hi, colors, markers=None):
    y = np.arange(len(labels))[::-1]
    for k in range(len(labels)):
        ax.errorbar(est[k], y[k], xerr=[[est[k] - lo[k]], [hi[k] - est[k]]], fmt=(markers or ["o"] * len(labels))[k],
                    color=colors[k], ms=6, capsize=3, lw=1.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, labels, fontsize=8)
    ax.grid(axis="y", visible=False)


def db(x, num):
    return np.asarray(x, float) * num["sigma_star"]


def fig_g1(num, P):
    H = P.dropna(subset=["tx_hag_m", "rx_hag_m"]).reset_index(drop=True)
    for sd in ("tx", "rx"):
        H[f"lg_h_{sd}"] = np.log10(H[f"{sd}_hag_m"].clip(lower=2))
    X, names = per._design(H, ["lg_d", "lg_d_summer", "lg_h_tx", "lg_h_rx"])
    t, V = pr.link_probit(H, X, names)
    t = t.set_index("term")
    i, j = names.index("lg_h_tx"), names.index("lg_h_rx")
    both, both_se = t.loc["lg_h_tx", "coef"] + t.loc["lg_h_rx", "coef"], np.sqrt(V[i, i] + V[j, j] + 2 * V[i, j])
    q25, q75 = np.percentile(H[["tx_hag_m", "rx_hag_m"]].clip(lower=2).to_numpy().ravel(), [25, 75])
    num.update(h_pairs=int(len(H)), h_above=int(H["direct"].sum()), h_q25=float(q25), h_q75=float(q75),
               h_tx=float(t.loc["lg_h_tx", "coef"]), h_tx_se=float(t.loc["lg_h_tx", "se"]), h_tx_p=float(t.loc["lg_h_tx", "p"]),
               h_rx=float(t.loc["lg_h_rx", "coef"]), h_rx_se=float(t.loc["lg_h_rx", "se"]), h_rx_p=float(t.loc["lg_h_rx", "p"]),
               h_both=float(both), h_both_se=float(both_se), h_b=float(t.loc["lg_d", "coef"]),
               h_both_equiv=float(10 ** (both / t.loc["lg_d", "coef"])),
               h_models_wald_p=float(per.wald(t.reset_index(), V, "tx_model_")[0]))
    rows = [("lg_h_tx", "высота передатчика,\n×10"), ("lg_h_rx", "высота приёмника,\n×10")]
    mods = [("tx_model_HELTEC_V4", "Heltec V4 (перед.)"), ("tx_model_HELTEC_MESH_NODE_T114", "T114 (перед.)"),
            ("tx_model_NRF52_PROMICRO_DIY", "ProMicro DIY (перед.)"), ("tx_model_OTHER", "прочие (перед.)"),
            ("rx_model_HELTEC_V4", "Heltec V4 (приём.)"), ("rx_model_HELTEC_MESH_NODE_T114", "T114 (приём.)"),
            ("rx_model_OTHER", "прочие (приём.)")]
    rows += [(k, v) for k, v in mods if k in t.index]
    num["h_models"] = {k: [float(t.loc[k, "coef"]), float(t.loc[k, "se"])] for k, _ in rows}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["высота обоих концов,\n×10"] + [v for _, v in rows]
    est = db([both] + [t.loc[k, "coef"] for k, _ in rows], num)
    lo = db([both - 1.96 * both_se] + [t.loc[k, "ci_lo"] for k, _ in rows], num)
    hi = db([both + 1.96 * both_se] + [t.loc[k, "ci_hi"] for k, _ in rows], num)
    cols = [AQUA, AQUA, AQUA] + [BLUE if k.startswith("tx") else ORANGE for k, _ in rows[2:]]
    forest(ax, labels, est, lo, hi, cols, ["D", "D", "D"] + ["o" if k.startswith("tx") else "s" for k, _ in rows[2:]])
    ax.set_xlabel(f"эффект, дБ (при n = 2,08: σ ≈ {fmt(num['sigma_star'], 0)} дБ); база — Heltec V3")
    fig.savefig(OUT / "fig_g1.png", dpi=200)
    plt.close(fig)


def fig_g3(num, P):
    X, names = per._design(P, ["lg_d", "lg_d_summer"])
    t, V = pr.link_probit(P, X, names)
    t = t.set_index("term")
    num["models_wald_p_tx"] = float(per.wald(t.reset_index(), V, "tx_model_")[0])
    num["models_wald_p_rx"] = float(per.wald(t.reset_index(), V, "rx_model_")[0])
    num["models"] = {k: [float(t.loc[k, "coef"]), float(t.loc[k, "se"]), float(t.loc[k, "p"])]
                     for k in t.index if "_model_" in k}
    cols_p = ["lg_d", "lg_d_summer", "tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket", "tx_other_platform",
              "rx_other_platform"]
    X, names = per._design(P, cols_p, models=False)
    tp, _ = pr.link_probit(P, X, names)
    tp = tp.set_index("term")
    num["platform"] = {k: [float(tp.loc[k, "coef"]), float(tp.loc[k, "se"]), float(tp.loc[k, "p"]),
                           float(10 ** (tp.loc[k, "coef"] / tp.loc["lg_d", "coef"]))]
                       for k in ("tx_nrf52", "rx_nrf52", "tx_pocket", "rx_pocket")}
    X, names = per._design(P, ["lg_d", "lg_d_summer"], models=False, classes=True)
    tc, _ = pr.link_probit(P, X, names)
    tc = tc.set_index("term")
    num["classes"] = {k: [float(tc.loc[k, "coef"]), float(tc.loc[k, "se"]), float(tc.loc[k, "p"])]
                      for k in ("tx_hw_class_pocket", "rx_hw_class_pocket")}
    num["n_rx_nrf52"] = int(P.loc[P["rx_platform"] == "nrf52", "rx"].nunique())
    num["n_rx_esp32"] = int(P.loc[P["rx_platform"] == "esp32", "rx"].nunique())
    num["n_tx_nrf52"] = int(P.loc[P["tx_platform"] == "nrf52", "tx"].nunique())
    num["n_tx_esp32"] = int(P.loc[P["tx_platform"] == "esp32", "tx"].nunique())
    num["n_pocket_nodes"] = int(len(set(P.loc[P["tx_hw_class"] == "pocket", "tx"]) | set(P.loc[P["rx_hw_class"] == "pocket", "rx"])))

    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
    models = [("HELTEC_V4", "Heltec V4"), ("HELTEC_MESH_NODE_T114", "T114"), ("HELTEC_MESH_POCKET", "MeshPocket"),
              ("NRF52_PROMICRO_DIY", "ProMicro DIY"), ("TBEAM", "T-Beam"), ("T_ECHO", "T-Echo"), ("OTHER", "прочие")]
    labels, est, lo, hi, cols, mk = [], [], [], [], [], []
    for side, sl, col, m_ in (("tx", "перед.", BLUE, "o"), ("rx", "приём.", ORANGE, "s")):
        for m, lab in models:
            k = f"{side}_model_{m}"
            if k in t.index:
                labels.append(f"{lab} ({sl})")
                est.append(t.loc[k, "coef"]), lo.append(t.loc[k, "ci_lo"]), hi.append(t.loc[k, "ci_hi"])
                cols.append(col), mk.append(m_)
    forest(axs[0], labels, db(est, num), db(lo, num), db(hi, num), cols, mk)
    axs[0].set_xlabel("эффект, дБ (база — Heltec V3)")
    axs[0].set_title("а)", loc="left", fontsize=10)
    rows = [("tx_nrf52", "nRF52, передатчик"), ("tx_pocket", "карманный корпус,\nпередатчик"),
            ("rx_nrf52", "nRF52, приёмник"), ("rx_pocket", "карманный корпус,\nприёмник")]
    forest(axs[1], [v for _, v in rows], db([tp.loc[k, "coef"] for k, _ in rows], num),
           db([tp.loc[k, "ci_lo"] for k, _ in rows], num), db([tp.loc[k, "ci_hi"] for k, _ in rows], num),
           [BLUE, BLUE, ORANGE, ORANGE], ["o", "D", "s", "D"])
    axs[1].set_xlabel("эффект, дБ\n(база — плата на ESP32 с внешней антенной)")
    axs[1].set_title("б)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_g3.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 6. Г2

def fig_g2(num, plist):
    cv = pd.concat([pd.read_csv(PER / n / "g2_cv_pairs.csv") for n, _ in plist if (PER / n / "g2_cv_pairs.csv").exists()])
    Q = pd.concat([pd.read_csv(PER / n / "g2_node_potentials.csv").assign(period=n) for n, _ in plist])
    Q = Q[Q["n_pairs"] >= 2]
    num["g2_cv_pairs_total"] = int(len(cv))
    num["g2_cv_r2_pooled"] = float(1 - ((cv["obs"] - cv["pred"]) ** 2).sum() / (cv["obs"] ** 2).sum())
    num["g2_cv_r_pooled"] = float(stats.pearsonr(cv["obs"], cv["pred"])[0])
    slope = np.polyfit(cv["pred"], cv["obs"], 1)[0]
    num["g2_cv_slope"] = float(slope)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axs[0]
    lim = 16
    hb = ax.hexbin(cv["pred"], cv["obs"], gridsize=30, extent=(-lim, lim, -lim, lim), cmap="Blues", mincnt=1,
                   bins="log", lw=0.2)
    ax.plot([-lim, lim], [-lim, lim], color=ORANGE, lw=1.5, label="y = x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("прогноз q_A − q_B (вне выборки), дБ")
    ax.set_ylabel("SNR(A→B) − SNR(B→A), дБ")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("а)", loc="left", fontsize=10)
    ax = axs[1]
    order = [m for m in ("HELTEC_V4", "HELTEC_V3", "HELTEC_MESH_NODE_T114", "HELTEC_MESH_POCKET",
                         "NRF52_PROMICRO_DIY", "TBEAM", "T_ECHO") if (Q["model"] == m).sum() >= 10]
    data = [Q.loc[Q["model"] == m, "q"] for m in order]
    ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=ORANGE, lw=2),
               boxprops=dict(facecolor="#cde2fb", edgecolor=BLUE), whiskerprops=dict(color=BLUE),
               capprops=dict(color=BLUE))
    ax.set_xticks(range(1, len(order) + 1), [f"{c.SHORT[m]} ({len(d)})" for m, d in zip(order, data)], fontsize=7,
                  rotation=35, ha="right")
    ax.set_ylabel("потенциал узла q, дБ")
    ax.set_title("б)", loc="left", fontsize=10)
    num["g2_q_by_model"] = {c.SHORT[m]: dict(median=float(d.median()), n=int(len(d))) for m, d in zip(order, data)}
    nrf = Q[Q["model"].isin(c.NRF52)]["q"]
    esp = Q[Q["model"].isin(c.ESP32)]["q"]
    num["g2_q_nrf52_minus_esp32"] = float(nrf.median() - esp.median())
    num["g2_q_nrf52_esp32_p"] = float(stats.mannwhitneyu(nrf, esp).pvalue)
    num["g2_q_n_nrf52"], num["g2_q_n_esp32"] = int(len(nrf)), int(len(esp))
    fig.savefig(OUT / "fig_g2.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 7. Г5

def fig_g5(num, plist):
    G = pd.concat([pd.read_csv(PER / n / "g5_gateway_noise.csv").assign(period=n) for n, _ in plist])
    per_gw = G.groupby("gateway").agg(noise=("noise", "median"), v4=("v4", "first"), d=("dist_center_km", "median"),
                                      model=("model", "first"))
    per_gw = per_gw.dropna(subset=["d"])
    thermal = c.THERMAL_250K + pr.NF_DB
    base = per_gw[~per_gw["v4"].astype(bool) & per_gw["model"].notna()]
    num["g5_gateways_total"] = int(len(per_gw))
    num["g5_base_median"] = float(base["noise"].median())
    num["g5_base_iqr"] = [float(x) for x in base["noise"].quantile([0.25, 0.75])]
    rho, p = stats.spearmanr(base["noise"], base["d"])
    num["g5_base_rho"], num["g5_base_rho_p"], num["g5_base_n"] = float(rho), float(p), int(len(base))
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    for sel, col, mk, lab in ((~per_gw["v4"].astype(bool), BLUE, "o", "прочие модели"),
                              (per_gw["v4"].astype(bool), ORANGE, "s", "Heltec V4")):
        ax.scatter(per_gw.loc[sel, "d"], per_gw.loc[sel, "noise"], s=14, marker=mk, color=col, alpha=0.7, lw=0,
                   label=f"{lab} ({int(sel.sum())})")
    ax.axhline(thermal, color=AQUA, ls="--", lw=1.5, label=f"kTB + NF = {fmt(thermal)} дБм")
    ax.set_xlabel("расстояние шлюза от центра, км")
    ax.set_ylabel("медианный шум N, дБм")
    ax.set_xlim(0, 60)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("а)", loc="left", fontsize=10)
    ax = axs[1]
    labels, est, lo, hi = [], [], [], []
    for n, d in plist:
        g5 = d["g5"]
        if "v4_offset" in g5:
            labels.append(short_label(d["overview"]["snapshot"]))
            est.append(g5["v4_offset"])
            lo.append(g5["v4_offset_ci"][0])
            hi.append(g5["v4_offset_ci"][1])
    x = np.arange(len(labels))
    ax.errorbar(x, est, yerr=[np.array(est) - lo, np.array(hi) - est], fmt="s", color=ORANGE, ms=6, capsize=3)
    ax.set_xticks(x, labels, rotation=30, fontsize=7.5, ha="right")
    ax.set_ylabel("сдвиг RSSI Heltec V4, дБ")
    ax.set_ylim(0, 25)
    ax.set_title("б)", loc="left", fontsize=10)
    num["g5_v4_offsets"] = est
    fig.savefig(OUT / "fig_g5.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 8. Г6

def fig_g6(num, plist):
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"wspace": 0.32})
    for k, (n, d) in enumerate(plist):
        lab = short_label(d["overview"]["snapshot"])
        R = pd.read_csv(PER / n / "g6_relay_load.csv")
        x, y = pr.lorenz(R["relays"])
        axs[0].plot(x, y, color=PERIOD_COLORS[k % len(PERIOD_COLORS)], lw=1.4, label=lab)
        pc = pd.read_csv(PER / n / "g6_percolation.csv")
        col = PERIOD_COLORS[k % len(PERIOD_COLORS)]
        axs[1].plot(pc["removed_share"] * 100, pc["lcc_backbone_first"], "-", color=col, lw=1.4)
        axs[1].plot(pc["removed_share"] * 100, pc["lcc_random_mean"], ":", color=col, lw=1.4)
    axs[0].plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    axs[0].set_xlabel("доля узлов (по возрастанию нагрузки)")
    axs[0].set_ylabel("доля ретрансляций")
    axs[0].legend(loc="upper left", fontsize=6.8)
    axs[0].set_title("а)", loc="left", fontsize=10)
    axs[1].plot([], [], "-", color=INK, lw=1.4, label="сначала «хребет»")
    axs[1].plot([], [], ":", color=INK, lw=1.4, label="случайное удаление")
    axs[1].set_xlabel("удалено узлов, %")
    axs[1].set_ylabel("крупнейшая компонента, доля узлов")
    axs[1].legend(loc="lower left", fontsize=7.5)
    axs[1].set_title("б)", loc="left", fontsize=10)
    fig.savefig(OUT / "fig_g6.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pr.style()
    plist = periods()
    num = {"periods": [n for n, _ in plist]}
    t4 = pd.read_csv(PER / "pooled_g4.csv").set_index("term")
    num["tobit_n_autumn"], num["tobit_n_autumn_se"] = float(-t4.loc["lg_d", "coef"] / 10), float(t4.loc["lg_d", "se"] / 10)
    num["tobit_sigma"] = float(re_sigma())
    P = load_pairs()
    fig_pipeline(num)
    fig_network(num)
    fig_synthetic(num)
    fig_g4(num, P)
    fig_calibration(num)
    fig_g1(num, P)
    fig_g3(num, P)
    fig_g2(num, plist)
    fig_g5(num, plist)
    fig_g6(num, plist)
    sensitivity(num, P)
    (OUT / "report_numbers.json").write_text(json.dumps(num, ensure_ascii=False, indent=1, default=float),
                                             encoding="utf-8")
    print("done ->", OUT)


def re_sigma():
    """Tobit sigma of the pooled Г4 model, as printed in results/periods/summary.md."""
    import re
    m = re.search(r"σ между линиями ([0-9]+,[0-9]+) дБ", (PER / "summary.md").read_text(encoding="utf-8"))
    return float(m.group(1).replace(",", "."))


if __name__ == "__main__":
    main()
