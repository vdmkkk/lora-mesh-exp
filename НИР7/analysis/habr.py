"""Isolated refresh and pooled results for the Habr article.

First import the collector with an explicit --output and --until, then run:
    python -m analysis.habr --run 20261118
Use --aggregate-only to redraw pooled figures without refitting the channel models.
The October report inputs and outputs are never overwritten.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from . import common as c
from . import periods as per
from . import primary as pr
from . import report_figures as rf


def pseudonym(node):
    return "N" + hashlib.sha256(f"nir7:{int(node)}".encode()).hexdigest()[:16]


def pooled_inputs(names, derived, period_results):
    counts, participants, graph = Counter(), set(), nx.Graph()
    noise, hardware, locations, manifest = [], [], [], []
    route_total, mqtt_counts = 0, Counter()
    intervals = []
    for name in names:
        folder = derived / name
        pk = pd.read_parquet(folder / "packets.parquet").rename(columns={"transport": "transport_mechanism"})
        presets, gateways = per.gateway_presets(pk)
        pk = pk[~pk["gw"].isin(gateways[presets == "LongFast"])]
        mq = c.prepare_mqtt(pk.drop(columns=["channel_id"]))
        del pk
        tr, routes = per.traceroute_links_mqtt(folder)
        nb = per.neighbour_links_mqtt(folder)
        zero = mq[(mq["hops"] == 0) & ~mq["self"]]
        pairs = pd.concat([tr[["tx", "rx"]], nb[["tx", "rx"]],
                           pd.DataFrame({"tx": zero["from"], "rx": zero["gw"]})]).drop_duplicates()
        neighbours = {}
        for a, b in pairs.itertuples(index=False):
            neighbours.setdefault(int(a), set()).add(int(b))
            neighbours.setdefault(int(b), set()).add(int(a))
        ml = c.mqtt_links(mq, neighbours)
        edges = pd.concat([tr[["tx", "rx"]], nb[["tx", "rx"]], ml[["tx", "rx"]]]).drop_duplicates()
        local_graph = nx.Graph()
        local_graph.add_edges_from(edges.itertuples(index=False, name=None))
        local_graph.remove_nodes_from([c.BROADCAST])
        graph.add_edges_from(local_graph.edges)
        local_counts, local_participants = Counter(), set()
        for route in routes:
            relays = [n for n in route["relays"] if n != c.BROADCAST]
            local_counts.update(relays)
            local_participants.update([route["src"], route["dst"], *relays])
        counts.update(local_counts)
        participants.update(local_participants)
        route_total += len(routes)
        mqtt_counts.update(ml.loc[ml["how"] == "relay", "tx"].value_counts().to_dict())
        expected = json.loads((period_results / name / "numbers.json").read_text())
        # Independent reconstruction must agree with the established per-window pipeline.
        assert len(mq) == expected["overview"]["mqtt_records"], name
        assert len(routes) == expected["g6"]["n_routes"], name
        assert len(local_participants) == expected["g6"]["n_participants"], name
        assert sum(local_counts.values()) == expected["g6"]["n_relay_events"], name
        assert local_graph.number_of_nodes() == expected["g6"]["graph_nodes"], name
        assert local_graph.number_of_edges() == expected["g6"]["graph_edges"], name
        selected = mq[mq["radio_ok"] & (mq["rx_rssi"] < 0) & (mq["rx_snr"] <= pr.NOISE_SNR_MAX)]
        noise.append(pd.DataFrame({"gw": selected["gw"],
                                   "noise": c.noise_floor(selected["rx_rssi"], selected["rx_snr"])}))
        ni = pd.read_parquet(folder / "nodeinfo.parquet", columns=["node", "hw"])
        ni = ni[ni["hw"].notna() & ~ni["hw"].isin(["UNSET", "UNKNOWN"])]
        hardware.append(ni.groupby("node")["hw"].agg(per._mode).rename("hw").reset_index())
        # Coordinates are used only for the plot and noise/distance check, not for the offset.
        gw_ids = sorted(set(mq["gw"]))
        lookup = {c.anon(n): n for n in gw_ids}
        assert len(lookup) == len(gw_ids), "Ambiguous short gateway pseudonyms"
        loc = pd.read_csv(period_results / name / "g5_gateway_noise.csv")
        loc["gw"] = loc["gateway"].map(lookup)
        locations.append(loc[["gw", "dist_center_km"]].dropna())
        start, end = float(mq["t"].min()), float(mq["t"].max())
        intervals.append((start, end))
        manifest.append(dict(period=name, packets=len(mq), routes=len(routes),
                             relay_events=sum(local_counts.values()), start=start, end=end,
                             imported=json.loads((folder / "meta.json").read_text())))
        print(f"pooled input {name}: {len(mq)} packet copies, {len(routes)} routes", flush=True)
    intervals.sort()
    assert all(a[1] < b[0] for a, b in zip(intervals, intervals[1:])), "Input windows overlap"
    series = pd.Series({n: counts[n] for n in sorted(participants)}, dtype="int64")
    hw = pd.concat(hardware, ignore_index=True).groupby("node")["hw"]
    stable_hw = hw.first()[hw.nunique() == 1]
    gateways = pd.concat(noise, ignore_index=True).groupby("gw")["noise"].agg(["median", "size"])
    gateways = gateways.rename(columns={"median": "noise", "size": "n"})
    gateways = gateways[gateways["n"] >= 10].join(stable_hw)
    gateways = gateways.dropna(subset=["hw"])
    gateways["v4"] = gateways["hw"] == "HELTEC_V4"
    gateways = gateways.join(pd.concat(locations).groupby("gw")["dist_center_km"].median())
    return series, graph, gateways, manifest, route_total, mqtt_counts


def connectivity(graph, counts, repeats=50):
    nodes = sorted(graph.nodes)
    n = len(nodes)
    fractions = np.linspace(0, .2, 21)

    def curve(order):
        values = []
        remaining = graph.copy()
        removed = 0
        for fraction in fractions:
            target = int(round(fraction * n))
            remaining.remove_nodes_from(order[removed:target])
            removed = target
            values.append(max(map(len, nx.connected_components(remaining)), default=0) / n)
        return np.asarray(values)

    ordered = sorted(nodes, key=lambda v: (-counts.get(v, 0), -graph.degree(v), v))
    targeted = curve(ordered)
    rng = np.random.default_rng(20261118)
    random = np.array([curve(rng.permutation(nodes)) for _ in range(repeats)])
    assert np.all(np.diff(targeted) <= 1e-12)
    assert np.all(np.diff(random, axis=1) <= 1e-12)
    return pd.DataFrame(dict(removed_share=fractions, targeted=targeted,
                             random_mean=random.mean(axis=0),
                             random_p05=np.quantile(random, .05, axis=0),
                             random_p95=np.quantile(random, .95, axis=0)))


def aggregate(names, derived, period_results, output):
    output.mkdir(parents=True, exist_ok=True)
    counts, graph, gateways, manifest, routes, mqtt = pooled_inputs(names, derived, period_results)
    k = max(1, int(round(.1 * len(counts))))
    top = counts.sort_values(ascending=False).iloc[:k]
    assert counts.sum() == sum(p["relay_events"] for p in manifest)
    con = connectivity(graph, counts)
    con.to_csv(output / "connectivity.csv", index=False)
    counts.rename("relays").rename_axis("node").reset_index().assign(
        node=lambda d: d["node"].map(pseudonym)).to_csv(output / "relay_load.csv", index=False)
    v4 = gateways.loc[gateways["v4"], "noise"].to_numpy()
    other = gateways.loc[~gateways["v4"], "noise"].to_numpy()
    rng = np.random.default_rng(20261119)
    offset = np.median(v4) - np.median(other)
    bs = [np.median(rng.choice(v4, len(v4))) - np.median(rng.choice(other, len(other))) for _ in range(5000)]
    ci = np.quantile(bs, [.025, .975])
    coords = gateways[gateways["dist_center_km"].between(0, 60)]
    base = coords[~coords["v4"]]
    rho, p = stats.spearmanr(base["noise"], base["dist_center_km"])
    result = dict(generated=datetime.now(timezone.utc).isoformat(), inputs=manifest,
                  packets=sum(m["packets"] for m in manifest), routes=routes,
                  participants=len(counts), relay_events=int(counts.sum()), top_nodes=k,
                  top_relay_events=int(top.sum()), top10_share=float(top.sum() / counts.sum()),
                  gini=float(pr.gini(counts)), graph_nodes=graph.number_of_nodes(),
                  graph_edges=graph.number_of_edges(),
                  lcc_after_10=con.loc[np.isclose(con["removed_share"], .1)].iloc[0].to_dict(),
                  mqtt_top10_share=float(pr.top_share(list(mqtt.values()))),
                  v4_offset=float(offset), v4_offset_ci=ci.tolist(),
                  v4_gateways=len(v4), other_gateways=len(other),
                  noise_distance_rho=float(rho), noise_distance_p=float(p),
                  noise_distance_gateways=len(base))
    (output / "numbers.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    gateways.rename_axis("node").reset_index().assign(node=lambda d: d["node"].map(pseudonym)).to_csv(
        output / "gateway_noise.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    x, y = pr.lorenz(counts)
    axes[0].plot(x, y, color=pr.BLUE, label="все наблюдения")
    axes[0].plot([0, 1], [0, 1], ":", color=pr.MUTED)
    axes[0].scatter([.9], [1 - result["top10_share"]], color=pr.ORANGE, zorder=3)
    axes[0].set(xlabel="доля узлов по возрастанию нагрузки", ylabel="доля ретрансляций")
    axes[0].legend()
    axes[1].plot(100 * con["removed_share"], con["targeted"], color=pr.ORANGE, label="по убыванию нагрузки")
    axes[1].plot(100 * con["removed_share"], con["random_mean"], ":", color=pr.BLUE, label="случайное удаление")
    axes[1].fill_between(100 * con["removed_share"], con["random_p05"], con["random_p95"], color=pr.BLUE, alpha=.12)
    axes[1].set(xlabel="удалено узлов сводного графа, %", ylabel="крупнейшая компонента, доля исходных узлов")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_backbone.png", dpi=200)
    plt.close(fig)
    plot_noise(gateways, offset, ci, output)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, ensure_ascii=False), flush=True)
    write_summary(result, output)
    return result


def plot_noise(gateways, offset, ci, output):
    """Show the receiver groups whose medians define the pooled difference."""
    coords = gateways[gateways["dist_center_km"].between(0, 60)]
    groups = [gateways.loc[~gateways["v4"], "noise"].to_numpy(),
              gateways.loc[gateways["v4"], "noise"].to_numpy()]
    medians = [np.median(values) for values in groups]
    assert np.isclose(medians[1] - medians[0], offset)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    for selected, color, marker, label in ((~coords["v4"], pr.BLUE, "o", "прочие модели"),
                                            (coords["v4"], pr.ORANGE, "s", "Heltec V4")):
        axes[0].scatter(coords.loc[selected, "dist_center_km"], coords.loc[selected, "noise"],
                        color=color, marker=marker, s=14, alpha=.65, label=label)
    axes[0].axhline(c.THERMAL_250K + pr.NF_DB, ls="--", color=pr.AQUA, label="расчётный шум −114 дБм")
    axes[0].set(xlabel="расстояние шлюза от центра, км", ylabel="медианная оценка шума, дБм", xlim=(0, 60))
    axes[0].legend(fontsize=8)
    rng = np.random.default_rng(20261120)
    for x, values, median, color in zip(range(2), groups, medians, [pr.BLUE, pr.ORANGE]):
        axes[1].scatter(x + rng.uniform(-.15, .15, len(values)), values,
                        color=color, s=13, alpha=.35, lw=0)
        axes[1].hlines(median, x - .26, x + .26, color=pr.INK, lw=2.5)
        axes[1].text(x, median + 1.1, pr.fmt(median), ha="center", va="bottom", fontsize=9,
                     fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=1))
    axes[1].annotate("", xy=(1.55, medians[1]), xytext=(1.55, medians[0]),
                     arrowprops=dict(arrowstyle="<->", color=pr.INK, lw=1.3))
    axes[1].text(1.64, np.mean(medians), f"{pr.fmt(offset)} дБ", va="center", fontsize=9)
    axes[1].set(ylabel="медианная оценка шума шлюза, дБм", xticks=[0, 1],
                xticklabels=[f"прочие модели\n{len(groups[0])} шлюзов", f"Heltec V4\n{len(groups[1])} шлюзов"],
                xlim=(-.5, 2.25))
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title(f"Разница медиан: {pr.fmt(offset)} дБ\n"
                      f"95 % ДИ [{pr.fmt(ci[0])}; {pr.fmt(ci[1])}] дБ", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "fig_noise.png", dpi=200)
    plt.close(fig)


def write_summary(result, output):
    r = result
    lcc = r["lcc_after_10"]
    text = f"""# Объединённый расчёт для статьи

Срез сборщика: {r['inputs'][-1]['imported'].get('until', 'не задан')}.
В выборке {r['packets']:,} радиокопий после фильтрации и дедупликации,
{r['routes']:,} направленных трассировок и {r['relay_events']:,} событий ретрансляции.

## Нагрузка

Один физический ID считается одним узлом во всех окнах наблюдения. Нагрузка суммируется
по этому ID; проценты отдельных окон не усредняются. В знаменатель входят все участники
трассировок, включая узлы без промежуточных пересылок. Дедупликация трассировок выполняется
внутри непересекающихся окон тем же методом, что в исходном конвейере.

Из {r['participants']:,} участников выбраны {r['top_nodes']:,} самых нагруженных
(10 % с округлением до целого узла). На них приходится {r['top_relay_events']:,} пересылок:
**{100*r['top10_share']:.2f} %** всех наблюдаемых ретрансляций. Джини: {r['gini']:.4f}.

## Связность

Сводный неориентированный граф содержит {r['graph_nodes']:,} узлов и {r['graph_edges']:,} рёбер.
Ребро включается, если прямая линия наблюдалась хотя бы в одном окне. Граф не описывает
одновременную доступность линий и не измеряет сквозную доставку сообщений.

После удаления 10 % узлов по убыванию накопленной нагрузки в крупнейшей компоненте остаётся
{100*lcc['targeted']:.2f} % исходных узлов. При случайном удалении —
{100*lcc['random_mean']:.2f} % (среднее 50 повторов, фиксированное зерно).

## Показания приёмников

Сначала вычислена медианная оценка шума каждого шлюза по всем подходящим пакетам
(RSSI < 0, SNR ≤ −5 дБ, не менее 10 наблюдений). Затем сравниваются медианы шлюзов:
{r['v4_gateways']} Heltec V4 и {r['other_gateways']} остальных моделей. Шлюзы с неизвестной
или меняющейся между окнами моделью исключены. Разница медиан:
**{r['v4_offset']:.2f} дБ**, 95 % бутстреп-интервал
[{r['v4_offset_ci'][0]:.2f}; {r['v4_offset_ci'][1]:.2f}] дБ, 5000 повторов по шлюзам.
Это наблюдаемое различие показаний, причинная аппаратная интерпретация не установлена.

Для остальных моделей с координатами в пределах 60 км от центра связь оценки шума с расстоянием:
ρ = {r['noise_distance_rho']:.3f}, p = {r['noise_distance_p']:.3f},
шлюзов с координатами — {r['noise_distance_gateways']}.

Числа и состав входов: `numbers.json`. Анонимизированные нагрузки и оценки шума:
`relay_load.csv`, `gateway_noise.csv`. Кривые удаления: `connectivity.csv`.
"""
    (output / "summary.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run folder, e.g. 20261118")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    original = c.DERIVED
    derived = c.ROOT / "data" / "habr" / args.run / "derived"
    output = c.RESULTS / "habr" / args.run
    derived.mkdir(parents=True, exist_ok=True)
    for source in sorted(original.glob("dump_*")):
        target = derived / source.name
        if not target.exists():
            target.symlink_to(source.resolve(), target_is_directory=True)
    names = sorted(p.name for p in derived.iterdir() if (p / "meta.json").is_file())
    names.sort(key=lambda n: (n == "collector", n))
    assert "collector" in names
    c.DERIVED = derived
    per.OUT = output / "periods"
    rf.PER, rf.OUT = per.OUT, output / "report"
    pr.style()
    if not args.aggregate_only:
        results = [per.run_period(name) for name in names]
        per.summarize(results)
        rf.main()
    aggregate(names, derived, per.OUT, output / "pooled")


if __name__ == "__main__":
    main()
