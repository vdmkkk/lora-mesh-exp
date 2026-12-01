"""Freeze an existing article calculation as an independently checked NIR7 release.

    python -m analysis.nir7_release --run 20261118

Channel fits are reused from the frozen run. Pooled loads, noise and connectivity
are reconstructed from its input Parquet files. The article and October files stay intact.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as c
from . import habr
from . import report_figures as rf


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_numbers(actual, expected, key=""):
    if isinstance(expected, dict):
        for name, value in expected.items():
            if name != "generated":
                same_numbers(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), key
        for i, value in enumerate(expected):
            same_numbers(actual[i], value, f"{key}[{i}]")
    elif isinstance(expected, (int, float)):
        assert np.isclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True), key
    else:
        assert actual == expected, key


def plot_backbone(output, numbers):
    """Use the verified CSV data and wrap the long y-axis label for print."""
    rf.pr.style()
    counts = pd.read_csv(output / "relay_load.csv")["relays"]
    con = pd.read_csv(output / "connectivity.csv")
    assert len(counts) == numbers["participants"]
    assert int(counts.sum()) == numbers["relay_events"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    x, y = rf.pr.lorenz(counts)
    axes[0].plot(x, y, color=rf.pr.BLUE, label="все наблюдения")
    axes[0].plot([0, 1], [0, 1], ":", color=rf.pr.MUTED)
    axes[0].scatter([.9], [1 - numbers["top10_share"]], color=rf.pr.ORANGE, zorder=3)
    axes[0].set(xlabel="доля узлов по возрастанию нагрузки", ylabel="доля ретрансляций")
    axes[0].legend(fontsize=8)
    axes[1].plot(100 * con["removed_share"], con["targeted"], color=rf.pr.ORANGE,
                 label="по убыванию нагрузки")
    axes[1].plot(100 * con["removed_share"], con["random_mean"], ":", color=rf.pr.BLUE,
                 label="случайное удаление")
    axes[1].fill_between(100 * con["removed_share"], con["random_p05"], con["random_p95"],
                         color=rf.pr.BLUE, alpha=.12)
    axes[1].set(xlabel="удалено узлов сводного графа, %",
                ylabel="крупнейшая компонента,\nдоля исходных узлов")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "fig_backbone.png", dpi=200)
    plt.close(fig)


def refresh_network_snapshot(output, cutoff):
    """Use the latest local map capture whose entire capture minute precedes the cutoff."""
    candidates = []
    for path in (c.RAW / "onemesh" / "cache").glob("????????_????/nodes.json"):
        captured = datetime.strptime(path.parent.name, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
        if captured + timedelta(minutes=1) <= cutoff:
            candidates.append((captured, path))
    if not candidates:
        raise RuntimeError("No saved map snapshot before the dataset cutoff")
    captured, path = max(candidates)
    num_path = output / "report" / "report_numbers.json"
    num = json.loads(num_path.read_text())
    before = dict(num)
    rf.OUT = output / "report"
    rf.pr.style()
    rf.fig_network(num, snapshot_path=path)
    allowed = {"share_main_models", "zone_counts"}
    for key, value in before.items():
        if not key.startswith("snapshot_") and key not in allowed:
            same_numbers(num[key], value, key)
    table = pd.read_csv(output / "periods" / "periods_table.csv")
    rf.fig_pipeline({
        "pipeline_node_label": f"Узлы Meshtastic Москвы\n({num['snapshot_nodes']}, {captured:%d.%m.%Y},\nMEDIUM_FAST)",
        "pipeline_gateway_range": f"{int(table['gateways'].min())}–{int(table['gateways'].max())}",
        "pipeline_collector_label": f"16.10–{cutoff:%d.%m}",
    })
    num_path.write_text(json.dumps(num, ensure_ascii=False, indent=1))
    return {
        "source": str(path.relative_to(c.ROOT)),
        "sha256": sha256(path),
        "captured_utc": captured.isoformat(),
        "nodes": num["snapshot_nodes"],
        "nodes_with_moscow_coordinates": num["snapshot_nodes_coords"],
        "updated_24h": num["snapshot_nodes_updated_24h"],
        "activity_field": "updated_at",
        "activity_window_start_utc": num["snapshot_activity_window_start_utc"],
        "activity_window_end_utc": num["snapshot_activity_window_end_utc"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--snapshot-only", action="store_true", help="update map statistics and figures only")
    args = parser.parse_args()
    if not args.run.isdigit() or len(args.run) != 8:
        parser.error("--run must be YYYYMMDD")
    source = c.RESULTS / "habr" / args.run
    derived = c.ROOT / "data" / "habr" / args.run / "derived"
    output = c.RESULTS / "nir7" / args.run
    reference = json.loads((source / "pooled" / "numbers.json").read_text())
    report = json.loads((source / "report" / "report_numbers.json").read_text())
    names = report["periods"]
    assert names == [item["period"] for item in reference["inputs"]]
    table = pd.read_csv(source / "periods" / "periods_table.csv")
    assert int(table["packets"].sum()) == reference["packets"]
    assert int(table["n_pairs"].sum()) == report["pooled_pairs"]
    metadata = json.loads((derived / "collector" / "meta.json").read_text())
    cutoff = datetime.fromisoformat(metadata["until"])
    if args.snapshot_only:
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert datetime.fromisoformat(manifest["cutoff_utc"]) == cutoff
        manifest["map_snapshot"] = refresh_network_snapshot(output, cutoff)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(json.dumps(manifest["map_snapshot"], ensure_ascii=False, indent=2))
        return
    timestamps = pq.read_table(derived / "collector" / "packets.parquet", columns=["t"])["t"].to_numpy()
    assert np.isfinite(timestamps).all()
    assert float(timestamps.max()) <= cutoff.timestamp()
    assert len(timestamps) == metadata["tables"]["packets"]
    del timestamps
    hashes = {str(p.relative_to(c.ROOT)): sha256(p) for p in source.rglob("*") if p.is_file()}
    output.mkdir(parents=True, exist_ok=True)
    for folder in ["periods", "report", "pooled"]:
        shutil.copytree(source / folder, output / folder, dirs_exist_ok=True)
    actual = habr.aggregate(names, derived, output / "periods", output / "pooled")
    same_numbers(actual, reference)
    plot_backbone(output / "pooled", actual)
    start = datetime.fromtimestamp(min(x["start"] for x in actual["inputs"]), timezone.utc)
    summary = output / "periods" / "summary.md"
    lines = summary.read_text().splitlines(keepends=True)
    lines[0] = f"# НИР7 — гипотезы по окнам {start:%d.%m}–{cutoff:%d.%m.%Y}\n"
    summary.write_text("".join(lines))
    summary = output / "pooled" / "summary.md"
    summary.write_text(summary.read_text().replace(
        "# Объединённый расчёт для статьи", "# Объединённый расчёт НИР7"))
    manifest = {
        "schema": 1,
        "run": args.run,
        "prepared": datetime.now(timezone.utc).isoformat(),
        "source_results": str(source.relative_to(c.ROOT)),
        "derived": str(derived.relative_to(c.ROOT)),
        "cutoff_utc": cutoff.isoformat(),
        "start_utc": start.isoformat(),
        "periods": names,
        "raw_records": sum(x["imported"]["tables"]["packets"] for x in actual["inputs"]),
        "radio_copies": actual["packets"],
        "model_rows": report["pooled_pairs"],
        "model_above_threshold": report["pooled_linked"],
        "validation": "pooled reconstruction matches source run; collector cutoff checked",
        "source_sha256": hashes,
    }
    manifest["map_snapshot"] = refresh_network_snapshot(output, cutoff)
    for path, expected in hashes.items():
        assert sha256(c.ROOT / path) == expected, path
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("Checked NIR7 release:", output, flush=True)


if __name__ == "__main__":
    main()
