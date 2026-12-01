"""Import Moscow MQTT packets into compact per-period parquet tables (no personal data).

Sources:
  * ONEmesh archive dumps data/dumps/node_packet_caches_<date>.zip (MySQL dump of the map's
    packet cache, all of Russia; see docs/данные.md §1.3);
  * our collector, data/raw/mqtt/*/*.jsonl.

Output data/derived/<period>/:
  packets.parquet     radio header of every copy (one row per packet x gateway)
  positions.parquet   POSITION and MAP_REPORT coordinates per node and time
  nodeinfo.parquet    hardware model / role (NODEINFO, MAP_REPORT), region / preset (MAP_REPORT)
  traceroutes.parquet TRACEROUTE payloads (SNR in dB)
  neighbours.parquet  NEIGHBORINFO payloads (reporter heard neighbour with SNR)
Names, keys, MAC addresses and message texts are never read out of the payload.

    python -m analysis.import_archive --dump data/dumps/node_packet_caches_2026-09-21.zip
    python -m analysis.import_archive --collector          # our own MQTT data
"""
import argparse
import json
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from meshtastic.protobuf import config_pb2, mesh_pb2, portnums_pb2

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
TOPIC_PREFIX = "msh/RU/MSK/"
UNKNOWN_SNR = -128  # int8 in RouteDiscovery

PORT = {"POSITION_APP": 3, "NODEINFO_APP": 4, "TRACEROUTE_APP": 70, "NEIGHBORINFO_APP": 71, "MAP_REPORT_APP": 73}
TRANSPORT = {mesh_pb2.MeshPacket.TransportMechanism.Name(v): v
             for v in mesh_pb2.MeshPacket.TransportMechanism.values()}

SCHEMAS = {
    "packets": pa.schema([("t", pa.float64()), ("gw", pa.int64()), ("from", pa.int64()), ("to", pa.int64()),
                          ("id", pa.int64()), ("hop_start", pa.int8()), ("hop_limit", pa.int8()),
                          ("rx_snr", pa.float32()), ("rx_rssi", pa.int16()), ("relay_node", pa.int16()),
                          ("transport", pa.int8()), ("portnum", pa.int16()), ("channel_id", pa.string())]),
    "positions": pa.schema([("t", pa.float64()), ("node", pa.int64()), ("id", pa.int64()), ("lat", pa.float64()),
                            ("lon", pa.float64()), ("alt", pa.float64()), ("prec", pa.int8()),
                            ("src", pa.string())]),
    "nodeinfo": pa.schema([("t", pa.float64()), ("node", pa.int64()), ("hw", pa.string()), ("role", pa.string()),
                           ("region", pa.string()), ("preset", pa.string()), ("fw", pa.string()),
                           ("src", pa.string())]),
    "traceroutes": pa.schema([("t", pa.float64()), ("gw", pa.int64()), ("from", pa.int64()), ("to", pa.int64()),
                              ("id", pa.int64()), ("request_id", pa.int64()), ("want_response", pa.bool_()),
                              ("route", pa.list_(pa.int64())), ("snr_towards", pa.list_(pa.float32())),
                              ("route_back", pa.list_(pa.int64())), ("snr_back", pa.list_(pa.float32()))]),
    "neighbours": pa.schema([("t", pa.float64()), ("reporter", pa.int64()), ("neighbour", pa.int64()),
                             ("snr", pa.float32()), ("id", pa.int64())]),
}


class Sink:
    """Buffered parquet writers, one per table; flushes every `chunk` rows."""

    def __init__(self, out_dir, chunk=300_000):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.chunk = chunk
        self.buf = {k: {f.name: [] for f in s} for k, s in SCHEMAS.items()}
        self.writers = {}
        self.counts = {k: 0 for k in SCHEMAS}

    def add(self, table, **row):
        b = self.buf[table]
        for k in b:
            b[k].append(row.get(k))
        if len(b["t"]) >= self.chunk:
            self.flush(table)

    def flush(self, table):
        b = self.buf[table]
        if not b["t"]:
            return
        try:
            tab = pa.table(b, schema=SCHEMAS[table])
        except (pa.ArrowTypeError, pa.ArrowInvalid):  # a stray type in a payload: coerce text columns, retry
            for f in SCHEMAS[table]:
                if pa.types.is_string(f.type):
                    b[f.name] = [None if v is None else str(v) for v in b[f.name]]
            tab = pa.table(b, schema=SCHEMAS[table])
        if table not in self.writers:
            self.writers[table] = pq.ParquetWriter(self.out_dir / f"{table}.parquet.part", SCHEMAS[table],
                                                   compression="zstd")
        self.writers[table].write_table(tab)
        self.counts[table] += tab.num_rows
        self.buf[table] = {k: [] for k in b}

    def close(self):
        for table in SCHEMAS:
            self.flush(table)
            if table in self.writers:
                self.writers[table].close()
                (self.out_dir / f"{table}.parquet.part").replace(self.out_dir / f"{table}.parquet")
            else:  # empty table: still write it, so readers do not have to special-case it
                pq.write_table(pa.table({f.name: [] for f in SCHEMAS[table]}, schema=SCHEMAS[table]),
                               self.out_dir / f"{table}.parquet")


HW = mesh_pb2.HardwareModel
ROLE = config_pb2.Config.DeviceConfig.Role
REGION = config_pb2.Config.LoRaConfig.RegionCode
PRESET = config_pb2.Config.LoRaConfig.ModemPreset


def _enum(v, enum, default):
    """Enum from protobuf JSON: a name, or a number when the writer did not know the value."""
    if v is None:
        return default
    if isinstance(v, int):
        try:
            return enum.Name(v)
        except ValueError:
            return str(v)
    return str(v)


def _i(x, default=0):
    return default if x is None else int(x)


def _r(x, lo, hi, bad):
    """Header field with a valid range; corrupt values (seen in the dumps) -> `bad`."""
    try:
        v = int(x or 0)
    except (TypeError, ValueError):
        return bad
    return v if lo <= v <= hi else bad


def emit(sink, t, gw, p, channel_id, portnum, payload):
    """One packet copy -> header row (+ payload rows for the types we use).

    p: MeshPacket as a camelCase dict (protobuf JSON: absent field = default value).
    payload: decoded payload as a camelCase dict, or None.
    """
    frm, pid = _i(p.get("from")), _i(p.get("id"))
    tm = p.get("transportMechanism", 0)
    sink.add("packets", t=t, gw=gw, **{"from": frm}, to=_i(p.get("to")), id=pid,
             hop_start=_r(p.get("hopStart"), 0, 7, -1), hop_limit=_r(p.get("hopLimit"), 0, 7, -1),
             rx_snr=float(p.get("rxSnr") or 0.0), rx_rssi=_r(p.get("rxRssi"), -200, 50, 0),
             relay_node=_r(p.get("relayNode"), 0, 255, 0),
             transport=TRANSPORT.get(tm, 0) if isinstance(tm, str) else _r(tm, 0, 100, 0),
             portnum=-1 if portnum is None else _r(portnum, 0, 30000, -1), channel_id=channel_id)
    if not payload or not isinstance(payload, dict):
        return
    if portnum == PORT["POSITION_APP"] and payload.get("latitudeI") and payload.get("longitudeI"):
        sink.add("positions", t=t, node=frm, id=pid, lat=payload["latitudeI"] / 1e7, lon=payload["longitudeI"] / 1e7,
                 alt=payload.get("altitude"), prec=_r(payload.get("precisionBits"), 0, 32, 0), src="position")
    elif portnum == PORT["NODEINFO_APP"]:
        sink.add("nodeinfo", t=t, node=frm, hw=_enum(payload.get("hwModel"), HW, "UNSET"),
                 role=_enum(payload.get("role"), ROLE, "CLIENT"), src="nodeinfo")
    elif portnum == PORT["MAP_REPORT_APP"]:
        fw = payload.get("firmwareVersion")
        sink.add("nodeinfo", t=t, node=frm, hw=_enum(payload.get("hwModel"), HW, "UNSET"),
                 role=_enum(payload.get("role"), ROLE, "CLIENT"), region=_enum(payload.get("region"), REGION, "UNSET"),
                 preset=_enum(payload.get("modemPreset"), PRESET, "LONG_FAST"), fw=None if fw is None else str(fw),
                 src="map_report")
        if payload.get("latitudeI") and payload.get("longitudeI"):
            sink.add("positions", t=t, node=frm, id=pid, lat=payload["latitudeI"] / 1e7,
                     lon=payload["longitudeI"] / 1e7, alt=payload.get("altitude"),
                     prec=_r(payload.get("positionPrecision"), 0, 32, 0), src="map_report")
    elif portnum == PORT["TRACEROUTE_APP"]:
        def snr(v):  # int8 SNR*4; -128 = unknown
            return [None if x == UNKNOWN_SNR else x / 4 for x in (v or [])]
        dec = p.get("decoded") or {}
        sink.add("traceroutes", t=t, gw=gw, **{"from": frm}, to=_i(p.get("to")), id=pid,
                 request_id=_i(dec.get("requestId", payload.get("_request_id"))),
                 want_response=bool(dec.get("wantResponse", payload.get("_want_response", False))),
                 route=[int(x) for x in payload.get("route", [])], snr_towards=snr(payload.get("snrTowards")),
                 route_back=[int(x) for x in payload.get("routeBack", [])], snr_back=snr(payload.get("snrBack")))
    elif portnum == PORT["NEIGHBORINFO_APP"]:
        rep = _i(payload.get("nodeId"), frm)
        for nb in payload.get("neighbors", []) or []:
            if nb.get("nodeId"):
                sink.add("neighbours", t=t, reporter=rep, neighbour=int(nb["nodeId"]), snr=nb.get("snr", 0.0), id=pid)


# ---------------------------------------------------------------- ONEmesh dump

_S = r"'(?:[^'\\]|\\.)*'"
ROW = re.compile(
    r"\((\d+),(\d+|NULL),(\d),(\d),(" + _S + r"),(NULL|" + _S + r"),(\d+|NULL),(\d+|NULL),(\d+|NULL),(-?\d+|NULL),"
    r"('[^']*'),(\d+),(\d+),(\d+),(\d+),(NULL|" + _S + r"),(NULL|" + _S + r"),(-?\d+|NULL),(NULL|" + _S + r")\)")
_ESC = {"0": "\0", "n": "\n", "r": "\r", "t": "\t", "Z": "\x1a", "b": "\b"}


def _unq(s):
    """MySQL dump literal -> str / None."""
    if s == "NULL":
        return None
    s = s[1:-1]
    return re.sub(r"\\(.)", lambda m: _ESC.get(m.group(1), m.group(1)), s) if "\\" in s else s


def import_dump(zip_path, sink, progress=print, max_lines=None):
    z = zipfile.ZipFile(zip_path)
    member = z.namelist()[0]
    n = kept = lines = 0
    t0 = time.time()
    with z.open(member) as fh:
        for line in fh:
            if not line.startswith(b"INSERT INTO"):
                continue
            for m in ROW.finditer(line.decode("utf-8", "replace")):
                n += 1
                g = m.groups()
                if not g[4].startswith("'" + TOPIC_PREFIX):
                    continue
                env = json.loads(_unq(g[15]) or "{}")
                p = env.get("packet") or {}
                gw_s = env.get("gatewayId") or ""
                if not re.fullmatch(r"![0-9a-f]{8}", gw_s):
                    continue
                ts = g[10][1:-1]
                created = datetime.strptime(ts if "." in ts else ts + ".0", "%Y-%m-%d %H:%M:%S.%f").replace(
                    tzinfo=timezone.utc)
                portnum = None if g[9] == "NULL" else int(g[9])
                payload = None
                if portnum in PORT.values():
                    try:
                        payload = json.loads(_unq(g[16]) or "null")
                    except ValueError:
                        payload = None
                emit(sink, created.timestamp(), int(gw_s[1:], 16), p, env.get("channelId"), portnum, payload)
                kept += 1
            lines += 1
            if max_lines and lines >= max_lines:
                break
            if n and n % 2_000_000 < 1600:
                progress(f"{zip_path.name}: {n} rows read, {kept} Moscow, {time.time() - t0:.0f} s")
    return n, kept


# ---------------------------------------------------------------- our collector

COLLECTOR_HEADER = {"hop_start": "hopStart", "hop_limit": "hopLimit", "rx_snr": "rxSnr", "rx_rssi": "rxRssi",
                    "relay_node": "relayNode", "transport_mechanism": "transportMechanism", "id": "id",
                    "from": "from", "to": "to"}


def import_collector(mqtt_dir, sink, progress=print, until=None):
    n = 0
    for f in sorted(Path(mqtt_dir).glob("*/*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if until is not None and r["t"] > until:
                    continue
                gw_s = r.get("gateway_id") or ""
                if not re.fullmatch(r"![0-9a-f]{8}", gw_s):
                    continue
                p = {v: r.get(k) for k, v in COLLECTOR_HEADER.items()}
                p["decoded"] = {"requestId": r.get("request_id"), "wantResponse": r.get("want_response")}
                pn = r.get("portnum")
                portnum = portnums_pb2.PortNum.Value(pn) if pn in portnums_pb2.PortNum.keys() else None
                emit(sink, r["t"], int(gw_s[1:], 16), p, r.get("channel_id"), portnum, r.get("payload"))
                n += 1
        progress(f"{f.parent.name}/{f.name}: {n} records")
    return n, n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dump", help="ONEmesh dump zip")
    g.add_argument("--collector", action="store_true", help="import data/raw/mqtt")
    ap.add_argument("--period", help="output folder name (default: from the source)")
    ap.add_argument("--output", type=Path, help="explicit output directory, outside the default period store")
    ap.add_argument("--until", help="collector cutoff in ISO 8601 with timezone, e.g. 2026-11-18T15:46:39Z")
    args = ap.parse_args()
    until = None
    if args.until:
        if not args.collector:
            ap.error("--until is only supported with --collector")
        cutoff = datetime.fromisoformat(args.until)
        if cutoff.tzinfo is None:
            ap.error("--until must include a timezone")
        until = cutoff.timestamp()
    if args.dump:
        src = Path(args.dump)
        period = args.period or "dump_" + src.stem.rsplit("_", 1)[-1]
    else:
        src = ROOT / "data" / "raw" / "mqtt"
        period = args.period or "collector"
    out = args.output or DERIVED / period
    sink = Sink(out)
    t0 = time.time()
    read, kept = (import_dump(src, sink) if args.dump else
                  import_collector(src, sink, progress=lambda *_: None, until=until))
    sink.close()
    meta = dict(source=str(src.name), period=period, rows_read=read, moscow_rows=kept, tables=sink.counts,
                imported=datetime.now(timezone.utc).isoformat(), seconds=round(time.time() - t0))
    if until is not None:
        meta["until"] = datetime.fromtimestamp(until, timezone.utc).isoformat()
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
