"""
HTTP server of the operations prototype (`src/ops_server.py`), Python standard library only.

It listens on 127.0.0.1 and has no login, so do not expose it to a network. Endpoints:
  - `/` or `/ops.html`: Live Multi-Station Operations Console (`dashboard/ops.html`)
  - `/replay` or `/index.html`: Offline replay scenarios (`dashboard/index.html`)
  - `/api/overview`: Network KPIs, 11-station statuses, alert counts, benchmarks, latest poll run
  - `/api/stations/<station_id>?hours=168`: Sliding telemetry series + latest spectral frames + station alerts
  - `/api/alerts?status=ALL|OPEN`: Multi-station triage queue
  - `POST /api/alerts/<alert_id>/triage`: Update status / operator / note in SQLite
  - `GET /api/alerts/<alert_id>/export?format=irix|json`: IRIX-style XML or JSON export
  - `POST /api/poll`: Trigger live EPA RadNet + ASOS/Open-Meteo poll
  - `GET /api/probe/samples`: List bundled ANSI N42.42 sample files
  - `POST /api/probe/analyze-n42`: Analyze uploaded or selected ANSI N42.42 XML payload
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.live_ops_engine import (
    DEFAULT_DB_PATH,
    bootstrap_from_2026_cache,
    init_db,
    poll_live_network,
    triage_alert,
)
from src.spectroscopic_probe_adapter import PROBE_PROFILES, analyze_n42_spectrum, export_irix_incident_xml

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
SAMPLES_DIR = PROJECT_ROOT / "data/samples"
POLL_LOCK = threading.Lock()


def _load_benchmarks() -> dict[str, Any]:
    out: dict[str, Any] = {"adaptive": [], "probes": []}
    p_ad = PROJECT_ROOT / "data/processed/operational_adaptive_stage12_benchmark.csv"
    if p_ad.exists():
        df_ad = pd.read_csv(p_ad).fillna("")
        out["adaptive"] = df_ad.to_dict(orient="records")
    p_pr = PROJECT_ROOT / "data/processed/spectroscopic_probe_comparison.csv"
    if p_pr.exists():
        df_pr = pd.read_csv(p_pr).fillna("")
        out["probes"] = df_pr.to_dict(orient="records")
    return out


class OpsRequestHandler(BaseHTTPRequestHandler):
    server_version = "RadNetOps/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet concise request logging
        sys.stderr.write(f"[ops] {self.address_string()} - {format % args}\n")

    def _send_bytes(self, code: int, body: bytes, content_type: str, headers: dict[str, str] | None = None) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if headers:
                for k, v in headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected before reading full response
            return

    @staticmethod
    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: OpsRequestHandler._sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [OpsRequestHandler._sanitize_json(v) for v in obj]
        return obj

    def _send_json(self, code: int, payload: Any) -> None:
        raw = json.dumps(self._sanitize_json(payload), allow_nan=False).encode("utf-8")
        self._send_bytes(code, raw, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 8 * 1024 * 1024:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path.name}"})
            return
        self._send_bytes(HTTPStatus.OK, path.read_bytes(), content_type)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        try:
            if path in ("/favicon.ico", "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
                self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
                return
            if path in ("/", "/ops", "/ops.html"):
                self._serve_file(DASHBOARD_DIR / "ops.html", "text/html; charset=utf-8")
                return
            if path in ("/replay", "/index.html"):
                self._serve_file(DASHBOARD_DIR / "index.html", "text/html; charset=utf-8")
                return
            if path == "/replay_data.js":
                self._serve_file(DASHBOARD_DIR / "replay_data.js", "application/javascript; charset=utf-8")
                return
            if path == "/replay_data.json":
                self._serve_file(DASHBOARD_DIR / "replay_data.json", "application/json; charset=utf-8")
                return

            if path == "/api/overview":
                conn = init_db(DEFAULT_DB_PATH)
                stations = [dict(r) for r in conn.execute("SELECT * FROM stations ORDER BY role, name").fetchall()]
                open_alerts = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT a.*, s.name AS station_name FROM alerts a JOIN stations s ON a.station_id = s.station_id ORDER BY CASE a.status WHEN 'OPEN' THEN 0 ELSE 1 END, a.latest_utc DESC LIMIT 50"
                    ).fetchall()
                ]
                last_poll = conn.execute("SELECT * FROM poll_runs ORDER BY run_id DESC LIMIT 1").fetchone()
                total_rows = conn.execute("SELECT COUNT(*) FROM telemetry_hourly").fetchone()[0]
                conn.close()

                online_count = sum(1 for s in stations if s["online_status"] == "ONLINE")
                drift_count = sum(1 for s in stations if s["drift_state"] not in ("NORMAL", "OFFLINE"))
                open_cnt = sum(1 for a in open_alerts if a["status"] == "OPEN")
                washout_cnt = sum(1 for a in open_alerts if a["status"] == "RESOLVED_WASHOUT")

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "kpis": {
                            "total_stations": len(stations),
                            "online_stations": online_count,
                            "offline_stations": len(stations) - online_count,
                            "open_alerts": open_cnt,
                            "drift_active": drift_count,
                            "suppressed_washouts": washout_cnt,
                            "stored_hourly_rows": int(total_rows),
                        },
                        "stations": stations,
                        "alerts_preview": open_alerts[:12],
                        "last_poll": dict(last_poll) if last_poll else None,
                        "benchmarks": _load_benchmarks(),
                        "probe_profiles": PROBE_PROFILES,
                    },
                )
                return

            if path.startswith("/api/stations/"):
                st_id = path.split("/api/stations/", 1)[1].strip("/")
                hrs = min(720, max(24, int(qs.get("hours", ["168"])[0])))
                conn = init_db(DEFAULT_DB_PATH)
                st_row = conn.execute("SELECT * FROM stations WHERE station_id = ?", (st_id,)).fetchone()
                if st_row is None:
                    conn.close()
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown station: {st_id}"})
                    return
                rows = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM telemetry_hourly WHERE station_id = ? ORDER BY utc_hour DESC LIMIT ?",
                        (st_id, hrs),
                    ).fetchall()
                ]
                rows.reverse()
                for r in rows:
                    r["attr_probs"] = json.loads(r.pop("attr_probs_json") or "{}")
                    r["excess_channels"] = json.loads(r.pop("excess_channels_json") or "[]")
                    r["radon_basis"] = json.loads(r.pop("radon_basis_json") or "[]")
                st_alerts = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT * FROM alerts WHERE station_id = ? ORDER BY latest_utc DESC LIMIT 20", (st_id,)
                    ).fetchall()
                ]
                conn.close()
                self._send_json(HTTPStatus.OK, {"station": dict(st_row), "frames": rows, "alerts": st_alerts})
                return

            if path == "/api/alerts":
                status_filter = (qs.get("status", ["ALL"])[0]).upper()
                conn = init_db(DEFAULT_DB_PATH)
                if status_filter == "ALL":
                    q = "SELECT a.*, s.name AS station_name, s.climate FROM alerts a JOIN stations s ON a.station_id = s.station_id ORDER BY CASE a.status WHEN 'OPEN' THEN 0 WHEN 'ACKNOWLEDGED' THEN 1 WHEN 'ESCALATED_INCIDENT' THEN 2 ELSE 3 END, a.latest_utc DESC"
                    rows = [dict(r) for r in conn.execute(q).fetchall()]
                else:
                    q = "SELECT a.*, s.name AS station_name, s.climate FROM alerts a JOIN stations s ON a.station_id = s.station_id WHERE a.status = ? ORDER BY a.latest_utc DESC"
                    rows = [dict(r) for r in conn.execute(q, (status_filter,)).fetchall()]
                conn.close()
                self._send_json(HTTPStatus.OK, {"alerts": rows})
                return

            if path.startswith("/api/alerts/") and path.endswith("/export"):
                parts = path.strip("/").split("/")
                alert_id = int(parts[2])
                fmt = (qs.get("format", ["irix"])[0]).lower()
                conn = init_db(DEFAULT_DB_PATH)
                al = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
                if al is None:
                    conn.close()
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Alert not found"})
                    return
                st = conn.execute("SELECT * FROM stations WHERE station_id = ?", (al["station_id"],)).fetchone()
                conn.close()
                al_d, st_d = dict(al), (dict(st) if st else {"station_id": al["station_id"]})
                if fmt == "json":
                    self._send_json(HTTPStatus.OK, {"alert": al_d, "station": st_d})
                else:
                    xml_txt = export_irix_incident_xml(al_d, st_d)
                    self._send_bytes(
                        HTTPStatus.OK,
                        xml_txt.encode("utf-8"),
                        "application/xml; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="irix_alert_{alert_id}.xml"'},
                    )
                return

            if path == "/api/probe/samples":
                SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
                files = sorted([p.name for p in SAMPLES_DIR.glob("*.n42")])
                self._send_json(HTTPStatus.OK, {"samples": files})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _is_same_origin(self) -> bool:
        """True unless a web page from another site sent the request."""
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == self.headers.get("Host")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if not self._is_same_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin requests are not allowed"})
            return
        try:
            if path.startswith("/api/alerts/") and path.endswith("/triage"):
                alert_id = int(path.strip("/").split("/")[2])
                body = self._read_json_body()
                try:
                    updated = triage_alert(
                        alert_id=alert_id,
                        new_status=str(body.get("status", "ACKNOWLEDGED")).upper(),
                        operator_name=str(body.get("operator_name", "Duty Officer")),
                        operator_note=str(body.get("operator_note", "")),
                        db_path=DEFAULT_DB_PATH,
                    )
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"alert": updated})
                return

            if path == "/api/poll":
                if not POLL_LOCK.acquire(blocking=False):
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {"status": "ALREADY_RUNNING", "error": "Live poll already in progress."},
                    )
                    return
                try:
                    res = poll_live_network(DEFAULT_DB_PATH, timeout=20)
                finally:
                    POLL_LOCK.release()
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/probe/analyze-n42":
                body = self._read_json_body()
                xml_str = body.get("xml")
                sample_name = body.get("sample_name")
                if not xml_str and sample_name:
                    target = SAMPLES_DIR / Path(str(sample_name)).name
                    if not target.exists():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Sample not found: {sample_name}"})
                        return
                    xml_str = target.read_text(encoding="utf-8")
                if not xml_str:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide 'xml' or 'sample_name'"})
                    return
                analysis = analyze_n42_spectrum(str(xml_str))
                self._send_json(HTTPStatus.OK, analysis)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST endpoint: {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="RadNet Multi-Station Live Operations Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--poll-interval-min", type=int, default=0, help="Background live polling interval in minutes (0 = manual/API only)")
    args = parser.parse_args()

    if not DEFAULT_DB_PATH.exists():
        print("SQLite DB missing; bootstrapping from 2026 cache...")
        bootstrap_from_2026_cache(DEFAULT_DB_PATH)

    if args.poll_interval_min > 0:
        def _bg_poller() -> None:
            while True:
                time.sleep(args.poll_interval_min * 60)
                with POLL_LOCK:
                    try:
                        poll_live_network(DEFAULT_DB_PATH, timeout=20)
                    except Exception as exc:
                        sys.stderr.write(f"[ops-poller] Error: {exc}\n")

        threading.Thread(target=_bg_poller, daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), OpsRequestHandler)
    print(f"RadNet Live Operations Console serving at http://{args.host}:{args.port}/ (Replays at /replay)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Ops server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
