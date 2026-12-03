"""ZERO UI web workbench for time-series-assignments.

Run:
    python ui.py --port 8000 --no-browser

Loads saved case_study/results.json and all saved figures across assignment1/,
assignment2/, and case_study/ without fabricating metrics, and exposes live
statsmodels stationarity & residual diagnostics (ADF, KPSS, Ljung-Box).
"""

import argparse
import json
import mimetypes
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None

import numpy as np

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
RESULTS_PATH = ROOT / "case_study" / "results.json"

FIGURE_GROUPS = {
    "assignment1": ROOT / "assignment1" / "figures",
    "assignment2": ROOT / "assignment2" / "figures",
    "case_study": ROOT / "case_study" / "figures",
}

SCRIPTS_CATALOG = [
    {"group": "assignment1", "path": "assignment1/generate_stationarity_demo.py", "purpose": "Q1: ADF and KPSS before/after differencing, ACF/PACF"},
    {"group": "assignment1", "path": "assignment1/generate_walkforward_diagram.py", "purpose": "Q3: Walk-forward expanding window validation diagram"},
    {"group": "assignment1", "path": "assignment1/generate_sarima_demo.py", "purpose": "Q4: Two SARIMA models compared on AIC/BIC"},
    {"group": "assignment2", "path": "assignment2/generate_lstm_figures.py", "purpose": "Q1: LSTM loss curve & forecast vs actual (Beijing PM2.5)"},
    {"group": "assignment2", "path": "assignment2/generate_mfcc_demo.py", "purpose": "Q2: MFCC + delta + delta-delta features (39-dim)"},
    {"group": "assignment2", "path": "assignment2/generate_garch_figure.py", "purpose": "Q3: GARCH(1,1) simulation & volatility clustering"},
    {"group": "case_study", "path": "case_study/case_study_analysis.py", "purpose": "Monthly retail sales: SARIMA selection, residual tests, 6-mo forecast"},
]

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml; charset=utf-8",
    ".ico": "image/x-icon",
}


def _build_sample_presets() -> dict:
    """Deterministic sample series matching repo scripts (badged SAMPLE)."""
    rng = np.random.default_rng(42)
    t = np.arange(60)
    retail = 80 + 0.9 * t + 12 * np.sin(2 * np.pi * (t % 12) / 12 - np.pi / 2) + rng.normal(0, 4.5, 60)

    rng2 = np.random.default_rng(7)
    ar1 = [0.0]
    for _ in range(59):
        ar1.append(0.45 * ar1[-1] + float(rng2.normal(0, 1.0)))

    rng3 = np.random.default_rng(11)
    garch_r = []
    sigma2 = 0.05 / (1.0 - 0.12 - 0.80)
    for _ in range(80):
        eps = float(rng3.normal(0, np.sqrt(sigma2)))
        garch_r.append(eps)
        sigma2 = 0.05 + 0.12 * (eps ** 2) + 0.80 * sigma2

    return {
        "retail": [round(float(v), 2) for v in retail],
        "stationary": [round(float(v), 3) for v in ar1],
        "garch": [round(float(v), 3) for v in garch_r],
    }


def load_overview() -> dict:
    with open(RESULTS_PATH, "r", encoding="utf-8") as fh:
        cs = json.load(fh)
    figures = []
    for group, directory in FIGURE_GROUPS.items():
        if directory.is_dir():
            for p in sorted(directory.glob("*.png")):
                figures.append({"group": group, "name": p.name, "url": f"/figures/{group}/{p.name}"})
    return {
        "repo": "time-series-assignments",
        "case_study": cs,
        "figures": figures,
        "scripts": SCRIPTS_CATALOG,
        "sample_presets": _build_sample_presets(),
    }


def run_diagnostics(values: list) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss

    if not isinstance(values, list) or len(values) < 15 or len(values) > 2000:
        raise ValueError("Provide between 15 and 2,000 numeric values.")
    arr = np.array([float(v) for v in values], dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("All series values must be finite numbers.")
    diff1 = np.diff(arr)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_r = adfuller(arr, autolag="AIC")
        kpss_r = kpss(arr, regression="c", nlags="auto")
        adf_d = adfuller(diff1, autolag="AIC")
        kpss_d = kpss(diff1, regression="c", nlags="auto")
        lb_d = acorr_ljungbox(diff1, lags=[min(6, max(1, len(diff1) // 4))], return_df=True)

    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "adf_raw": {
            "stat": float(adf_r[0]),
            "pvalue": float(adf_r[1]),
            "verdict": "stationary (p<0.05)" if adf_r[1] < 0.05 else "unit root not rejected",
        },
        "kpss_raw": {
            "stat": float(kpss_r[0]),
            "pvalue": float(kpss_r[1]),
            "verdict": "non-stationary (p<0.05)" if kpss_r[1] < 0.05 else "stationarity not rejected",
        },
        "adf_diff1": {
            "stat": float(adf_d[0]),
            "pvalue": float(adf_d[1]),
            "verdict": "stationary (p<0.05)" if adf_d[1] < 0.05 else "unit root not rejected",
        },
        "kpss_diff1": {
            "stat": float(kpss_d[0]),
            "pvalue": float(kpss_d[1]),
            "verdict": "non-stationary (p<0.05)" if kpss_d[1] < 0.05 else "stationarity not rejected",
        },
        "ljung_box_diff1": {
            "stat": float(lb_d["lb_stat"].iloc[0]),
            "pvalue": float(lb_d["lb_pvalue"].iloc[0]),
        },
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, base_dir: Path, rel_path: str):
        target = (base_dir / rel_path.lstrip("/")).resolve()
        if not str(target).startswith(str(base_dir.resolve())) or not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        data = target.read_bytes()
        ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._serve_file(UI_DIR, "index.html")
        elif path in ("/zero.css", "/app.js"):
            self._serve_file(UI_DIR, path)
        elif path.startswith("/figures/"):
            parts = path[len("/figures/"):].split("/", 1)
            if len(parts) == 2 and parts[0] in FIGURE_GROUPS:
                self._serve_file(FIGURE_GROUPS[parts[0]], parts[1])
            else:
                self._send_json(404, {"error": "unknown figure group"})
        elif path == "/api/overview":
            self._send_json(200, load_overview())
        else:
            self._send_json(404, {"error": f"unknown route: {path}"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        try:
            if path == "/api/diagnostics":
                self._send_json(200, run_diagnostics(payload.get("values", [])))
            else:
                self._send_json(404, {"error": f"unknown route: {path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="ZERO UI workbench for time-series-assignments")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"ZERO UI (time-series-assignments) listening on {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
