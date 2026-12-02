"""PROMETHEAN dashboard server: static dashboard + live inference + LIVE TRAINING (stdlib only).

Listens on 127.0.0.1 only. The UI never computes model updates; all training happens in
promethean.runtime.live.LiveTrainer (engine), which this server only drives.

Inference (exported checkpoints, rescanned on every request so new saves appear):
  GET  /api/models                 exported models (checkpoints/*.npz, checkpoints/live/*_int8.npz) + frozen-test acc
  GET  /api/sample?i=N             one frozen-test image + label
  POST /api/predict {model, x}     probabilities + hidden activations of an exported model
Live training (continues from the latest finished model):
  GET  /api/train/status           metrics, curve, live examples, events
  POST /api/train/start | pause | save | load_latest
  POST /api/train/config {optimiser, lr, batch}
  POST /api/train/grow {n}         POST /api/train/prune {frac, method}
  POST /api/train/predict {x}      run the model that is training right now

Run:  python dashboard/server.py [port]   ->  http://127.0.0.1:8770/
"""
import json, sys, time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from promethean.compression.export import load_int8, load_compact
from promethean.evaluation.data import data
from promethean.runtime.live import LiveTrainer

D = data()
XTE, YTE = D["Xte"].astype(np.float32), D["yte"]
LIVE = None   # created lazily so the static dashboard starts instantly


def live():
    global LIVE
    if LIVE is None:
        LIVE = LiveTrainer(ROOT)
    return LIVE


def forward(layers, x):
    acts, h = [], x
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
        acts.append(h)
    return acts


def load_any(p):
    try:
        return load_compact(p), "compact"
    except Exception:
        return load_int8(p), "int8"


_CACHE = {}


def models():
    """Exported (deployable) checkpoints only; float live checkpoints are training state."""
    paths = sorted((ROOT / "checkpoints").glob("*.npz")) + sorted((ROOT / "checkpoints" / "live").glob("*_int8.npz"))
    out = {}
    for p in paths:
        key = (str(p), p.stat().st_mtime)
        if key not in _CACHE:
            try:
                layers, fmt = load_any(p)
                if layers[0][0].shape[0] != 64:
                    continue
                accv = float((forward(layers, XTE)[-1].argmax(1) == YTE).mean())
                trainer = ("live continued: " + p.stem.split("_")[2]) if "live" in p.parts else \
                          ("dust (forward-only)" if "dust" in p.stem else "simplified perturbation (forward-only)")
                _CACHE[key] = {"layers": layers, "info": {
                    "name": p.stem, "format": fmt, "bytes": p.stat().st_size, "test_acc": accv,
                    "arch": [64] + [W.shape[1] for W, _ in layers], "trainer": trainer, "mtime": p.stat().st_mtime}}
            except Exception as e:
                print("skip", p.name, e); continue
        out[p.stem] = _CACHE[key]
    return out


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT / "dashboard"), **k)

    def end_headers(self):
        # data.json and the pages are rebuilt in place; never let the browser show a stale copy
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 100_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path.startswith("/api/models"):
            return self._json(sorted((m["info"] for m in models().values()), key=lambda i: -i["test_acc"]))
        if self.path.startswith("/api/sample"):
            try:
                i = int(self.path.split("i=")[1]) % len(YTE)
            except Exception:
                i = int(np.random.randint(len(YTE)))
            return self._json({"i": i, "x": XTE[i].tolist(), "y": int(YTE[i])})
        if self.path.startswith("/api/train/status"):
            return self._json(live().status())
        return super().do_GET()

    def do_POST(self):
        try:
            req = self._body()
            p = self.path
            if p.startswith("/api/predict"):
                m = models()[req["model"]]
                x = np.clip(np.asarray(req["x"], np.float32).reshape(1, 64), 0, 1)
                t0 = time.perf_counter(); acts = forward(m["layers"], x); dt = (time.perf_counter() - t0) * 1e3
                z = acts[-1][0]; pr = np.exp(z - z.max()); pr /= pr.sum()
                return self._json({"probs": pr.tolist(), "pred": int(pr.argmax()), "latency_ms": dt,
                                   "hidden": [a[0].tolist() for a in acts[:-1]]})
            L = live()
            if p == "/api/train/start":
                L.start(); return self._json({"ok": True})
            if p == "/api/train/pause":
                L.pause(); return self._json({"ok": True})
            if p == "/api/train/config":
                L.configure(req.get("optimiser"), req.get("lr"), req.get("batch")); return self._json({"ok": True})
            if p == "/api/train/grow":
                L.grow(int(req.get("n", 4))); return self._json({"ok": True})
            if p == "/api/train/prune":
                L.prune(float(req.get("frac", 0.2)), req.get("method", "representation")); return self._json({"ok": True})
            if p == "/api/train/save":
                return self._json(L.save())
            if p == "/api/train/load_latest":
                return self._json({"parent": L.load_latest()})
            if p == "/api/train/predict":
                x = np.clip(np.asarray(req["x"], float).reshape(1, 64), 0, 1)
                return self._json(L.predict(x))
            return self._json({"error": "not found"}, 404)
        except KeyError as e:
            return self._json({"error": f"unknown {e}"}, 400)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
    print(f"PROMETHEAN dashboard: http://127.0.0.1:{port}/   live inference: /live.html   live training: /train.html", flush=True)
    # Windows lets SO_REUSEADDR sockets share a port, so a stale server would silently answer
    # requests meant for this one. Refuse to start if the port is taken.
    ThreadingHTTPServer.allow_reuse_address = False
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    except OSError as e:
        sys.exit(f"port {port} is already in use ({e}); stop the other server or pass another port")
    srv.serve_forever()
