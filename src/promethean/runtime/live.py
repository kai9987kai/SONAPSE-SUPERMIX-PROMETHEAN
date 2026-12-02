"""Live continued training ("live mode"): resume from the latest finished model and keep training
in a background thread, exposing real metrics for a UI to poll. The UI never computes updates.

Optimisers (kept separate, as PROMPT §5C requires):
  dust      - faithful reduced-scale Dust reference (strictly forward-only, backward_evals == 0)
  nodepert  - simplified antithetic node-perturbation baseline (forward-only)
  backprop  - conventional backprop baseline (labelled HYBRID/BASELINE in every record)

Data discipline: updates use only the train split; the live curve and live examples use the
validation split; the frozen test split is evaluated only when a checkpoint is saved (reported,
never used for any decision here).

Checkpoints: every save writes checkpoints/live/<name>.npz with float32 weights (safe .npz, loaded
with allow_pickle=False) plus an int8 export next to it, and a JSON sidecar with provenance
(parent checkpoint, optimiser, steps, metrics). "Latest finished model" = the newest float live
checkpoint if any, else the newest exported int8 checkpoint in checkpoints/.
"""
from __future__ import annotations
import hashlib, io, json, threading, time
from pathlib import Path
import numpy as np

from ..core.nn import MLP, xent, softmax
from ..core import backprop
from ..dust.reference import DustTrainer
from ..dust.nodepert import ForwardOnlyTrainer
from ..morphogenesis.structural import grow, prune
from ..compression.export import export_int8, load_int8
from ..evaluation.data import data
from .utils import atomic_write_bytes, atomic_write_json

OPTIMISERS = ("dust", "nodepert", "backprop")


def _per_example_xent(o, y):
    return xent(o, y, reduce=False)


def find_latest(ckpt_dir: Path):
    live = sorted((p for p in (ckpt_dir / "live").glob("*.npz") if not p.stem.endswith("_int8")),
                  key=lambda p: p.stat().st_mtime)
    if live:
        return live[-1]
    exp = [p for p in ckpt_dir.glob("*.npz")]
    exp = [p for p in exp if _input_dim(p) == 64]
    return max(exp, key=lambda p: p.stat().st_mtime) if exp else None


def _input_dim(p):
    try:
        z = np.load(p, allow_pickle=False)
        return z["W0"].shape[0] if "W0" in z.files else None
    except Exception:
        return None


def load_model(path: Path) -> MLP:
    z = np.load(path, allow_pickle=False)
    m = MLP.__new__(MLP)
    if "fmt" in z.files and bytes(z["fmt"]).decode() == "promethean-live-f32":
        n = len([k for k in z.files if k.startswith("W")])
        m.layers = [[z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)] for i in range(n)]
    else:   # exported int8 -> dequantised float (continuation starts from the deployed weights)
        m.layers = [[W.astype(np.float64), b.astype(np.float64)] for W, b in load_int8(path)]
    return m


def save_float(m: MLP, path: Path):
    buf = io.BytesIO()
    arrs = {f"W{i}": W.astype(np.float32) for i, (W, _) in enumerate(m.layers)}
    arrs |= {f"b{i}": b.astype(np.float32) for i, (_, b) in enumerate(m.layers)}
    np.savez_compressed(buf, fmt=np.frombuffer(b"promethean-live-f32", np.uint8), **arrs)
    data_ = buf.getvalue()
    atomic_write_bytes(path, data_)
    return hashlib.sha256(data_).hexdigest()


class LiveTrainer:
    def __init__(self, root: Path, n_examples=24, seed=0):
        self.root = Path(root)
        self.ckpt_dir = self.root / "checkpoints"
        (self.ckpt_dir / "live").mkdir(parents=True, exist_ok=True)
        D = data()
        self.Xtr, self.ytr = D["Xtr"], D["ytr"]
        self.Xva, self.yva = D["Xva"], D["yva"]
        self.Xte, self.yte = D["Xte"], D["yte"]
        r = np.random.default_rng(seed)
        self.ex_idx = np.sort(r.choice(len(self.Xva), n_examples, replace=False))
        self.lock = threading.RLock()
        self.thread = None
        self.running = False
        self.rng = np.random.default_rng(seed)
        self.events = []
        self.load_latest()

    # ---------- model management ----------
    def load_latest(self, path: Path | None = None):
        self.stop()   # outside the lock: the training thread takes the lock each step
        with self.lock:
            p = Path(path) if path else find_latest(self.ckpt_dir)
            if p is None:
                self.model = MLP([64, 32, 10], np.random.default_rng(0)); self.parent = None
            else:
                self.model = load_model(p); self.parent = p.relative_to(self.root).as_posix()
            self.step_n, self.fevals, self.bevals, self.samples = 0, 0, 0, 0
            self.curve = []
            self.trainer = None
            self.opt = "dust"
            self.lr = 0.05
            self.batch = 64
            self.t_train = 0.0
            self._event("loaded", f"{self.parent or 'fresh 64-32-10 init'}  arch={self.model.sizes}")
            self._eval()
            return self.parent

    def _make_trainer(self):
        if self.opt == "dust":
            return DustTrainer(self.model, _per_example_xent, lr=self.lr, rng=self.rng)
        if self.opt == "nodepert":
            return ForwardOnlyTrainer(self.model, _per_example_xent, lr=self.lr * 0.2, rng=self.rng)
        return None

    def configure(self, opt=None, lr=None, batch=None):
        with self.lock:
            if opt and opt not in OPTIMISERS:
                raise ValueError(f"optimiser must be one of {OPTIMISERS}")
            changed = (opt and opt != self.opt) or (lr and lr != self.lr)
            self.opt = opt or self.opt
            self.lr = float(lr or self.lr)
            self.batch = int(batch or self.batch)
            if changed:
                self.trainer = None
                self._event("config", f"optimiser={self.opt} lr={self.lr} batch={self.batch}")

    # ---------- training loop ----------
    def start(self):
        with self.lock:
            if self.running:
                return
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            self._event("start", f"training with {self.opt}")

    def stop(self):
        self.running = False
        t = self.thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=10)
        self.thread = None

    def pause(self):
        with self.lock:
            was = self.running
        self.stop()
        if was:
            self._event("pause", f"paused at step {self.step_n}")

    def _one_step(self):
        j = self.rng.integers(0, len(self.Xtr), self.batch)
        x, y = self.Xtr[j], self.ytr[j]
        t0 = time.perf_counter()
        if self.opt == "backprop":
            for i, (gW, gb) in enumerate(backprop.grads(self.model, x, y)):
                self.model.layers[i][0] -= self.lr * gW
                self.model.layers[i][1] -= self.lr * gb
            self.fevals += 1; self.bevals += 1
        else:
            if self.trainer is None:
                self.trainer = self._make_trainer()
            before = self.trainer.forward_evals
            self.trainer.step(x, y)
            self.fevals += self.trainer.forward_evals - before
            assert self.trainer.backward_evals == 0
        self.t_train += time.perf_counter() - t0
        self.step_n += 1; self.samples += len(x)

    def _loop(self):
        last_eval = 0.0
        while self.running:
            with self.lock:
                self._one_step()
                if time.time() - last_eval > 0.4:
                    self._eval(); last_eval = time.time()
            time.sleep(0.001)

    def _eval(self):
        out = self.model.forward(self.Xva)
        tr = self.model.forward(self.Xtr[:400])
        self.val_acc = float((out.argmax(1) == self.yva).mean())
        self.val_loss = float(xent(out, self.yva))
        self.train_loss = float(xent(tr, self.ytr[:400]))
        self.curve.append({"step": self.step_n, "val_acc": self.val_acc, "val_loss": self.val_loss,
                           "train_loss": self.train_loss, "opt": self.opt})
        self.curve = self.curve[-2000:]

    # ---------- structure ----------
    def grow(self, n=4):
        with self.lock:
            before = self.model.sizes[1]
            self.model = grow(self.model, 0, int(n), self.rng)
            self.trainer = None
            self._event("grow", f"hidden {before} -> {self.model.sizes[1]} (function-preserving init)")
            self._eval()

    def prune(self, frac=0.2, method="representation"):
        with self.lock:
            before = self.model.sizes[1]
            self.model = prune(self.model, self.Xva, 0, float(frac), method, self.rng)
            self.trainer = None
            self._event("prune", f"{method} {frac:.0%}: hidden {before} -> {self.model.sizes[1]} (scored on validation)")
            self._eval()

    # ---------- views ----------
    def status(self):
        with self.lock:
            m = self.model
            ex_x = self.Xva[self.ex_idx]
            p = softmax(m.forward(ex_x))
            h = m.hidden(ex_x[:1], 0)[0]
            return {
                "running": self.running, "optimiser": self.opt, "lr": self.lr, "batch": self.batch,
                "strict_forward_only": self.opt != "backprop",
                "parent": self.parent, "arch": m.sizes, "params": m.n_params(),
                "step": self.step_n, "samples": self.samples, "forward_evals": self.fevals,
                "backward_evals": self.bevals, "train_seconds": round(self.t_train, 2),
                "val_acc": self.val_acc, "val_loss": self.val_loss, "train_loss": self.train_loss,
                "curve": self.curve[-400:],
                "examples": [{"x": ex_x[i].round(3).tolist(), "y": int(self.yva[k]),
                              "pred": int(p[i].argmax()), "conf": float(p[i].max())}
                             for i, k in enumerate(self.ex_idx)],
                "hidden_example0": h.tolist(),
                "W0_norms": np.linalg.norm(m.layers[0][0], axis=0).round(4).tolist(),
                "events": self.events[-30:],
            }

    def predict(self, x):
        with self.lock:
            out = self.model.forward(np.asarray(x, float).reshape(1, -1))[0]
            p = softmax(out[None])[0]
            return {"probs": p.tolist(), "pred": int(p.argmax()),
                    "hidden": self.model.hidden(np.asarray(x, float).reshape(1, -1), 0)[0].tolist()}

    def save(self):
        with self.lock:
            ts = time.strftime("%Y%m%d-%H%M%S")
            name = f"promethean_live_{self.opt}_{ts}"
            p = self.ckpt_dir / "live" / f"{name}.npz"
            sha = save_float(self.model, p)
            info = export_int8(self.model, self.ckpt_dir / "live" / f"{name}_int8.npz",
                               {"arch": self.model.sizes, "parent": self.parent, "optimiser": self.opt})
            test_acc = float((self.model.forward(self.Xte).argmax(1) == self.yte).mean())
            q = load_int8(self.ckpt_dir / "live" / f"{name}_int8.npz")
            h = self.Xte
            for i, (W, b) in enumerate(q):
                h = h @ W + b
                h = np.maximum(h, 0) if i < len(q) - 1 else h
            meta = {"name": name, "parent": self.parent, "optimiser": self.opt,
                    "strict_forward_only_this_session": all(c["opt"] != "backprop" for c in self.curve),
                    "steps_this_session": self.step_n, "samples": self.samples,
                    "forward_evals": self.fevals, "backward_evals": self.bevals,
                    "arch": self.model.sizes, "val_acc": self.val_acc, "test_acc_float": test_acc,
                    "test_acc_int8": float((h.argmax(1) == self.yte).mean()),
                    "float_sha256": sha, "int8_bytes": info["bytes"], "int8_sha256": info["sha256"],
                    "events": self.events}
            atomic_write_json(self.ckpt_dir / "live" / f"{name}.json", meta)
            self.parent = p.relative_to(self.root).as_posix()
            self._event("save", f"{name}  test(float)={test_acc:.4f} test(int8)={meta['test_acc_int8']:.4f}")
            return meta

    def _event(self, kind, msg):
        self.events.append({"t": time.strftime("%H:%M:%S"), "kind": kind, "msg": msg})
        self.events = self.events[-200:]
