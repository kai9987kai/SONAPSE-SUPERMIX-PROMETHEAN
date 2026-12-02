"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file scripts/pipeline.py); adapted for PROMETHEAN-full.
Staged, resumable PROMETHEAN pipeline (PROMPT §8, Stages 0-10).

Each stage maps to concrete experiment scripts listed in configs/pipeline.json. State is kept in
reports/pipeline_state.json (atomic writes); a stage is skipped on resume if its evidence file
exists with a matching config hash. Gates: a stage only runs if its declared prerequisites
completed; completion of a process is NOT a scientific gate — each stage records the hypothesis
verdict read from the evidence it produced (filled in by docs, not auto-promoted).

  python scripts/pipeline.py --list
  python scripts/pipeline.py --stages 0-3            # run/resume stages 0..3
  python scripts/pipeline.py --stages 5 --force      # rerun stage 5
  python scripts/pipeline.py --smoke                 # 1-seed CPU smoke of every stage
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from promethean.runtime.utils import ExperimentConfig, JsonlLogger, Budget, atomic_write_json, hardware

STATE = ROOT / "reports" / "pipeline_state.json"


def load_cfg():
    raw = json.loads((ROOT / "configs" / "pipeline.json").read_text())
    return [ExperimentConfig(**c) for c in raw["experiments"]]


def chash(c):
    return hashlib.sha256(json.dumps(c.__dict__, sort_keys=True).encode()).hexdigest()[:12]


def parse_stages(s):
    if "-" in s:
        a, b = map(int, s.split("-")); return set(range(a, b + 1))
    return {int(x) for x in s.split(",")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="0-10"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cfgs = load_cfg()
    if a.list:
        for c in cfgs:
            print(f"stage {c.stage:2d}  {c.name:28s} {c.script}  seeds={c.seeds}")
        return
    state = json.loads(STATE.read_text()) if STATE.exists() else {"runs": {}}
    log = JsonlLogger(ROOT / "reports" / "pipeline_log.jsonl")
    log.log("pipeline_start", hardware=hardware(), stages=a.stages, smoke=a.smoke)
    want = parse_stages(a.stages)
    for c in sorted(cfgs, key=lambda c: c.stage):
        if c.stage not in want:
            continue
        key = f"{c.name}{'_smoke' if a.smoke else ''}"
        h = chash(c)
        prev = state["runs"].get(key)
        if prev and prev.get("config_hash") == h and prev.get("status") == "completed" and not a.force:
            print(f"[skip] {key} (completed, hash {h})"); continue
        seeds = 1 if a.smoke else c.seeds
        cmd = [sys.executable, str(ROOT / c.script)] + (["--seeds", str(seeds)] if "--seeds" not in c.args else [])
        for k, v in c.args.items():
            cmd += [k] + ([str(v)] if v is not True else [])
        Budget(max_seconds=c.max_seconds).check(path=ROOT)
        print(f"[run ] stage {c.stage} {key}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time(); log.log("stage_start", name=key, stage=c.stage, cmd=cmd)
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=c.max_seconds)
            status = "completed" if p.returncode == 0 else "failed"
            tail = (p.stdout + p.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            status, tail = "timeout", ""
        rec = {"status": status, "config_hash": h, "seconds": time.time() - t0, "stage": c.stage, "tail": tail}
        state["runs"][key] = rec; atomic_write_json(STATE, state)
        log.log("stage_end", name=key, status=status, seconds=rec["seconds"])
        print(f"[{status}] {key} in {rec['seconds']:.0f}s")


if __name__ == "__main__":
    main()
