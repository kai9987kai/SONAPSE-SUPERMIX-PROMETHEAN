"""Register evidence files into the local NEXUS store under project_id PROMETHEAN-full (no sync/upload).
Usage: python scripts/register.py evidence/<file>.json [...]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from promethean.evidence.registry import register
for f in sys.argv[1:]:
    print(f, register(f))
