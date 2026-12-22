"""Unified CLI entrypoint for FIRELINE & THE BLACKOUT.

Delegates directly to authoritative existing modules without duplicating logic:
  python scripts/run.py --mode server    # Start FastAPI + WebGL 3D UI on 127.0.0.1:8000
  python scripts/run.py --mode verify    # Run Stage 10 15-check verification & direct Stage 8 CSV eval
  python scripts/run.py --mode blackout  # Regenerate Stage 8 40,960 blind + 20,480 CAL01 exports
  python scripts/run.py --mode tests     # Run all 9 automated test suites sequentially
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_SUITES = [
    "test_pipeline.py",
    "test_stage2_preprocessing.py",
    "test_stage02_audit.py",
    "test_stage3_state_estimation.py",
    "test_stage3d_redteam.py",
    "test_stage4_predictive_engine.py",
    "test_stage5_hybrid_simulation.py",
    "test_stage6_11_end_to_end.py",
    "test_audit_suite.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="FIRELINE & THE BLACKOUT canonical runner")
    parser.add_argument(
        "--mode",
        choices=("server", "verify", "blackout", "tests"),
        default="server",
        help="Execution mode (default: server)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="API host for server mode")
    parser.add_argument("--port", type=int, default=8000, help="API port for server mode")
    args = parser.parse_args()

    if args.mode == "server":
        return subprocess.call(
            [sys.executable, "-m", "uvicorn", "api.server:app", "--app-dir", str(BASE_DIR), "--host", args.host, "--port", str(args.port)]
        )
    if args.mode == "verify":
        return subprocess.call([sys.executable, str(BASE_DIR / "simulation" / "stage10_verification.py")])
    if args.mode == "blackout":
        return subprocess.call([sys.executable, str(BASE_DIR / "simulation" / "blackout_stage8.py")])
    if args.mode == "tests":
        for name in TEST_SUITES:
            print(f"\n=== RUNNING {name} ===", flush=True)
            rc = subprocess.call([sys.executable, str(BASE_DIR / "tests" / name)])
            if rc != 0:
                print(f"FAILED: {name} (exit {rc})", flush=True)
                return rc
        print("\nALL_9_SUITES_PASSED_CLEANLY", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
