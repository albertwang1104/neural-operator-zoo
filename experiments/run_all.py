"""Master runner for the Neural Operator Zoo reproducible CPU PDE benchmark suite.

Runs all 5 numerical PDE benchmarks sequentially with pinned seeds, logs wall-clock
times and achieved test relative L2 errors, and writes `public/data/pde/manifest.json`.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import OUTPUT_DIR, write_json
from experiments.pde_advection import run_advection_benchmark
from experiments.pde_antiderivative import run_antiderivative_benchmark
from experiments.pde_burgers import run_burgers_benchmark
from experiments.pde_darcy2d import run_darcy2d_benchmark
from experiments.pde_elliptic_interface2d import run_elliptic_interface2d_benchmark


def main(output_dir: Path = OUTPUT_DIR, seed: int = 42) -> None:
    t_total = time.perf_counter()
    print("=" * 72)
    print("Neural Operator Zoo — Reproducible CPU PDE Benchmark Suite (seed=42)")
    print("=" * 72)

    runners = [
        run_antiderivative_benchmark,
        run_advection_benchmark,
        run_burgers_benchmark,
        run_darcy2d_benchmark,
        run_elliptic_interface2d_benchmark,
    ]

    results = []
    for runner in runners:
        res = runner(output_dir=output_dir, seed=seed)
        results.append(res)

    manifest = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "problems": [r["manifest_entry"] for r in results],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_size = write_json(manifest_path, manifest)

    total_elapsed = time.perf_counter() - t_total
    print("=" * 72)
    print(f"All 5 benchmarks complete in {total_elapsed:.1f}s (manifest: {manifest_size / 1024:.1f} KB)")
    for r in results:
        entry = r["manifest_entry"]
        metrics = ", ".join(f"{m['id']}={m['meanRelL2']:.4f}" for m in r["models"])
        print(
            f"  - {entry['id']:22s} | {r['elapsed']:5.1f}s | "
            f"{r['size_bytes'] / 1024:6.1f} KB | {metrics}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
