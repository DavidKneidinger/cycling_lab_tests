"""Master slide-figure generator exporting vector .pdf and 300-DPI .png figures across all modules."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_foundations_figures import generate_foundations_figures
from scripts.generate_lactate_figures import generate_lactate_figures
from scripts.generate_spiro_figures import generate_spiro_figures


def main() -> None:
    t0 = time.perf_counter()
    sections = [
        ("Module 0 — Foundations", generate_foundations_figures),
        ("Module 1 — Lactate", generate_lactate_figures),
        ("Module 2 — Spiroergometry", generate_spiro_figures),
    ]
    all_files: list[Path] = []
    for title, fn in sections:
        t_s = time.perf_counter()
        files = fn()
        dt = time.perf_counter() - t_s
        all_files.extend(files)
        print(f"\n[{title}] ({len(files)} files in {dt:.1f}s)")
        for path in files:
            size_kb = path.stat().st_size / 1024.0
            print(f"  - {path.relative_to(ROOT)} ({size_kb:.1f} KB)")

    total_dt = time.perf_counter() - t0
    print(f"\nDone: generated {len(all_files)} figure files (.pdf + 300-DPI .png) in {total_dt:.1f}s.")


if __name__ == "__main__":
    main()
