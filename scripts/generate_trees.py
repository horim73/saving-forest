#!/usr/bin/env python3
"""Generate tree skeletons, foliage records, colliders and obstruction records.

    uv run python scripts/generate_trees.py                 # every variant in trees.toml
    uv run python scripts/generate_trees.py birch_v01 ...   # selected variants

Writes forest/exports/trees/<variant>/{skeleton.npz,tree.json} and
forest/exports/trees/stage_a_report.json (timings, budgets, hashes).
Pure numpy; never touches world.toml, the layout or the heightfield.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from forest.treegen.catalog import EXPORT_DIR, build_record, write  # noqa: E402
from forest.treegen.growth import generate  # noqa: E402
from forest.treegen.params import TREES_TOML, load_robot_envelope, load_trees, params_hash  # noqa: E402


def main() -> int:
    cfg = load_trees()
    robot = load_robot_envelope()
    vids = sys.argv[1:] or [v["id"] for v in cfg["variants"]]
    budget = cfg["budgets"]["library"]["stage_a_s_per_variant"]
    report_path = EXPORT_DIR / "stage_a_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"variants": {}}
    ok = True
    for vid in vids:
        t0 = time.perf_counter()
        tree = generate(cfg, vid)
        rec, arrays = build_record(tree, cfg, robot)
        rec["trees_toml_sha16"] = params_hash(cfg)
        d = write(rec, arrays)
        dt = time.perf_counter() - t0
        m = rec["measured_stage_a"]
        cc = rec["collider_containment_model"]
        within = dt <= budget
        ok &= within
        report["variants"][vid] = {"stage_a_s": round(dt, 3), "within_budget": within, "skeleton_sha256": rec["skeleton_sha256"],
                                   "measured": m, "collider_max_outside_m": cc["max_outside_m"],
                                   "n_obstructions": rec["obstructions"]["n_woody"], "n_substantial": rec["obstructions"]["n_substantial"]}
        print(f"{vid}: {dt:.2f}s  H={m['height_m']} DBH={m['dbh_m']} crown base={m['crown_base_m']} "
              f"crown D={m['crown_diameter_m']} colliders={len(rec['colliders'])} outside={cc['max_outside_m']*100:.1f}cm "
              f"obstructions={rec['obstructions']['n_woody']} ({rec['obstructions']['n_substantial']} substantial) -> {d.relative_to(REPO)}")
    report["trees_toml"] = str(TREES_TOML.relative_to(REPO))
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)  # macOS: bytes
    report["budget_s_per_variant"] = budget
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
