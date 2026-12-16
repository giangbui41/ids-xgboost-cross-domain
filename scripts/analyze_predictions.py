"""Post-hoc analysis of saved E4/E8 predictions (docs/ANALYSIS_PLAN.md). No training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ids_xgb.analysis import run_analysis

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True,
                        help="Snapshot directory with */predictions.npz; repeat for several runs")
    parser.add_argument("--label", action="append",
                        help="Label per --run (default: stage name); needed when two runs share a stage")
    parser.add_argument("--baseline", action="append",
                        help="<label>:<variant> to pair against; repeat for several (default E4:target_only)")
    parser.add_argument("--seeds", type=int, nargs="+", help="Analyze only these seeds")
    parser.add_argument("--out", type=Path, required=True, help="New output directory (never overwritten)")
    args = parser.parse_args()
    manifest = run_analysis(args.run, args.out, args.baseline or ["E4:target_only"], args.label, args.seeds)
    skipped = manifest["skipped_missing_predictions"]
    print(json.dumps({"out": str(args.out), "records": manifest["records"],
                      "skipped_missing_predictions": len(skipped)}, indent=2))
    if skipped:
        print("WARNING: some runs lack predictions.npz; see analysis_manifest.json", file=sys.stderr)
