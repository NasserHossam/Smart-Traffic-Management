"""Run the whole project in order with one command (about 25 minutes on a laptop CPU).

Usage (from the project root or from src):
    python src/run_all.py              run all 8 steps
    python src/run_all.py --from 4     resume from step 4 (earlier results must exist)
    python src/run_all.py --list       show the steps without running them
    python src/run_all.py --report     also rebuild REPORT.docx at the end

Each step is a separate script; the run stops at the first step that fails.
All seeds are fixed, so a full run reproduces the saved results.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
STEPS = [
    ("baseline.py", "Part 1: network, scenarios, fixed-time baseline", "20 s"),
    ("ga_opt.py", "Part 2: GA optimisation of the signal plan", "8 min"),
    ("plot_ga.py", "Part 2: GA figures", "seconds"),
    ("gp_evolve.py", "Part 3: GP evolution of the adaptive rule", "10 min"),
    ("plot_gp.py", "Part 3: GP figures and comparison", "30 s"),
    ("pred_data.py", "Part 4: 4-hour detector runs for prediction", "1 min"),
    ("ensemble.py", "Part 4: predictors and ensembles", "2 min"),
    ("final_report.py", "Part 5: final comparison, tables and figures", "1 min"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, help="first step to run (1-8)")
    ap.add_argument("--list", action="store_true", help="only list the steps")
    ap.add_argument("--report", action="store_true", help="rebuild REPORT.docx at the end")
    args = ap.parse_args()

    for k, (script, what, eta) in enumerate(STEPS, 1):
        mark = "" if k >= args.start else "  (skipped)"
        print(f"{k}. {script:16s} {what}  [~{eta}]{mark}")
    if args.list:
        return
    if not 1 <= args.start <= len(STEPS):
        sys.exit(f"--from must be between 1 and {len(STEPS)}")

    t_all = time.perf_counter()
    for k, (script, what, _) in enumerate(STEPS, 1):
        if k < args.start:
            continue
        print(f"\n===== Step {k}/{len(STEPS)}: {script} - {what} =====", flush=True)
        t0 = time.perf_counter()
        code = subprocess.call([sys.executable, script], cwd=SRC)
        dt = time.perf_counter() - t0
        if code != 0:
            sys.exit(f"\nStep {k} ({script}) failed with exit code {code} after {dt:.0f} s. "
                     f"Fix it, then resume with: python src/run_all.py --from {k}")
        print(f"----- Step {k} done in {dt:.0f} s", flush=True)

    if args.report:
        print("\n===== Rebuilding REPORT.docx =====", flush=True)
        subprocess.check_call([sys.executable, str(ROOT / "tools" / "build_report_docx.py")], cwd=ROOT)
    print(f"\nAll done in {(time.perf_counter() - t_all) / 60:.1f} min. "
          f"Results: results/final_table.md, figures/, REPORT.md")


if __name__ == "__main__":
    main()
