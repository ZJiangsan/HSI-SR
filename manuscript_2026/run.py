#!/usr/bin/env python3
"""One entry point for available manuscript revision analyses.

Commands: verify, figure3, bootstrap. Does not claim to run the unavailable
corrected five-outer-parent-plot supervised training code.
"""
import argparse
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=["verify","figure3","bootstrap","prepare-guide","rgb802","rgb-only","resolution","prepare-sections"])
    args,extras=p.parse_known_args()
    actions={
      "verify":HERE/"verify_manuscript_metrics.py",
      "figure3":HERE/"scripts/revision/reproduce_drones_figure3.py",
      "bootstrap":HERE/"scripts/revision/paired_plsr_bootstrap.py",
      "prepare-guide":HERE/"scripts/base/01_prepare_cross_sensor_hr_guide.py",
      "rgb802":HERE/"scripts/base/02_cross_sensor_gram_sr_rgb_nir.py",
      "rgb-only":HERE/"scripts/base/03_cross_sensor_gram_sr_rgb_only.py",
      "resolution":HERE/"scripts/base/04_run_all_rgb_resolution_ablations.py",
      "prepare-sections":HERE/"scripts/base/06_prepare_trait_prediction_sections_40band.py"
    }
    script=actions[args.step]
    if args.step=="verify" and extras:
        p.error("verify takes no additional arguments")
    if args.step in {"prepare-guide","rgb802","rgb-only","resolution","prepare-sections"}:
        print("Note: This calls the unchanged original Trinity preparation/reconstruction script. "
              "It expects the original filesystem and pretrained model inputs.",file=sys.stderr)
    return subprocess.call([sys.executable,str(script),*extras],cwd=str(HERE))
if __name__=="__main__":
    raise SystemExit(main())
