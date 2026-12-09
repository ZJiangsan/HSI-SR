#!/usr/bin/env python3
"""Validate archived December 2026 Drones summary numbers; NOT a raw-data rerun."""
from pathlib import Path
import csv, math

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"

def read(name):
    with (DATA/name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def close(a,b,tol=2e-5):
    if not math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0):
        raise AssertionError(f"Mismatch: {a} != {b}")

def main():
    m=read("reconstruction_comparison.csv")
    expected={
      "Gram_RGB_plus_802_seed0":(0.02272997,0.01598535,2.2995065),
      "Gram_RGB_only_seed0":(0.07003546,0.04886722,4.99706),
      "CNMF_tested_implementation":(0.04359718,0.02930234,2.6087613),
      "Bicubic_LR_HSI":(0.04896282,0.03269585,2.68091243)}
    if {r["method"] for r in m} != set(expected):
        raise AssertionError("Different method names or missing rows")
    for r in m:
        for label,value in zip(("RMSE","MAE","SAM_degrees"),expected[r["method"]]):
            close(r[label],value)
        assert int(r["mask_valid_pixels"])==996608
    s=read("rgb802_reconstruction_seeds.csv")
    assert sorted(int(r["seed"]) for r in s)==[0,1,2]
    for r in s:
        assert int(r["mask_valid_pixels"])==996608
    close(next(r for r in s if r["seed"]=="0")["RMSE"],expected["Gram_RGB_plus_802_seed0"][0])
    import statistics
    for k,target_mean,target_sd in [("RMSE",0.02341303,0.00222938),("MAE",0.01647261,0.001604),("SAM_degrees",2.334428,0.109)]:
        vals=[float(r[k]) for r in s]
        close(statistics.mean(vals),target_mean,2.5e-4)
        close(statistics.stdev(vals),target_sd,2.5e-4)
    p=read("plsr_pooled_oof_r2.csv")
    targets={"Genuine_HSI":(.852,.637,.905),"RGB_plus_802_reconstruction":(.785,.634,.835),
             "Direct_RGB_plus_802":(.766,.615,.817),"RGB_only_reconstruction":(.758,.729,.802),
             "Direct_RGB":(.666,.645,.732)}
    assert {r["representation"] for r in p}==set(targets)
    for r in p:
        for k,value in zip(("DM_R2_pooled_OOF","NC_R2_pooled_OOF","NU_R2_pooled_OOF"),targets[r["representation"]]):
            close(r[k],value)
    print("PASS: four common-mask reconstruction rows (40 bands, 996,608 pixels)")
    print("PASS: three independent RGB+802 reconstructions; seed mean and SD")
    print("PASS: five PLSR representations x three traits")
    print("These are checks against archived manuscript values, not raw-data recomputation.")

if __name__=="__main__":
    main()
