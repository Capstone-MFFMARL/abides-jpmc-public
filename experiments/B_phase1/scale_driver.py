"""Usage: scale_driver.py 1,2 1,2,3   (densities, seeds). Appends to results/scaling_table.csv"""
import csv, json, os, subprocess, sys
ks = [int(x) for x in sys.argv[1].split(",")]
seeds = [int(x) for x in sys.argv[2].split(",")]
OUT = "results/scaling_table.csv"
FIELDS = ["k", "seed", "n_agents", "completed", "runtime_s", "messages", "snapshots_valid",
          "crossed_or_locked", "peak_rss_mb", "error"]
new = not os.path.exists(OUT)
with open(OUT, "a", newline="") as f:
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    for k in ks:
        for seed in seeds:
            print("k=%d seed=%d ..." % (k, seed), flush=True)
            try:
                p = subprocess.run([sys.executable, "experiments/B_phase1/scale_run.py", str(k), str(seed)],
                                   capture_output=True, text=True, timeout=3600)
                row = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception as e:
                row = dict(k=k, seed=seed, completed=False, error="driver: " + repr(e)[:150])
            w.writerow({x: row.get(x) for x in FIELDS})
            f.flush()
            print("   ", row, flush=True)
