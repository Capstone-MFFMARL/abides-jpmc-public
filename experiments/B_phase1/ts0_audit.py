import sys, glob, os, re, collections
import pandas as pd

run_dir = sys.argv[1]

def is_zero(v):
    if v is None or isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return v == 0
    try:
        return pd.Timestamp(v) < pd.Timestamp("1971-01-01")
    except Exception:
        return False

bad, total, types = collections.Counter(), collections.Counter(), collections.Counter()
for f in sorted(glob.glob(os.path.join(run_dir, "*.bz2"))):
    agent = re.sub(r"_\d+$", "", os.path.basename(f)[:-4])
    try:
        df = pd.read_pickle(f)
    except Exception as e:
        print("skip", agent, e)
        continue
    if not isinstance(df, pd.DataFrame) or df.empty:
        continue
    for t, row in df.iterrows():
        et = row.get("EventType", "?")
        if et == "AGENT_TYPE":
            continue
        total[(agent, et)] += 1
        types[et] += 1
        if is_zero(t):
            bad[(agent, et, "EventTime")] += 1
        ev = row.get("Event")
        if isinstance(ev, dict):
            for k, v in ev.items():
                if "time" in k.lower() and is_zero(v):
                    bad[(agent, et, k)] += 1

print("event types seen:", dict(types.most_common(12)))
print("--- timestamp-0 hits (agent type, event, field, hits/total) ---")
for (a, e, k), n in sorted(bad.items()):
    print(f"{a:32s} {e:22s} {k:14s} {n}/{total[(a, e)]}")
if not bad:
    print("none")
