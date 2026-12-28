"""Load ABIDES per-agent logs into one flat, time-sorted order-event table."""
import glob, os, re, sys
import pandas as pd

ORDER_EVENTS = ("ORDER_SUBMITTED", "ORDER_ACCEPTED", "ORDER_EXECUTED",
                "ORDER_CANCELLED", "CANCEL_SUBMITTED", "ORDER_MODIFIED")

def load_orders(run_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "*.bz2"))):
        name = os.path.basename(f)[:-4]
        if re.search(r" \d*$", name) or name in ("summary_log", "EXCHANGE_AGENT"):
            continue  # sync duplicates, summary and exchange logs
        df = pd.read_pickle(f)
        if df.empty or "EventType" not in df:
            continue
        agent_type = re.sub(r"_?\d+$", "", name)
        for t, row in df[df.EventType.isin(ORDER_EVENTS)].iterrows():
            ev = row.Event
            if not isinstance(ev, dict):
                ev = vars(ev) if hasattr(ev, "__dict__") else {}
            side = ev.get("side")
            rows.append(dict(
                time_ns=int(t), agent=name, agent_type=agent_type,
                event=row.EventType, agent_id=ev.get("agent_id"),
                order_id=ev.get("order_id"), side=getattr(side, "value", side),
                qty=ev.get("quantity"), limit_price=ev.get("limit_price"),
                fill_price=ev.get("fill_price")))
    out = pd.DataFrame(rows)
    out = out.sort_values(["time_ns", "order_id"], kind="stable").reset_index(drop=True)
    assert (out.time_ns > 0).all(), "order event with timestamp 0"
    return out

if __name__ == "__main__":
    o = load_orders(sys.argv[1])
    print(len(o), "order events, time range", o.time_ns.min(), "to", o.time_ns.max())
    print(o.groupby(["agent_type", "event"]).size())
