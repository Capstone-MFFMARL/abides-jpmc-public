"""Logged run at density k: python logged_run.py K SEED. Writes log/phase1_kK_sSEED and checks the tape."""
import collections, sys
import pandas as pd
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc_density

k, seed = int(sys.argv[1]), int(sys.argv[2])
config = rmsc_density.build_config(
    seed=seed, num_noise_agents=1000 * k, num_value_agents=102 * k, num_mm=2 * k,
    num_momentum_agents=12 * k, stdout_log_level="CRITICAL", exchange_log_orders=True)
name = "phase1_k%d_s%d" % (k, seed)
kernel = Kernel(random_state=config["random_state_kernel"], log_dir=name, skip_log=False,
                **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                                   "default_computation_delay", "custom_properties"]))
kernel.run()

ex = pd.read_pickle("log/%s/EXCHANGE_AGENT.bz2" % name)
submitted, filled, side_qty = {}, collections.Counter(), collections.Counter()
for t, row in ex.iterrows():
    e = row.Event
    if row.EventType == "LimitOrderMsg":
        submitted[e["order_id"]] = e["quantity"]
    elif row.EventType == "OrderExecutedMsg":
        filled[e["order_id"]] += e["quantity"]
        side_qty[getattr(e["side"], "value", e["side"])] += e["quantity"]
over = sum(1 for o, q in filled.items() if o in submitted and q > submitted[o])
unknown = sum(1 for o in filled if o not in submitted)
times = ex.index[1:]  # skip the AGENT_TYPE header row at time 0
print("k=%d seed=%d | orders %d, executions %d" % (k, seed, len(submitted), sum(filled.values())))
print("  exchange log time-sorted:", bool(times.is_monotonic_increasing))
print("  overfilled orders:", over, "| fills for unknown orders:", unknown)
print("  filled qty by side:", dict(side_qty), "| equal:", side_qty["BID"] == side_qty["ASK"])
