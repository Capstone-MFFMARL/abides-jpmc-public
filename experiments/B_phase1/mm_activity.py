import collections
import pandas as pd
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc_density

for num_mm in (1, 5, 20):
    config = rmsc_density.build_config(seed=1, num_mm=num_mm, stdout_log_level="CRITICAL",
                                       exchange_log_orders=True)
    kernel = Kernel(random_state=config["random_state_kernel"], log_dir="mmcheck_%d" % num_mm,
                    skip_log=False,
                    **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                                       "default_computation_delay", "custom_properties"]))
    end = kernel.run()
    types = {a.id: type(a).__name__ for a in end["agents"]}
    ex = pd.read_pickle("log/mmcheck_%d/EXCHANGE_AGENT.bz2" % num_mm)
    c = collections.Counter()
    for _, row in ex[ex.EventType == "LimitOrderMsg"].iterrows():
        ev = row.Event; aid = ev["agent_id"] if "agent_id" in ev else ev["order"]["agent_id"]; c[types[aid]] += 1
    print("num_mm =", num_mm, "| limit orders by agent class:", dict(c))
