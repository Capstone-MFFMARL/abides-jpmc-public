import collections
import pandas as pd
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc04, rmsc_density

def run(tag, build, seed):
    config = build(seed=seed, stdout_log_level="CRITICAL", exchange_log_orders=True)
    name = "cmp_%s_%d" % (tag, seed)
    kernel = Kernel(random_state=config["random_state_kernel"], log_dir=name, skip_log=False,
                    **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                                       "default_computation_delay", "custom_properties"]))
    end = kernel.run()
    types = {a.id: type(a).__name__ for a in end["agents"]}
    ex = pd.read_pickle("log/%s/EXCHANGE_AGENT.bz2" % name)
    c = collections.Counter()
    for _, row in ex[ex.EventType == "LimitOrderMsg"].iterrows():
        ev = row.Event
        c[types[ev["agent_id"] if "agent_id" in ev else ev["order"]["agent_id"]]] += 1
    print("%-8s seed %d | msgs %d | %s" % (tag, seed, kernel.ttl_messages, dict(c)))

for seed in (1, 2, 3):
    run("rmsc04", rmsc04.build_config, seed)
    run("density", lambda **kw: rmsc_density.build_config(num_mm=1, **kw), seed)
