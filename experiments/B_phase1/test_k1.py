import hashlib
import pandas as pd
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc04, rmsc_density

def run(tag, build, seed):
    config = build(seed=seed, stdout_log_level="CRITICAL", exchange_log_orders=True)
    name = "k1_%s_%d" % (tag, seed)
    kernel = Kernel(random_state=config["random_state_kernel"], log_dir=name, skip_log=False,
                    **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                                       "default_computation_delay", "custom_properties"]))
    kernel.run()
    ex = pd.read_pickle("log/%s/EXCHANGE_AGENT.bz2" % name)
    h = hashlib.sha256()
    n = 0
    for t, row in ex[ex.EventType.isin(["LimitOrderMsg", "OrderExecutedMsg"])].iterrows():
        e = row.Event
        h.update(repr((int(t), row.EventType, e.get("agent_id"),
                       e.get("quantity"), e.get("limit_price"), e.get("fill_price"))).encode())
        n += 1
    return kernel.ttl_messages, n, h.hexdigest()[:12]

ok = True
for seed in (1, 2, 3):
    a = run("rmsc04", rmsc04.build_config, seed)
    b = run("density", lambda **kw: rmsc_density.build_config(num_mm=2, **kw), seed)
    print("seed", seed, "| rmsc04:", a, "| density(num_mm=2):", b, "| MATCH" if a == b else "| DIFFERS")
    ok = ok and a == b
print("K=1 REGRESSION:", "PASS" if ok else "FAIL")
