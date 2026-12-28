"""One run at density k and seed. Prints a single JSON line."""
import json, resource, sys, time
import numpy as np
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc_density

k, seed = int(sys.argv[1]), int(sys.argv[2])
out = dict(k=k, seed=seed, completed=False)
try:
    config = rmsc_density.build_config(
        seed=seed, num_noise_agents=1000 * k, num_value_agents=102 * k,
        num_mm=2 * k, num_momentum_agents=12 * k, stdout_log_level="CRITICAL")
    out["n_agents"] = len(config["agents"])
    kernel = Kernel(random_state=config["random_state_kernel"], log_dir="",
                    **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                                       "default_computation_delay", "custom_properties"]))
    t0 = time.time()
    end = kernel.run()
    out["runtime_s"] = round(time.time() - t0, 1)
    out["messages"] = kernel.ttl_messages
    L2 = end["agents"][0].order_books["ABM"].get_L2_snapshots(nlevels=10)
    bids, asks = np.asarray(L2["bids"]), np.asarray(L2["asks"])
    valid = (bids[:, 0, 1] > 0) & (asks[:, 0, 1] > 0)
    out["snapshots_valid"] = int(valid.sum())
    out["crossed_or_locked"] = int((asks[valid, 0, 0] <= bids[valid, 0, 0]).sum())
    out["completed"] = True
except Exception as e:
    out["error"] = repr(e)[:200]
out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 0)  # bytes on macOS
print(json.dumps(out))
