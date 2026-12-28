import time
from abides_core import Kernel
from abides_core.utils import subdict
from abides_markets.configs import rmsc_density

config = rmsc_density.build_config(seed=1, num_mm=1, stdout_log_level="CRITICAL", exchange_log_orders=True)
kernel = Kernel(
    random_state=config["random_state_kernel"],
    log_dir="ts0_repro", skip_log=False,
    **subdict(config, ["start_time", "stop_time", "agents", "agent_latency_model",
                       "default_computation_delay", "custom_properties"]),
)
t0 = time.time()
kernel.run()
print("done in %.1fs, messages=%d" % (time.time() - t0, kernel.ttl_messages))
