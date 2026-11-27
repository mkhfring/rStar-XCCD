import gc
from pathlib import Path
from vllm import LLM
print("network_interfaces", sorted(p.name for p in Path("/sys/class/net").iterdir()))
assert not Path("/sys/class/net/eth0").exists()
llm = LLM(model="models/Qwen3-4B", tensor_parallel_size=2, trust_remote_code=True,
          seed=0, swap_space=8, max_model_len=16384, gpu_memory_utilization=0.90,
          enforce_eager=True, distributed_executor_backend="mp", dtype="bfloat16")
backend = llm.llm_engine.vllm_config.parallel_config.distributed_executor_backend
print("effective_backend", backend)
assert backend == "mp"
shutdown = getattr(llm.llm_engine.model_executor, "shutdown", None)
if shutdown:
    shutdown()
del llm
gc.collect()
print("mp_startup_check_ok")
