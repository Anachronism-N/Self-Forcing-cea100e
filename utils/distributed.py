from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy

from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
import torch
import torch.distributed as dist
# from torch.distributed.fsdp.state_dict import StateDictOptions, get_state_dict
from torch.distributed.checkpoint.state_dict import get_state_dict, StateDictOptions

import gc
# 通过把 min_num_params 设小，让 FSDP 自动以更细粒度 wrap
# min_params = int(1e6)   # 可调：数字越小，拆分越细，每个 FSDP shard 越小
# auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=min_params)
def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(
        offload_to_cpu=True, rank0_only=True
    )
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy
    ):
        checkpoint = model.state_dict()
        # 在非 0 号进程，full 通常为空或最小；主动释放并返回 None
    rank = dist.get_rank()
    if rank != 0:
        try:
            del checkpoint
        except Exception:
            pass
        # 同步并尽早回收
        dist.barrier()
        gc.collect()
        return None

    # rank 0 返回完整 state_dict
    dist.barrier()
    return checkpoint
    # return checkpoint


#
def gather_full_state_dict(model):
    """
    在分布式下：在 rank0 上聚合 FULL_STATE_DICT 并返回（其他 rank 返回 None 或空 dict）。
    在单进程下直接返回 state_dict。
    """
    # 非分布式直接返回普通 state_dict（CPU）
    if not dist.is_available() or not dist.is_initialized():
        return model.state_dict()

    rank = dist.get_rank()

    opts = StateDictOptions(
        full_state_dict=True,
        cpu_offload=True,           # offload shards to CPU during gather
        broadcast_from_rank0=True,  # 只有 rank0 会拿到完整 copy
    )

    # get_state_dict 是 collective，必须在所有 rank 上调用
    full, _ = get_state_dict(model, [], options=opts)

    if rank == 0:
        # rank0 拿到完整 dict，直接返回
        result = full
    else:
        # 非 0 号进程确保不持有引用（full 对非0通常是空或 minimal）
        result = None
        try:
            del full
        except Exception:
            pass

    # 确保所有 rank 完成（可选）
    dist.barrier()
    # 主进程做额外的垃圾回收以释放内存
    if rank == 0:
        return result
    else:
        gc.collect()
        return None



def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(1e4), transformer_module=None, ignored_modules=None, cpu_offload=False): # min_num_params=int(5e7)
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        ignored_modules=ignored_modules,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)


class EMA_FSDP:
    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self._init_shadow(fsdp_module)

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=False, offload_to_cpu=True, rank0_only=True):
            for n, p in fsdp_module.module.named_parameters():
                self.shadow[n] = p.detach().clone().float().cpu()

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=False, offload_to_cpu=True, rank0_only=True):
            for n, p in fsdp_module.module.named_parameters():
                self.shadow[n].mul_(d).add_(p.detach().float().cpu(), alpha=1. - d)

    # Optional helpers ---------------------------------------------------
    def state_dict(self):
        return self.shadow            # picklable

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}

    def copy_to(self, fsdp_module):
        # load EMA weights into an (unwrapped) copy of the generator
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=True, offload_to_cpu=True, rank0_only=True):
            for n, p in fsdp_module.module.named_parameters():
                if n in self.shadow:
                    p.data.copy_(self.shadow[n].to(p.dtype, device=p.device))
