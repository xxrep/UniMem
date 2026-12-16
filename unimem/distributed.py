import os
import random

import numpy as np
import torch
import torch.distributed as dist


def setup():
    torch.set_float32_matmul_precision("highest")
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return torch.device("cuda", torch.cuda.current_device())


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main():
    return rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def all_reduce_grads(params):
    if dist.is_initialized():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)


def all_reduce(value):
    if not dist.is_initialized():
        return value
    tensor = torch.tensor(float(value), dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor)
    return tensor.item()


def gather(items):
    if not dist.is_initialized():
        return items
    out = [None] * world_size()
    dist.all_gather_object(out, items)
    return [x for part in out for x in part]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()
