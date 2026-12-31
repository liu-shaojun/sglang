# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/xpu_communicator.py

import logging
import os

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    record_arc_allreduce,
)
from sglang.srt.utils import is_xpu

logger = logging.getLogger(__name__)

# TP2 GPUs without peer access (e.g. Arc Pro B60 on a client platform): oneCCL's
# PCIe ring moves a 16 MiB bf16 prefill all-reduce at ~4.7 GB/s; the host-memory
# kernels (sgl_kernel.host_allreduce) at ~10 GB/s. Off by default.
_HOST_AR_ENV = "SGLANG_XPU_HOST_ALLREDUCE"
_HOST_AR_MIN_BYTES = int(os.environ.get("SGLANG_XPU_HOST_ALLREDUCE_MIN_BYTES", 1 << 20))
# Decode-size all-reduces (at most this many bytes) also go through host memory, eagerly
# or from captured decode graphs (the kernels keep their call counter on the device).
# 64 KiB (16 rows of a 2048-wide bf16 hidden) is where it stops beating oneCCL on 2x B60;
# 0 leaves them on oneCCL.
_HOST_AR_SMALL_MAX_BYTES = int(os.environ.get("SGLANG_XPU_HOST_ALLREDUCE_SMALL_MAX_BYTES", 65536))
# debug: also reduce through oneCCL and log any call whose result differs
_HOST_AR_CHECK = os.environ.get("SGLANG_XPU_HOST_ALLREDUCE_CHECK", "0") == "1"
_host_ar = {}  # ProcessGroup -> HostAllReduce | None (unusable)


def _get_host_ar(group: ProcessGroup):
    """The group's HostAllReduce (made on the first call, collective), None if unusable."""
    har = _host_ar.get(group, False)
    if har is False:
        har = None
        if dist.get_world_size(group) == 2:
            try:
                from sgl_kernel.host_allreduce import HostAllReduce

                tag = "".join(c if c.isalnum() else "_" for c in str(group.group_name))
                har = HostAllReduce(group, tag=tag)
            except Exception:  # noqa: BLE001
                logger.exception("host all-reduce unavailable, using oneCCL")
                har = None
        _host_ar[group] = har
    return har


def init_host_all_reduce(group: ProcessGroup) -> None:
    """Makes the group's host all-reduce now (collective) if it is enabled, rather than
    inside the first large all-reduce of a forward: the setup maps and imports the
    host buffer and meets the peer while the cards still run the step's kernels."""
    if os.environ.get(_HOST_AR_ENV, "0") == "1":
        _get_host_ar(group)


def _host_all_reduce(tensor: torch.Tensor, group: ProcessGroup) -> bool:
    """Reduces ``tensor`` through host memory if enabled and it qualifies. The
    decision depends only on what both ranks share (size, dtype, capture), so
    both take the same path."""
    if os.environ.get(_HOST_AR_ENV, "0") != "1":
        return False
    if tensor.dtype != torch.bfloat16:
        return False
    nbytes = tensor.numel() * 2
    if _HOST_AR_SMALL_MAX_BYTES < nbytes < _HOST_AR_MIN_BYTES:
        return False
    har = _get_host_ar(group)
    if har is None or not har.fits(tensor):
        return False
    ref = None
    if _HOST_AR_CHECK:
        ref = tensor.clone()
        dist.all_reduce(ref, group=group)
    har.all_reduce(tensor)
    if ref is not None and not torch.equal(ref, tensor):
        logger.warning(
            "host all-reduce differs from oneCCL: seq=%d shape=%s elements=%d",
            har.seq, tuple(tensor.shape), int((ref != tensor).sum()),
        )
    return True


def xpu_all_reduce_in_place(tensor: torch.Tensor, group: ProcessGroup) -> None:
    """In-place all-reduce on XPU.

    oneCCL reduces bf16 tensors in bf16 along the ring/tree, which accumulates
    bf16 rounding error and can suffer catastrophic cancellation across TP
    ranks. Upcasting bf16 to fp32 before the collective matches CUDA's
    custom_all_reduce fp32 accumulation; ``record_arc_allreduce`` tracks the
    buffer actually handed to oneCCL so the ARC LL256 graph guard pads the
    right byte size.
    """
    if _host_all_reduce(tensor, group):
        return
    # Two ranks reduce with a single add whose fp32 result is exact before the one
    # rounding to bf16, so the upcast only doubles the bytes on the wire.
    if tensor.dtype == torch.bfloat16 and dist.get_world_size(group) > 2:
        tmp = tensor.float()
        dist.all_reduce(tmp, group=group)
        record_arc_allreduce(group, tmp)
        tensor.copy_(tmp)
        return
    dist.all_reduce(tensor, group=group)
    record_arc_allreduce(group, tensor)


class XpuCommunicator:
    def __init__(self, group: ProcessGroup):
        if not is_xpu():
            self.disabled = True
            return
        self.disabled = False
        self.group = group
        self.world_size = dist.get_world_size(self.group)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        xpu_all_reduce_in_place(x, self.group)
        return x
