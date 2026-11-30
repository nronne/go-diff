"""Make Warp allocate GPU memory from PyTorch's caching allocator.

nvalchemiops builds every neighbor list (AGeDi's sampling graphs, MACE's
calculator graphs) with Warp, and Warp allocates from its own CUDA memory
pool (``cuMemAllocAsync``), separate from PyTorch's caching allocator. Neither
pool ever gives memory back to the other: PyTorch keeps whatever it reserved
at its high-water mark (a training epoch, a big sampling batch) as cached
blocks, and once that plus Warp's own pool fills the card, Warp cannot get
even a few kB. That is the ``RuntimeError: Failed to allocate 4608 bytes on
device 'cuda:0'`` (preceded by ``Warp CUDA error 2: out of memory``) that
kills GO-Diff runs on a GPU, almost always on the first sampling batch after a
training stage, and more likely the longer a run goes and the higher
PyTorch's high-water mark gets. PyTorch itself never OOMs there -- its own
allocations are served from its cache.

:func:`share_torch_allocator_with_warp` hands Warp an allocator that draws
from PyTorch's cache, so there is one pool: Warp's small, short-lived
buffers reuse PyTorch's cached blocks, and when the cache really is full
PyTorch's usual free-cached-blocks-and-retry path kicks in for them too.
"""

from __future__ import annotations

import os

import torch


class TorchCachingAllocator:
    """Warp ``Allocator`` backed by ``torch.cuda.caching_allocator_alloc``.

    Each block is allocated on the Warp device's *current* stream (which
    nvalchemiops points at PyTorch's stream via ``wp.ScopedStream``).
    PyTorch's allocator only hands a freed block back out to later
    allocations on that same stream, so a block Warp frees while a kernel
    reading it is still queued is never reused under it -- the same
    stream-ordered guarantee Warp's own ``cuMemFreeAsync`` gives.
    """

    def __init__(self) -> None:
        import warp as wp

        self._wp = wp

    def allocate(self, size_in_bytes: int) -> int:
        device = self._wp.get_device()
        return torch.cuda.caching_allocator_alloc(
            size_in_bytes, device=device.ordinal, stream=device.stream.cuda_stream
        )

    def deallocate(self, ptr: int, size_in_bytes: int) -> None:
        torch.cuda.caching_allocator_delete(ptr)


def share_torch_allocator_with_warp() -> bool:
    """Route Warp's CUDA allocations through PyTorch's caching allocator.

    Call once, early in the process, before anything allocates a Warp
    array. A no-op (returning ``False``) without CUDA, without Warp, or when
    ``GODIFF_WARP_OWN_ALLOCATOR=1`` is set, which restores Warp's own pool
    for A/B comparisons.

    Returns
    -------
    bool
        Whether the allocator was installed.
    """
    if os.environ.get("GODIFF_WARP_OWN_ALLOCATOR") == "1" or not torch.cuda.is_available():
        return False
    try:
        import warp as wp
    except ImportError:
        return False
    wp.set_cuda_allocator(TorchCachingAllocator())
    return True


def release_cached_gpu_memory() -> None:
    """Return PyTorch's unused cached blocks to the driver.

    For handing the GPU to *another process* (e.g. a DFT worker
    subprocess), which cannot draw from this process's cache. A no-op
    unless CUDA has actually been initialised here.
    """
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
