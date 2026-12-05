"""Physical host/device observations, independent of inference admission."""

import asyncio
import ctypes
import sys
from collections.abc import Mapping

from api.services.worker_hub import Worker
from pydantic import BaseModel, Field, model_validator


class MemoryReading(BaseModel):
    label: str
    used_bytes: int = Field(ge=0)
    total_bytes: int = Field(gt=0)


class GpuMemory(BaseModel):
    uuid: str = Field(min_length=1)
    vram_used: int = Field(ge=0, strict=True)
    vram_total: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def valid_usage(self):
        if self.vram_used > self.vram_total:
            raise ValueError("Invalid physical GPU memory reading")
        return self


def _macos_host_memory() -> tuple[int, int]:
    """Return (total_bytes, available_bytes) on macOS via libSystem Mach/sysctl."""
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    total = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(total))
    if (
        libc.sysctlbyname(
            b"hw.memsize", ctypes.byref(total), ctypes.byref(size), None, 0
        )
        != 0
        or total.value <= 0
    ):
        raise OSError("sysctl hw.memsize failed")

    class _VmStat64(ctypes.Structure):
        _fields_ = [
            ("free_count", ctypes.c_uint32),
            ("active_count", ctypes.c_uint32),
            ("inactive_count", ctypes.c_uint32),
            ("wire_count", ctypes.c_uint32),
            ("zero_fill_count", ctypes.c_uint64),
            ("reactivations", ctypes.c_uint64),
            ("pageins", ctypes.c_uint64),
            ("pageouts", ctypes.c_uint64),
            ("faults", ctypes.c_uint64),
            ("cow_faults", ctypes.c_uint64),
            ("lookups", ctypes.c_uint64),
            ("hits", ctypes.c_uint64),
            ("purges", ctypes.c_uint64),
            ("purgeable_count", ctypes.c_uint32),
            ("speculative_count", ctypes.c_uint32),
            ("decompressions", ctypes.c_uint64),
            ("compressions", ctypes.c_uint64),
            ("swapins", ctypes.c_uint64),
            ("swapouts", ctypes.c_uint64),
            ("compressor_page_count", ctypes.c_uint32),
            ("throttled_count", ctypes.c_uint32),
            ("external_page_count", ctypes.c_uint32),
            ("internal_page_count", ctypes.c_uint32),
            ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ]

    libc.mach_host_self.restype = ctypes.c_uint32
    host = libc.mach_host_self()
    page_size = ctypes.c_size_t(0)
    if libc.host_page_size(host, ctypes.byref(page_size)) != 0 or page_size.value == 0:
        raise OSError("host_page_size failed")
    vm = _VmStat64()
    count = ctypes.c_uint32(ctypes.sizeof(_VmStat64) // ctypes.sizeof(ctypes.c_int32))
    HOST_VM_INFO64 = 4
    if (
        libc.host_statistics64(
            host, HOST_VM_INFO64, ctypes.byref(vm), ctypes.byref(count)
        )
        != 0
    ):
        raise OSError("host_statistics64 failed")
    avail_pages = int(vm.free_count) + int(vm.inactive_count) + int(vm.purgeable_count)
    available = min(int(total.value), avail_pages * int(page_size.value))
    return int(total.value), available


def _read_host_memory() -> tuple[int, int]:
    try:
        with open("/proc/meminfo") as stream:
            values = {
                parts[0].rstrip(":"): int(parts[1]) * 1024
                for line in stream
                if (parts := line.split())
                and parts[0] in ("MemTotal:", "MemAvailable:")
            }
        return values["MemTotal"], values["MemAvailable"]
    except FileNotFoundError:
        if sys.platform != "darwin":
            raise
        return _macos_host_memory()


async def physical_memory(
    workers: Mapping[str, Worker],
) -> tuple[list[MemoryReading], list[str]]:
    readings, errors = [], []
    try:
        total, available = _read_host_memory()
        readings.append(
            MemoryReading(
                label="System RAM used",
                used_bytes=max(0, total - available),
                total_bytes=total,
            )
        )
    except (OSError, KeyError, ValueError):
        errors.append("Host RAM measurement unavailable")

    # Status uses the workers' existing NVML access, never a CUDA context or
    # the scheduler's free-memory margins. Replicas observe the same devices.
    sources = [worker for worker in workers.values() if worker.devices]
    ready = [worker for worker in sources if worker.ready.is_set()]
    replies = await asyncio.gather(
        *(asyncio.wait_for(worker.control("status"), timeout=2) for worker in ready),
        return_exceptions=True,
    )
    expected = {
        (worker.computer.id, uuid)
        for worker in sources
        for uuid, index in worker.computer.gpus.items()
        if index in worker.devices
    }
    observed = {}
    computers = {worker.computer.id for worker in sources}
    for worker, reply in zip(ready, replies):
        if isinstance(reply, BaseException) or workers.get(worker.id) is not worker:
            continue
        try:
            machine = reply["machine"]
            if machine["id"] != worker.computer.id:
                raise ValueError("Unexpected computer identity")
            devices = [
                GpuMemory.model_validate(device) for device in machine["devices"]
            ]
            for device in devices:
                key = (worker.computer.id, device.uuid)
                index = worker.computer.gpus.get(device.uuid)
                if index not in worker.devices or key in observed:
                    continue
                prefix = (
                    f"{worker.computer.name} ({worker.computer.id[:8]}) "
                    if len(computers) > 1
                    else ""
                )
                observed[key] = MemoryReading(
                    label=f"{prefix}GPU {index - 1} memory used",
                    used_bytes=device.vram_used,
                    total_bytes=device.vram_total,
                )
        except (KeyError, TypeError, ValueError):
            continue
    readings.extend(observed[key] for key in sorted(observed))
    if not expected or expected - observed.keys():
        errors.append("Physical GPU memory measurement unavailable")
    return readings, errors
