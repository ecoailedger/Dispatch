"""Step 2 — Hardware detection.

HardwareMonitor reports free system RAM and per-GPU VRAM. It degrades gracefully
when no NVIDIA GPU (or no pynvml) is present, so the same code runs on a CPU-only
laptop and on a multi-GPU server.
"""
from __future__ import annotations

from typing import Any

import psutil

try:  # pynvml is optional; absence simply means "no NVIDIA GPUs visible".
    import pynvml  # type: ignore

    _PYNVML_IMPORTED = True
except Exception:  # pragma: no cover - import guard
    pynvml = None  # type: ignore
    _PYNVML_IMPORTED = False

_BYTES_PER_GB = 1024 ** 3


class HardwareMonitor:
    """Snapshots free RAM and per-GPU VRAM."""

    def __init__(self) -> None:
        self._nvml_ready = False
        self._nvml_error: str | None = None
        if _PYNVML_IMPORTED:
            try:
                pynvml.nvmlInit()
                self._nvml_ready = True
            except Exception as exc:  # pragma: no cover - depends on host
                self._nvml_error = str(exc)
        else:
            self._nvml_error = "pynvml not installed"

    # -- GPUs --------------------------------------------------------------
    def _gpus(self) -> list[dict[str, Any]]:
        if not self._nvml_ready:
            return []
        gpus: list[dict[str, Any]] = []
        try:
            count = pynvml.nvmlDeviceGetCount()
        except Exception as exc:  # pragma: no cover
            self._nvml_error = str(exc)
            return []
        for i in range(count):
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", "replace")
                gpus.append(
                    {
                        "index": i,
                        "name": name,
                        "total_vram_gb": round(mem.total / _BYTES_PER_GB, 2),
                        "free_vram_gb": round(mem.free / _BYTES_PER_GB, 2),
                        "used_vram_gb": round(mem.used / _BYTES_PER_GB, 2),
                    }
                )
            except Exception as exc:  # pragma: no cover
                gpus.append({"index": i, "error": str(exc)})
        return gpus

    # -- Snapshot ----------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Return a point-in-time view of available compute resources."""
        vm = psutil.virtual_memory()
        gpus = self._gpus()
        usable = [g for g in gpus if "free_vram_gb" in g]
        max_free_vram = max((g["free_vram_gb"] for g in usable), default=0.0)

        return {
            "ram": {
                "total_gb": round(vm.total / _BYTES_PER_GB, 2),
                "free_gb": round(vm.available / _BYTES_PER_GB, 2),
                "percent_used": vm.percent,
            },
            "cpu": {
                "logical_cores": psutil.cpu_count(logical=True),
                "physical_cores": psutil.cpu_count(logical=False),
                "percent": psutil.cpu_percent(interval=None),
            },
            "gpus": gpus,
            "gpu_count": len(usable),
            # Convenience field the router keys off of: the single biggest pool
            # of free VRAM (a model has to fit in one GPU unless sharded).
            "max_free_vram_gb": round(max_free_vram, 2),
            "has_gpu": len(usable) > 0,
            "nvml_ready": self._nvml_ready,
            "nvml_error": self._nvml_error,
        }

    def shutdown(self) -> None:
        if self._nvml_ready:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # pragma: no cover
                pass
            self._nvml_ready = False


if __name__ == "__main__":  # quick manual check
    import json

    mon = HardwareMonitor()
    print(json.dumps(mon.snapshot(), indent=2))
    mon.shutdown()
