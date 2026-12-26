"""crispz-minimax - the guard around the graphics card.

Why it exists (2026-12-26): the card dropped off the bus in the middle of a series, the
app was started again without it, torch reported "no CUDA" and the next image was rendered
on the CPU: 277 s a step, 30 minutes an image, not one clear message. Hence the rules here:

  * no card, no generation: GpuLost is raised before anything is loaded or rendered. The
    CPU is used only when `allow_cpu_fallback` says so (off by default);
  * a CUDA failure in the middle of a render is never retried in the same process (the
    CUDA context is dead, every later call fails too): GpuLost again, then the server
    process quits with exit code EXIT_GPU_LOST, once the answer has been sent;
  * a step slower than `max_step_seconds` cancels the generation (StepTooSlow);
  * Windows is kept awake, screen included, while a generation runs;
  * one telemetry line (nvidia-smi) at the start and at the end of each generation.

A plain lack of VRAM is NOT a lost card: see is_oom, handled by cz_pipeline.retry_on_oom.

Settings: env CRISPZ_ALLOW_CPU_FALLBACK (that one only), then preferences.json, then
config.txt.
"""
import contextlib
import ctypes
import os
import re
import subprocess
import sys
import threading
import time

import torch

import cz_core
from cz_core import CONFIG, _prefs

EXIT_GPU_LOST = 5        # process exit code and protocol exit_code of a lost card
EXIT_DELAY_S = 5.0       # leaves the time to send the JSON answer / show the UI message
PROBE_TIMEOUT_S = 60.0   # the first CUDA call of a process also creates its context
SMI_TIMEOUT_S = 3.0
STUCK_FACTOR = 2         # a step still running after limit x this: the process quits

# Set to True by the long-lived processes (Gradio UI, REST server): they quit after a loss.
# A one-shot CLI returns the exit code by itself.
EXIT_ON_LOSS = False


class GpuError(RuntimeError):
    """A generation stopped by this guard. `error_code` goes into the protocol's answer."""
    error_code = "gpu_error"
    exit_code = 1
    detail = ""


class GpuLost(GpuError):
    """No usable card: this process will not generate any more."""
    error_code = "gpu_lost"
    exit_code = EXIT_GPU_LOST


class StepTooSlow(GpuError):
    """One step went over the limit. The process stays usable."""
    error_code = "step_too_slow"


def _log(msg):
    cz_core._log(msg, mod="gpu")


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
def _as_bool(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def allow_cpu_fallback():
    v = os.environ.get("CRISPZ_ALLOW_CPU_FALLBACK")
    if v is None:
        v = _prefs.get("allow_cpu_fallback", CONFIG.get("allow_cpu_fallback", False))
    return _as_bool(v)


def _max_step_seconds():
    v = _prefs.get("max_step_seconds", CONFIG.get("max_step_seconds", 90))
    try:
        return max(0.0, float(v))
    except (TypeError, ValueError):
        return 90.0


def step_limit(index):
    """Seconds allowed for the step number `index` (0 = the first one) of a render; 0 = no
    limit. Measured on the 5090: 3.7 s a step at 1024x1024, 6 s at the 99th percentile; the
    first step also moves the DiT onto the card, up to 60 s on a render that succeeded."""
    # The same limit for every step: a tighter one after the first step would go here.
    return _max_step_seconds()


# ----------------------------------------------------------------------------
# Telling the errors apart
# ----------------------------------------------------------------------------
_LOST_RE = re.compile(r"cuda error|cuda_error|cudnn error|cublas_status|device-side assert|"
                      r"no cuda gpus are available|cuda driver", re.I)


def is_oom(e):
    """True when `e` is a lack of VRAM, in either of its two forms: torch's allocator one
    ("CUDA out of memory. Tried to allocate ...") and a direct CUDA call's one ("CUDA error:
    out of memory"). The second happens once torch's cache has reserved everything: a kernel
    loaded on demand, or onnxruntime (the detailer's face detector), finds nothing left and
    cannot claim anything back from that cache."""
    s = str(e).lower()
    return "out of memory" in s or "alloc_failed" in s


def is_gpu_lost(e):
    """True when `e` says the CUDA context is dead. An opaque "CUDA error: unknown error" is
    one, even though a full card can cause it: this process cannot compute any more."""
    if isinstance(e, GpuLost):
        return True
    if isinstance(e, GpuError) or is_oom(e):
        return False
    accelerator = getattr(torch, "AcceleratorError", None)      # torch >= 2.8
    if accelerator is not None and isinstance(e, accelerator):
        return True
    return isinstance(e, RuntimeError) and bool(_LOST_RE.search(str(e)))


def reraise_if_lost(e):
    """For the `except Exception` blocks that log and carry on: a lost card goes through."""
    if isinstance(e, GpuError):
        raise e
    if is_gpu_lost(e):
        raise _declare_lost("graphics card lost during the generation", e) from e


# ----------------------------------------------------------------------------
# The loss: declared once, remembered, and the process quits
# ----------------------------------------------------------------------------
_LOST = None             # the first reason, once the card is lost for this process
_EXIT_TIMER = None


def is_lost():
    return _LOST is not None


def _declare_lost(what, cause):
    """Logs, remembers, plans the exit; returns the GpuLost to raise. The driver's own words
    go into `detail` and the log, NOT into the message: a caller that matches "CUDA error"
    to restart the engine and try again must not do it for this one."""
    global _LOST
    detail = cause if isinstance(cause, str) else \
        f"{type(cause).__name__}: {(str(cause).strip().splitlines() or [''])[0]}"
    err = GpuLost(f"{what}, generation cancelled")
    err.detail = detail
    if _LOST is None:
        _LOST = detail
        _log(f"ERROR: {err} ({detail}). Nothing is rendered on the CPU. Check the card "
             f"(nvidia-smi, reboot if it is missing), then start crispz-minimax again.")
    if EXIT_ON_LOSS:
        _plan_exit()
    return err


def _plan_exit():
    global _EXIT_TIMER
    if _EXIT_TIMER is None:
        _log(f"the process quits in {EXIT_DELAY_S:.0f} s (exit code {EXIT_GPU_LOST})")
        _EXIT_TIMER = threading.Timer(EXIT_DELAY_S, _exit_now)
        _EXIT_TIMER.daemon = True
        _EXIT_TIMER.start()


def _exit_now():
    """os._exit: a normal exit runs torch's and the driver's cleanup, which can hang on a
    card that no longer answers."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:
            pass
    os._exit(EXIT_GPU_LOST)


# ----------------------------------------------------------------------------
# The check before a generation
# ----------------------------------------------------------------------------
_CPU_SAID = False


def require_card():
    """Refuses a process that started without CUDA, unless the CPU was asked for. Returns
    True when there is a card to check. Touches nothing on the card."""
    global _CPU_SAID
    if cz_core.DEVICE == "cuda":
        return True
    if not allow_cpu_fallback():
        raise _declare_lost("graphics card unavailable",
                            "torch found no CUDA device when the process started")
    if not _CPU_SAID:
        _CPU_SAID = True
        _log("WARNING: no CUDA card, rendering on the CPU because allow_cpu_fallback is on "
             "(several minutes a step)")
    return False


def _small_op():
    x = torch.ones(16, device="cuda")
    return float((x * 2).sum()) == 32.0         # float() waits for the card's answer


def preflight():
    """Before each generation: the card is there AND computes. is_available() alone is not
    enough, it keeps answering True in a process that has already used the card."""
    if not require_card():
        return
    if _LOST is not None:
        raise _declare_lost("graphics card unavailable", _LOST)
    if not torch.cuda.is_available():
        raise _declare_lost("graphics card unavailable", "torch.cuda.is_available() is False")
    box = {}

    def _probe():
        try:
            box["ok"] = _small_op()
        except Exception as e:
            box["e"] = e
    # In a thread: a call on a hung card may never return.
    th = threading.Thread(target=_probe, daemon=True)
    th.start()
    th.join(PROBE_TIMEOUT_S)
    if "e" in box:
        if is_oom(box["e"]):
            raise box["e"]                      # a full card: the usual OOM handling
        raise _declare_lost("graphics card unavailable", box["e"]) from box["e"]
    if not box.get("ok"):
        raise _declare_lost("graphics card unavailable",
                            "wrong result of a small operation" if "ok" in box else
                            f"no answer to a small operation in {PROBE_TIMEOUT_S:.0f} s")


# ----------------------------------------------------------------------------
# Windows sleep
# ----------------------------------------------------------------------------
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002      # screen off = modern standby on this kind of machine
_ES_AWAKE = _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED


def _exec_state(flags):
    """SetThreadExecutionState; False when refused or outside Windows."""
    if sys.platform != "win32":
        return False
    fn = ctypes.WinDLL("kernel32").SetThreadExecutionState
    fn.argtypes, fn.restype = [ctypes.c_uint32], ctypes.c_uint32
    return bool(fn(flags))


@contextlib.contextmanager
def keep_awake():
    """No sleep and no screen-off inside the block. The request belongs to the calling
    THREAD: it is made and released on the same one."""
    wanted = _as_bool(_prefs.get("keep_awake", CONFIG.get("keep_awake", True)))
    on = wanted and _exec_state(_ES_CONTINUOUS | _ES_AWAKE)
    if wanted and not on and sys.platform == "win32":
        _log("WARNING: Windows refused the no-sleep request, the PC may sleep during the render")
    try:
        yield
    finally:
        if on:
            _exec_state(_ES_AWAKE)         # restarts the idle timers: no screen-off between
            _exec_state(_ES_CONTINUOUS)    # two images of a series; then the release


# ----------------------------------------------------------------------------
# Telemetry
# ----------------------------------------------------------------------------
_SMI = ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used,"
        "pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits"]
_SMI_OFF = False


def _read_smi():
    """One text per card. Raises when nvidia-smi is missing, fails or does not answer."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    box = {}

    def _run():
        try:
            box["p"] = subprocess.run(_SMI, capture_output=True, text=True, creationflags=flags)
        except Exception as e:
            box["e"] = e
    # A thread rather than run(timeout=...): a process stuck in the driver cannot be
    # killed, and run() would wait for it for ever.
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(SMI_TIMEOUT_S)
    if "e" in box:
        raise box["e"]
    if "p" not in box:
        raise RuntimeError(f"no answer in {SMI_TIMEOUT_S:.0f} s")
    if box["p"].returncode:
        raise RuntimeError(f"exit code {box['p'].returncode}")
    out = []
    for line in box["p"].stdout.strip().splitlines():
        t, w, m, gen, width = [v.strip() for v in line.split(",")]
        out.append(f"{t} C, {w} W, {m} MiB used, PCIe gen {gen} x{width}")
    return out


def telemetry(when):
    global _SMI_OFF
    if _SMI_OFF or cz_core.DEVICE != "cuda" or \
            not _as_bool(_prefs.get("gpu_telemetry", CONFIG.get("gpu_telemetry", True))):
        return
    try:
        _log(f"{when}: " + " | ".join(_read_smi()))
    except Exception as e:
        _SMI_OFF = True
        _log(f"{when}: nvidia-smi failed ({e}), no more telemetry in this session")


# ----------------------------------------------------------------------------
# Speed
# ----------------------------------------------------------------------------
class StepWatch:
    """Times the steps of one denoise loop. tick() ends a step; check() can be called at any
    point inside one (the engine does it before each DiT block), so a step at 277 s is
    cancelled shortly after the limit and not at its end. A thread covers the step that
    never comes back: past STUCK_FACTOR x the limit nothing in Python can stop it, so the
    process quits (no JSON answer in that case)."""

    def __init__(self, steps):
        self.left = int(steps)
        self.index = 0
        self.on = cz_core.DEVICE == "cuda"
        self._done = threading.Event()

    def __enter__(self):
        self.mark = time.monotonic()
        if self.on and step_limit(0):
            threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        return False

    def _over(self, factor=1):
        """Seconds spent in the running step when over its limit x factor, else 0."""
        limit = step_limit(self.index) if self.on and self.left > 0 else 0
        spent = time.monotonic() - self.mark
        return spent if limit and spent > limit * factor else 0

    def check(self, *_hook_args):
        spent = self._over()
        if spent:
            raise StepTooSlow(f"generation cancelled: step {self.index + 1} has been running for "
                              f"more than {step_limit(self.index):.0f} s (max_step_seconds)")

    def tick(self):
        if not self.on or self.left <= 0:
            return
        torch.cuda.synchronize()       # CUDA is asynchronous: time the work, not its queuing
        self.check()
        self.index += 1
        self.left -= 1
        self.mark = time.monotonic()
        if self.left <= 0:
            self._done.set()

    def _watch(self):
        while not self._done.wait(min(5.0, max(0.05, step_limit(self.index) / 4))):
            spent = self._over(STUCK_FACTOR)
            if spent and not self._done.is_set():
                _log(f"ERROR: step {self.index + 1} stuck for {spent:.0f} s, the card does not "
                     f"give the hand back: the process quits (exit code {EXIT_GPU_LOST})")
                _exit_now()
                return


# ----------------------------------------------------------------------------
# Around one generation
# ----------------------------------------------------------------------------
_DEPTH = 0               # nested entry points; only touched under cz_pipeline._GPU_LOCK


@contextlib.contextmanager
def generation(what):
    """Wraps every entry point that renders (cz_pipeline._gpu_serial). The check, the
    no-sleep request and the telemetry belong to the OUTERMOST one; a CUDA failure becomes
    GpuLost at every level, so that no handler in between retries it."""
    global _DEPTH
    outer = _DEPTH == 0
    if outer:
        preflight()
    _DEPTH += 1
    try:
        with (keep_awake() if outer else contextlib.nullcontext()):
            if outer:
                telemetry(f"{what} start")
            try:
                yield
            except Exception as e:
                reraise_if_lost(e)
                raise
            finally:
                if outer:
                    telemetry(f"{what} end")
    finally:
        _DEPTH -= 1
