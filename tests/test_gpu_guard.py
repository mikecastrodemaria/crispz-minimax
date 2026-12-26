"""A lost graphics card stops the engine (cz_gpu), simulated: no real card, no model.

  - no CUDA: every render entry point refuses before loading anything, never on the CPU;
  - the CPU only with allow_cpu_fallback;
  - a CUDA error raised during a step: one attempt, GpuLost, protocol answer with
    error_code "gpu_lost" and exit code 5, then the process quits;
  - out of memory keeps its own handling;
  - a step over the limit cancels the generation, a stuck one makes the process quit;
  - the no-sleep request is released on errors, a broken nvidia-smi changes nothing.

Run:  .venv/Scripts/python -m pytest tests/test_gpu_guard.py
"""
import json
import os
import subprocess
import sys
import time
import types

import pytest
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cz_cli  # noqa: E402
import cz_core  # noqa: E402
import cz_detailer  # noqa: E402
import cz_gpu as G  # noqa: E402
import cz_minimax as M  # noqa: E402
import cz_pipeline as P  # noqa: E402
import cz_protocol as cp  # noqa: E402
import cz_ui  # noqa: E402

UNKNOWN = "CUDA error: unknown error\nCUDA kernel errors might be asynchronously reported"
OOM = "CUDA error: out of memory"
IMG = Image.new("RGB", (64, 64), "gray")


class Exited(BaseException):
    """Stands for os._exit."""


@pytest.fixture(autouse=True)
def card(monkeypatch):
    """A card that works, simulated. Each test breaks what it needs."""
    monkeypatch.delenv("CRISPZ_ALLOW_CPU_FALLBACK", raising=False)
    for k in ("allow_cpu_fallback", "max_step_seconds", "keep_awake", "gpu_telemetry"):
        monkeypatch.delitem(cz_core._prefs, k, raising=False)
        monkeypatch.delitem(cz_core.CONFIG, k, raising=False)
    monkeypatch.setattr(cz_core, "DEVICE", "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(G, "_small_op", lambda: True)
    monkeypatch.setattr(G, "_read_smi", lambda: ["47 C"])
    monkeypatch.setattr(G, "_LOST", None)
    monkeypatch.setattr(G, "_EXIT_TIMER", None)
    monkeypatch.setattr(G, "_SMI_OFF", False)
    monkeypatch.setattr(G, "EXIT_ON_LOSS", False)
    states = []
    monkeypatch.setattr(G, "_exec_state", lambda f: states.append(f) or True)
    monkeypatch.setattr(G, "_exit_now", lambda: pytest.fail("the process would have quit"))
    yield types.SimpleNamespace(states=states)
    assert G._DEPTH == 0


@pytest.fixture
def loads(monkeypatch):
    """Counts the pipeline loads and gives a pipe whose call raises `loads.error`."""
    box = types.SimpleNamespace(n=0, calls=0, error=None)

    def get_pipe(kind="img2img"):
        box.n += 1
        return types.SimpleNamespace()

    def call(pipe, **kw):
        box.calls += 1
        if box.error is not None:
            raise box.error
        return types.SimpleNamespace(images=[IMG.copy()])
    monkeypatch.setattr(P, "get_pipe", get_pipe)
    monkeypatch.setattr(P, "_qwen_call", call)
    monkeypatch.setattr(P, "_set_slicing", lambda *a: None)
    monkeypatch.setattr(P, "_step_end_kwargs", lambda *a: {})
    monkeypatch.setattr(P, "_make_generator", lambda s: None)
    return box


RENDERS = {
    "generate": lambda: P.generate("a", 64, 64, 6, 1),
    "txt2img_run": lambda: P.txt2img_run("a", 64, 64, 6, 1),
    "generate_omni": lambda: P.generate_omni([IMG], "a", "", 64, 64, 6, 1),
    "inpaint_run": lambda: P.inpaint_run(IMG, Image.new("L", (64, 64), 255), "a", 6, 1.0, 1),
    "reframe": lambda: P.reframe(IMG, 16, 9, "contain", "a", 6, 1),
    "outpaint_directions": lambda: P.outpaint_directions(IMG, None, ["left"], "a", 6, 1),
    "process_one": lambda: P.process_one(IMG, None, 1.0, 0.3, 6, "a", 1, 0, 0),
}


# ---------------------------------------------------------- before a render ----
@pytest.mark.parametrize("name", sorted(RENDERS))
def test_cuda_unavailable_refuses_before_loading(name, loads, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(G.GpuLost, match="graphics card unavailable, generation cancelled"):
        RENDERS[name]()
    assert (loads.n, loads.calls) == (0, 0)


def test_a_process_started_without_a_card_never_renders_on_the_cpu(loads, monkeypatch):
    monkeypatch.setattr(cz_core, "DEVICE", "cpu")
    with pytest.raises(G.GpuLost):
        RENDERS["generate_omni"]()
    with pytest.raises(G.GpuLost):
        P._ensure_base()                    # the model is not loaded either
    assert loads.n == 0


@pytest.mark.parametrize("where", ["prefs", "config", "env"])
def test_the_cpu_is_used_only_when_asked_for(where, loads, monkeypatch):
    monkeypatch.setattr(cz_core, "DEVICE", "cpu")
    if where == "env":
        monkeypatch.setenv("CRISPZ_ALLOW_CPU_FALLBACK", "1")
    else:
        monkeypatch.setitem(cz_core._prefs if where == "prefs" else cz_core.CONFIG,
                            "allow_cpu_fallback", True)
    RENDERS["generate"]()
    assert loads.calls == 1


def test_a_card_that_does_not_compute_is_refused(loads, monkeypatch):
    def broken():
        raise RuntimeError(UNKNOWN)
    monkeypatch.setattr(G, "_small_op", broken)
    with pytest.raises(G.GpuLost):
        RENDERS["generate"]()
    assert loads.n == 0


def test_a_card_that_does_not_answer_is_refused(loads, monkeypatch):
    monkeypatch.setattr(G, "PROBE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(G, "_small_op", lambda: time.sleep(1))
    with pytest.raises(G.GpuLost) as e:
        RENDERS["generate"]()
    assert "no answer" in e.value.detail


def test_a_full_card_at_the_check_is_not_a_lost_card(loads, monkeypatch):
    def full():
        raise RuntimeError(OOM)
    monkeypatch.setattr(G, "_small_op", full)
    with pytest.raises(RuntimeError, match="out of memory") as e:
        RENDERS["generate"]()
    assert not isinstance(e.value, G.GpuError) and not G.is_lost()


def test_a_reframe_by_crop_needs_no_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert P.reframe(IMG, 16, 9, "cover", "", 6, 1).size[0] > 0


# ---------------------------------------------------------- during a render ----
@pytest.mark.parametrize("err, lost", [
    (RuntimeError(UNKNOWN), True),
    (torch.AcceleratorError("CUDA error: device-side assert triggered"), True)
    if hasattr(torch, "AcceleratorError") else (RuntimeError(UNKNOWN), True),
    (RuntimeError("No CUDA GPUs are available"), True),
    (RuntimeError(OOM), False),
    (torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"), False),
    (RuntimeError("mat1 and mat2 shapes cannot be multiplied"), False),
    (ValueError("CUDA error in a prompt"), False),
])
def test_telling_a_lost_card_from_the_rest(err, lost):
    assert G.is_gpu_lost(err) is lost


def test_a_cuda_error_during_a_step_is_not_retried(loads):
    loads.error = RuntimeError(UNKNOWN)
    with pytest.raises(G.GpuLost) as e:
        P.retry_on_oom("omni", P.generate_omni, [IMG], "a", "", 64, 64, 6, 1)
    assert loads.calls == 1
    # the message must not match a caller's "CUDA error -> restart and try again" rule
    assert "CUDA" not in str(e.value) and "unknown error" in e.value.detail
    # and the next one is refused at once, even though the card answers again
    loads.error = None
    with pytest.raises(G.GpuLost):
        RENDERS["generate"]()
    assert loads.calls == 1


def test_out_of_memory_keeps_its_retry(loads, monkeypatch):
    monkeypatch.setattr(P, "release_vram", lambda **k: None)
    loads.error = RuntimeError(OOM)
    with pytest.raises(RuntimeError, match="out of memory"):
        P.retry_on_oom("omni", P.generate_omni, [IMG], "a", "", 64, 64, 6, 1)
    assert loads.calls == 2 and not G.is_lost()


def test_the_detailer_does_not_hide_a_lost_card(loads, monkeypatch):
    monkeypatch.setattr(cz_detailer, "_feather_mask", lambda w, h: None)
    loads.error = RuntimeError(UNKNOWN)
    with pytest.raises(G.GpuLost):
        cz_detailer._detail_regions(Image.new("RGB", (512, 512)), [(10, 10, 110, 110)], "", 1,
                                    6, 0.3, "face", 0.3, 16, 4, None)


# ---------------------------------------------------------- the protocol ----
def test_the_protocol_answer_then_the_exit(loads, monkeypatch, tmp_path):
    src = tmp_path / "in.png"
    IMG.save(src)
    planned = []
    monkeypatch.setattr(G, "EXIT_ON_LOSS", True)
    monkeypatch.setattr(G, "EXIT_DELAY_S", 0.05)
    monkeypatch.setattr(G, "_exit_now", lambda: planned.append(1))
    monkeypatch.setattr(P, "set_edit_loras", lambda *a: None)
    loads.error = RuntimeError(UNKNOWN)
    spec = json.dumps({"protocol": 1, "prompt": "a red coat", "input": str(src), "seed": 1,
                       "out_dir": str(tmp_path)})
    r = cp.handle_edit_json(spec)
    assert (r["ok"], r["error_code"], r["exit_code"]) == (False, "gpu_lost", 5), r
    assert "unknown error" in r["detail"] and "CUDA" not in r["error"]
    time.sleep(0.4)
    assert planned == [1]


def test_the_detailer_pass_of_the_protocol_does_not_hide_it_either(loads, monkeypatch):
    def lost(*a, **k):
        raise G.GpuLost("graphics card lost during the generation, generation cancelled")
    monkeypatch.setattr(cz_detailer, "detail_faces", lost)
    r = cp.handle_gen_json(json.dumps({"protocol": 1, "prompt": "a", "width": 64, "height": 64,
                                       "seed": 1, "detail_faces": True}))
    assert r["ok"] is False and r["error_code"] == "gpu_lost", r


def test_an_ordinary_error_has_no_error_code():
    r = cp._run_error(ValueError("x"))
    assert r["exit_code"] == 1 and "error_code" not in r


def test_the_command_line_gives_exit_code_5(monkeypatch, capsys):
    def lost(argv):
        raise G.GpuLost("graphics card unavailable, generation cancelled")
    monkeypatch.setattr(cz_cli, "_cli_main", lost)
    assert cz_cli.cli_main([]) == 5
    assert "graphics card unavailable" in capsys.readouterr().err


def test_a_real_process_without_cuda_quits_with_code_5(tmp_path):
    """End to end: czp in its own process, the card hidden from it."""
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"protocol": 1, "prompt": "a", "width": 1024, "height": 1024}), "utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
               CRISPZ_ALLOW_CPU_FALLBACK="0")
    p = subprocess.run([sys.executable, "cz_protocol.py", "gen", "--local", "--spec", str(spec)],
                       cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                       timeout=120)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert p.returncode == 5 and r["error_code"] == "gpu_lost", (p.returncode, r, p.stderr[-500:])


def test_a_real_server_process_quits_with_code_5_after_a_loss():
    code = ("import time, cz_gpu as G\nG.EXIT_ON_LOSS, G.EXIT_DELAY_S = True, 0.2\n"
            "try:\n    G.reraise_if_lost(RuntimeError('CUDA error: unknown error'))\n"
            "except G.GpuLost:\n    print('answered', flush=True)\ntime.sleep(60)\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       timeout=50)
    assert p.returncode == 5 and "answered" in p.stdout, (p.returncode, p.stderr[-500:])


# ---------------------------------------------------------- batches ----
def test_a_folder_batch_stops_at_the_first_loss(loads, tmp_path):
    for n in "abc":
        IMG.save(tmp_path / f"{n}.png")
    loads.error = RuntimeError(UNKNOWN)
    with pytest.raises(G.GpuLost):
        cz_ui.run(None, str(tmp_path), None, 1.0, 0.3, 6, "", 1, 0, 0, save_mode="display",
                  output_dir=str(tmp_path), output_format="png", do_esrgan=False)
    assert loads.calls == 1


# ---------------------------------------------------------- the speed limit ----
class _Block(torch.nn.Module):
    def __init__(self, pause):
        super().__init__()
        self.pause = pause

    def forward(self, x):
        time.sleep(self.pause)
        return x


def _engine(pause, blocks=4):
    """MiniMaxPipe.__call__ over a fake denoise loop of real modules."""
    pipe = object.__new__(M.MiniMaxPipe)
    tr = torch.nn.Module()
    tr.transformer_blocks = torch.nn.ModuleList(_Block(pause) for _ in range(blocks))
    ran = []

    def loop(output=None, **kw):
        for i in range(M.PDD_STEPS):
            for b in tr.transformer_blocks:
                b(torch.zeros(1))
                ran.append(i)
            pipe._ctx["watch"].tick()
        return [IMG]
    loop.transformer = tr
    pipe.__dict__.update(_mp=loop, _start=0, _ctx=None, _last_x0=None, _interrupt=False,
                         _cz_run_steps=None, _said=set())
    pipe.__dict__.update(_say_once=lambda *a: None, maybe_free_model_hooks=lambda: None,
                         _conditioning=lambda p, r: (torch.zeros(1), None))
    return pipe, tr, ran


@pytest.fixture
def cpu_exec(monkeypatch):
    monkeypatch.setattr(M.MiniMaxPipe, "_execution_device", property(lambda s: "cpu"))


def test_a_slow_step_is_cancelled_inside_the_step(cpu_exec, monkeypatch):
    monkeypatch.setitem(cz_core._prefs, "max_step_seconds", 0.3)
    pipe, tr, ran = _engine(pause=0.2)            # 0.8 s a step, checked at each block
    with pytest.raises(G.StepTooSlow, match="max_step_seconds"):
        pipe(prompt="a", width=1024, height=1024)
    assert 1 <= len(ran) < 4 and pipe._ctx is None
    assert not any(b._forward_pre_hooks for b in tr.transformer_blocks)
    assert not G.is_lost()                        # the engine stays usable


def test_a_normal_speed_goes_through(cpu_exec, monkeypatch):
    monkeypatch.setitem(cz_core._prefs, "max_step_seconds", 5)
    pipe, _tr, ran = _engine(pause=0)
    assert pipe(prompt="a", width=1024, height=1024).images == [IMG]
    assert len(ran) == 4 * M.PDD_STEPS


def test_a_stuck_step_makes_the_process_quit(monkeypatch):
    quits = []
    monkeypatch.setitem(cz_core._prefs, "max_step_seconds", 0.1)
    monkeypatch.setattr(G, "_exit_now", lambda: quits.append(1))
    with G.StepWatch(6):
        time.sleep(0.6)
    assert quits == [1]


def test_no_limit_with_zero_and_after_the_last_step(monkeypatch):
    monkeypatch.setitem(cz_core._prefs, "max_step_seconds", 0)
    with G.StepWatch(1) as w:
        w.mark -= 1000
        w.check()
    monkeypatch.setitem(cz_core._prefs, "max_step_seconds", 10)
    with G.StepWatch(1) as w:
        w.tick()
        w.mark -= 1000                            # the decode is not a step
        w.check()


# ---------------------------------------------------------- sleep, telemetry ----
def test_the_no_sleep_request_is_released_even_on_an_error(card, loads):
    RENDERS["txt2img_run"]()                      # nested entry points: one request
    asked = [0x80000003, 0x3, 0x80000000]
    assert card.states == asked
    loads.error = RuntimeError(UNKNOWN)
    with pytest.raises(G.GpuLost):
        RENDERS["generate"]()
    assert card.states == asked * 2


def test_a_failing_nvidia_smi_does_not_stop_the_render(loads, monkeypatch, capsys):
    calls = []

    def broken():
        calls.append(1)
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(G, "_read_smi", broken)
    RENDERS["generate"]()
    RENDERS["generate"]()
    assert loads.calls == 2 and len(calls) == 1
    assert capsys.readouterr().err.count("nvidia-smi failed") == 1


def test_one_telemetry_line_at_each_end(loads, capsys):
    RENDERS["txt2img_run"]()
    lines = [x for x in capsys.readouterr().err.splitlines() if "47 C" in x]
    assert lines == ["[crispz][gpu] txt2img_run start: 47 C", "[crispz][gpu] txt2img_run end: 47 C"]
