"""The header readings of the model menus are kept on disk: a library of several thousand
LoRAs is read once, not at every start."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from safetensors.torch import save_file

import cz_pipeline as P


def _forget():
    P._FILE_INFO_CACHE.clear()
    P._FILE_INFO_LOADED[0] = False
    P._FILE_INFO_DIRTY[0] = 0


def test_the_readings_survive_a_restart_and_a_changed_file_is_read_again():
    d = tempfile.mkdtemp()
    old = P._FILE_INFO_DISK
    P._FILE_INFO_DISK = os.path.join(d, "file_info.json")
    names = [f"l{i}.safetensors" for i in range(3)] + ["old.pt"]
    try:
        for n in names[:3]:
            save_file({"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": torch.zeros(2, 5376),
                       "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": torch.zeros(4, 2)},
                      os.path.join(d, n))
        with open(os.path.join(d, "old.pt"), "wb") as f:
            f.write(b"\x80\x02" + b"x" * 64)                  # a pickle: no header to read
        _forget()
        first = P._labels(names, lambda rel: os.path.join(d, rel), "lora")
        assert os.path.isfile(P._FILE_INFO_DISK)
        assert all(P.engine.MODEL_LABEL in lab for lab, _ in first[:3]), first
        assert P.engine.MODEL_LABEL not in first[3][0]

        _forget()                                             # a new session
        reads = []
        real = P._safetensors_header
        P._safetensors_header = lambda path: reads.append(path) or real(path)
        try:
            assert P._labels(names, lambda rel: os.path.join(d, rel), "lora") == first
            assert reads == [], reads                         # nothing opened again
            save_file({"x.lora_A.weight": torch.zeros(2, 3), "x.lora_B.weight": torch.zeros(3, 2)},
                      os.path.join(d, names[0]))
            os.utime(os.path.join(d, names[0]), (1, 1))       # another stamp
            again = P._labels(names, lambda rel: os.path.join(d, rel), "lora")
            assert [os.path.basename(r) for r in reads] == [names[0]], reads
            assert P.engine.MODEL_LABEL not in again[0][0]
        finally:
            P._safetensors_header = real
    finally:
        P._FILE_INFO_DISK = old
        _forget()


def test_an_unreadable_cache_file_is_said_and_ignored():
    d = tempfile.mkdtemp()
    old = P._FILE_INFO_DISK
    P._FILE_INFO_DISK = os.path.join(d, "file_info.json")
    try:
        with open(P._FILE_INFO_DISK, "w") as f:
            f.write("{ not json")
        _forget()
        P._file_info_disk_load()
        assert P._FILE_INFO_LOADED[0] and not P._FILE_INFO_CACHE
    finally:
        P._FILE_INFO_DISK = old
        _forget()
