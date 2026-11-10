"""Minimal safetensors reader/writer (no third-party dependency).

SGLang loads checkpoints through ``safetensors``; this module writes the same
container so the tiny model needs nothing beyond torch. Format::

    <u64 little-endian header length N><N bytes of JSON header><tensor data>

The header maps a tensor name to ``{"dtype", "shape", "data_offsets"}`` with the
offsets relative to the start of the data section. Tensors are written in the
order they are added, which keeps peak host memory at one tensor.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
import torch

_TORCH_TO_ST = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.float8_e4m3fn: "F8_E4M3",
}
_ST_TO_NP = {
    "BF16": np.uint16,
    "F16": np.float16,
    "F32": np.float32,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "I8": np.int8,
    "F8_E4M3": np.uint8,
}


def _bytes_of(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


@dataclass
class _Entry:
    name: str
    shape: list[int]
    dtype: str
    begin: int
    end: int


class Writer:
    """Add tensors (metadata only), then ``save`` generates and writes them."""

    def __init__(self) -> None:
        self._entries: list[_Entry] = []
        self._gens: list = []
        self._offset = 0
        self.total_bytes = 0

    def add(self, name: str, shape, dtype: torch.dtype, gen) -> None:
        """``gen()`` returns the tensor for ``name`` when the file is written."""
        if dtype not in _TORCH_TO_ST:
            raise TypeError(f"{name}: unsupported dtype {dtype}")
        shape = list(shape)
        nbytes = int(np.prod(shape)) * torch.empty(0, dtype=dtype).element_size()
        self._entries.append(
            _Entry(name, shape, _TORCH_TO_ST[dtype], self._offset, self._offset + nbytes)
        )
        self._gens.append(gen)
        self._offset += nbytes
        self.total_bytes = self._offset

    def save(self, path: str) -> None:
        header = {
            e.name: {"dtype": e.dtype, "shape": e.shape, "data_offsets": [e.begin, e.end]}
            for e in self._entries
        }
        blob = json.dumps(header, separators=(",", ":")).encode()
        pad = (-len(blob)) % 8
        blob += b" " * pad
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(blob)))
            fh.write(blob)
            for e, gen in zip(self._entries, self._gens):
                t = gen()
                if list(t.shape) != e.shape:
                    raise RuntimeError(f"{e.name}: generated {tuple(t.shape)} != {e.shape}")
                buf = t.detach().to("cpu").contiguous()
                if buf.dtype != torch.uint8:
                    buf = buf.view(torch.uint8).reshape(-1)
                else:
                    buf = buf.reshape(-1)
                if buf.numel() != e.end - e.begin:
                    raise RuntimeError(f"{e.name}: {buf.numel()} B != {e.end - e.begin} B")
                buf.numpy().tofile(fh)
                del t, buf


def read_header(path: str) -> dict:
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(n))


def iter_tensors(path: str):
    """Yield (name, dtype_str, shape, torch tensor) one tensor at a time."""
    import os

    header = read_header(path)
    base = 8 + struct.unpack("<Q", open(path, "rb").read(8))[0]
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            if end > size - base:
                raise RuntimeError(f"{name}: offsets past the end of {path}")
            np_dtype = np.dtype(_ST_TO_NP[meta["dtype"]])
            if meta["dtype"] == "BF16":
                np_dtype = np_dtype.newbyteorder("<")
            fh.seek(base + begin)
            raw = np.fromfile(fh, dtype=np_dtype, count=end - begin).reshape(meta["shape"])
            if meta["dtype"] == "BF16":
                t = torch.from_numpy(raw.view(np.uint16)).view(torch.bfloat16)
            elif meta["dtype"] == "F8_E4M3":
                t = torch.from_numpy(raw.view(np.uint8)).view(torch.float8_e4m3fn)
            else:
                t = torch.from_numpy(raw)
            yield name, meta["dtype"], meta["shape"], t
