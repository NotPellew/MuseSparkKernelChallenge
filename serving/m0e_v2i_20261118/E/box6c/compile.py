"""Ahead-of-time compilation in the judge image. No device allocation or CUDA execution."""
import importlib
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch


def wgs():
    path=Path("/sgl-workspace/sglang/python/sglang/srt/layers/moe/muse_spark_wgs/build.py")
    spec=importlib.util.spec_from_file_location("wgs_offline",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The frozen compiler asks for a capability only to choose nvcc flags and a file name.
    with patch.object(torch.cuda,"get_device_capability",return_value=(9,0)):
        for prmt,sc6 in ((True,True),(True,False),(False,False)):
            lib=mod._ext(mod.kernel_defines(prmt=prmt,sc6=sc6))
            print("PREBUILT",lib.__file__,flush=True)


def sgl():
    from sglang.kernels.jit.utils.arch import override_jit_cuda_arch
    with override_jit_cuda_arch(9,0,"a"):
        for module, name, args in modules():
            fn=getattr(importlib.import_module("sglang.kernels.ops."+module),name)
            print("BUILD",module,name,args,flush=True)
            fn(*args)
            print("BUILT",module,args,flush=True)
        from sglang.kernels.ops.activation.activation import activation_module
        from sglang.kernels.jit.utils import arch
        # Stock activation_module asks is_cuda() to select --use_fast_math.
        with patch.object(arch, "is_cuda", return_value=True):
            for fast in (True, False):
                activation_module(torch.bfloat16, fast_math=fast)


def modules():
    yield "quantization.gptq_marlin_repack","_jit_gptq_marlin_repack_module",()
    # Gate/up and down differ in zero_inactive_output. Cover both local-remapped
    # and global-ID EP Marlin dispatch without changing the model's dispatch.
    for is_ep in (True, False):
        for zero_inactive in (False, True):
            yield "moe.moe_wna16_marlin", "_jit_moe_wna16_marlin_module", (
                torch.bfloat16, is_ep, False, not is_ep, zero_inactive, not is_ep
            )
    yield "moe.moe_align", "_jit_moe_align_module", (torch.int32, True, False, False)
    yield "moe.moe_align_single_token", "_jit_align_single_token_module", (True,)
    yield "moe.moe_topk_sum","_jit_topk_sum_module",()
    for w in (1,4):
        for m in (0,1):
            yield "moe.muse_spark_routing_jit","_jit_module",(8,8,m,w)
    for n in (4096,8192):
        yield "communication.muse_spark_all_gather","_jit_module",(n,8)

    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import _cluster_launch_config, norm_residual_launch_config
    from sglang.kernels.ops.gemm.muse_spark_router_gemm import MAX_TOKENS
    configs={norm_residual_launch_config(8192,t) for t in (1,2,3,4,32,256,1088,2048,8704,16384)}
    # On Hopper the wrapper picks cluster=1 for small decode graph buckets.
    # Large prefill already uses cluster=1 in its regular shape policy.
    configs.update((1, *_cluster_launch_config(8192, t, 1)) for t in (1, 256))
    for cluster,threads,prefetch in sorted(configs):
        yield "layernorm.muse_spark_norm_residual_jit","_jit_module",(8192,threads,prefetch,cluster)
    for value in (False,True):
        yield "communication.muse_spark_all_gather_norm_residual","_jit_module",(8192,8,norm_residual_launch_config(8192,16384),value,True,True)
    yield "layernorm.muse_spark_norm_gate_jit","_jit_module",(torch.bfloat16,64)
    yield "gemm.muse_spark_router_gemm","_jit_module",(MAX_TOKENS,8192)
    # Native NVFP4 quant uses Blackwell e2m1x2 instructions. ModelOpt selects
    # W4A16 Marlin on Hopper, bypassing that quantizer (weights remain NVFP4).



def package():
    cache = Path("/compile")
    destination = Path("/emit")
    members = set()
    binaries = {}
    def add_binary(path):
        relative = path.relative_to(cache).as_posix()
        if path.suffix == ".so":
            listing = subprocess.check_output(["cuobjdump", "--list-elf", path], text=True)
            if "sm_90" not in listing:
                raise RuntimeError(f"No sm90 device ELF in {relative}")
        else:
            hdr = path.read_bytes()[:64]
            # e_machine = EM_CUDA; e_flags & 255 is the physical SM version.
            if hdr[:6] != b"\x7fELF\x02\x01" or int.from_bytes(hdr[18:20], "little") != 190 or hdr[48] != 90:
                raise RuntimeError(f"Wrong GPU architecture in {relative}")
        binaries[relative] = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()

    extensions = sorted((cache / "extensions").glob("*/*.so"))
    for path in extensions:
        add_binary(path)
        # Torch load_inline regenerates its Ninja file, then invokes Ninja. Include
        # its dependency log, sources, objects and nanosecond mtimes for a no-op build.
        members.update(x for x in path.parent.iterdir() if x.is_file() and x.name != "lock")
    for path in sorted((cache / "jit").glob("sm90a/*/build-*/deps-*/*.so")):
        add_binary(path)
        members.update((path, path.parent / "sgl_deps.json"))
    for path in sorted((cache / "triton").glob("*/*.cubin")):
        add_binary(path)
        # The group records every constituent by filename. Triton requires all of
        # them on lookup, even when the binary itself matches.
        members.update(x for x in path.parent.iterdir() if x.is_file())
    if len(extensions) != 3 or not any(p.endswith(".cubin") for p in binaries):
        raise RuntimeError("Incomplete cache families")
    if any(not p.is_file() or p.is_symlink() for p in members):
        raise RuntimeError("Invalid cache member")
    names = sorted(p.relative_to(cache).as_posix() for p in members)
    archive = destination / "cache.tar.gz"
    subprocess.run(["tar", "--format=pax", "--pax-option=delete=atime,delete=ctime",
                    "--owner=0","--group=0","--numeric-owner","--no-recursion","-C",cache,
                    "-czf",archive,"--null","-T","-"],check=True,
                   input=b"\0".join(n.encode() for n in names) + b"\0")
    inventory = {
        "archive_sha256": hashlib.file_digest(archive.open("rb"), "sha256").hexdigest(),
        "archive_bytes": archive.stat().st_size,
        "image": "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f",
        "in_container_prefix": "/compile",
        "files": len(names), "binary_sha256": binaries,
        "device_runtime": [
            "CUDA graph objects, NCCL/NVLink communicators and native driver module handles are created per rank on the live device.",
            "FA3 and PyTorch libraries ship in the judge image. Runtime-selected launch variants or autotuning dependent on the installed driver, heap sizes or live tensor alignments may still incur first-use cost."
        ]
    }
    (destination / "cache-inventory.json").write_text(json.dumps(inventory,indent=2,sort_keys=True) + "\n")
    print("PACKED",len(names),len(binaries),archive.stat().st_size,flush=True)


def verify():
    from sglang.kernels.jit.utils.compile import ninja
    # A lookup miss must fail rather than quietly repopulating this test cache.
    with patch.object(ninja, "build", side_effect=RuntimeError("SGLang cache miss")):
        sgl()
    wgs()
    # A wheel may invoke Ninja even on an exact hit. Ensure it scheduled zero
    # build steps and link/load did not replace any restored WGS libraries.
    for root in Path("/compile/extensions").iterdir():
        result = subprocess.check_output(["ninja","-n","-C",root],text=True)
        if "no work to do" not in result:
            raise RuntimeError(f"WGS cache miss: {root.name}: {result}")
    from triton import knobs
    def listener(*, cache_hit, **_):
        if not cache_hit:
            raise RuntimeError("Triton cache miss")
    knobs.compilation.listener = listener
    import prebuild_triton
    prebuild_triton.main()
    print("VERIFIED SGLANG WGS TRITON",flush=True)


if __name__ == "__main__":
    {"wgs":wgs, "sgl":sgl, "package":package, "verify":verify}[sys.argv[1]]()
