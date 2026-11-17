"""Diagnostic on the guard-only draft: force FP32 only around local GEMMs, same numerical bounds."""
import torch
import sglang.srt.layers.communication.muse_spark_gemm_ag as ag
import l3_projection_image
original = ag.gemm_local

def guarded(comm, x, weight):
    matmul = torch.backends.cuda.matmul
    saved = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        matmul.allow_bf16_reduced_precision_reduction = (False, saved[1])
        return original(comm, x, weight)
    finally:
        matmul.allow_bf16_reduced_precision_reduction = saved

ag.gemm_local = guarded
l3_projection_image.main()
