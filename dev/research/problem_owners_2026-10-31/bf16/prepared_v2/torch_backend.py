# SPDX-License-Identifier: Apache-2.0
"""Explicit adapter for future reviewed use. No imports/builds at module load.

Caller supplies torch and an ALREADY compiled module. This file never compiles.
No actual GPU/torch invocation has been run for this source-only package.
"""
import os
from plan import TensorInfo


class TorchBackend:
    def __init__(self,torch,module,device):
        self.torch,self.module=torch,module
        self.device=torch.device(device)
        if self.device.type!='cuda':
            raise RuntimeError('CUDA device required')
        if self.device.index is None:
            self.device=torch.device('cuda',torch.cuda.current_device())

    def source_bundle_sha256(self):
        return self.module.source_bundle_sha256()

    def context(self):
        t=self.torch
        if t.cuda.current_device()!=self.device.index:
            raise RuntimeError('current device/backend mismatch')
        return os.getpid(),t.cuda.current_device(),self.module.context_key()

    def meta(self,tensor):
        t=self.torch
        if not tensor.is_cuda or tensor.dtype!=t.bfloat16:
            raise RuntimeError('expected CUDA BF16 tensor')
        return TensorInfo(tuple(tensor.shape),tuple(tensor.stride()),'bf16',str(tensor.device),tensor.data_ptr())

    def clone_weight(self,tensor):
        if tensor.device!=self.device:
            raise RuntimeError('weight/backend device mismatch')
        return tensor.detach().clone(memory_format=self.torch.contiguous_format)

    def empty_output(self,m,n):
        return self.torch.empty((m,n),dtype=self.torch.bfloat16,device=self.device)

    def inspect(self,mode,m):
        return dict(self.module.inspect(mode,m))

    def finish_prepare(self):
        self.torch.cuda.current_stream(self.device).synchronize()

    def launch(self,mode,m,w,x,out,expected_context,expected_kernel):
        stream=self.torch.cuda.current_stream(self.device).cuda_stream
        return dict(self.module.launch(mode,m,w.data_ptr(),x.data_ptr(),out.data_ptr(),stream,expected_context,expected_kernel))
