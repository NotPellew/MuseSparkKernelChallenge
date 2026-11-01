// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

struct TinyODescriptor {
  const void* kernel;
  const char* symbol;
  int mode, m, grid_x, grid_y, block_x, smem_bytes;
};
// mode 0: complete raw-layout MMA control, m=1..9.
// mode 1: complete raw-layout vector SIMT, m=1 only.
extern "C" int tiny_o_resolve(int mode, int m, TinyODescriptor* desc);
extern "C" int tiny_o_attributes(const TinyODescriptor* desc, int* binary_version,
                                int* ptx_version, int* regs, uint64_t* local_bytes);
extern "C" int tiny_o_launch(const TinyODescriptor* desc, uint64_t w, uint64_t x,
                            uint64_t out, uint64_t stream);
