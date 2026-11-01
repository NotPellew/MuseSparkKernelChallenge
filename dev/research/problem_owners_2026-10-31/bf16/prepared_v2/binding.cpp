// SPDX-License-Identifier: Apache-2.0
// Raw-pointer binding: Python validates shapes/ownership, native code selects
// the exact kernel pointer it both reports and passes to cudaLaunchKernel.
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <stdexcept>
#include <string>
#include "tiny_o_abi.h"
#include "build_identity.h"
namespace py = pybind11;

static uint64_t context_key() {
  CUcontext c = nullptr;
  if (cuCtxGetCurrent(&c) != CUDA_SUCCESS || !c)
    throw std::runtime_error("no current CUDA context");
  return reinterpret_cast<uint64_t>(c);
}
static TinyODescriptor resolve(int mode, int m) {
  TinyODescriptor d{};
  if (tiny_o_resolve(mode,m,&d)) throw std::runtime_error("unsupported tiny-o mode/shape");
  return d;
}
static py::dict describe(const TinyODescriptor& d) {
  py::dict r;
  r["mode"]=d.mode; r["m"]=d.m; r["symbol"]=d.symbol;
  r["kernel_pointer"]=reinterpret_cast<uint64_t>(d.kernel);
  r["grid"]=py::make_tuple(d.grid_x,d.grid_y,1);
  r["block"]=py::make_tuple(d.block_x,1,1); r["smem_bytes"]=d.smem_bytes;
  return r;
}
static py::dict inspect(int mode, int m) {
  const auto d=resolve(mode,m); auto r=describe(d);
  int binary=0,ptx=0,regs=0; uint64_t local=0;
  if (tiny_o_attributes(&d,&binary,&ptx,&regs,&local))
    throw std::runtime_error("CUDA function attributes unavailable");
  r["binary_version"]=binary; r["ptx_version"]=ptx;
  r["num_regs"]=regs; r["local_bytes"]=local;
  r["cuda_context"]=context_key();
  // Attribute versions and a function pointer are NOT loaded-image byte hashes.
  return r;
}
static py::dict launch(int mode, int m, uint64_t w, uint64_t x, uint64_t out,
                       uint64_t stream, uint64_t expected_context, uint64_t expected_kernel) {
  if (context_key()!=expected_context) throw std::runtime_error("CUDA context changed");
  const auto d=resolve(mode,m); auto r=describe(d);
  if (reinterpret_cast<uint64_t>(d.kernel)!=expected_kernel)
    throw std::runtime_error("resolved kernel changed before launch");
  const int e=tiny_o_launch(&d,w,x,out,stream);
  if (e) throw std::runtime_error("tiny-o CUDA launch error "+std::to_string(e));
  return r;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("inspect",&inspect); m.def("launch",&launch); m.def("context_key",&context_key);
  m.def("source_bundle_sha256",[](){ return std::string(TINY_O_SOURCE_SHA256); });
}
