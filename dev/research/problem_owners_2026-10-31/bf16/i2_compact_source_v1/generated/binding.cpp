// SPDX-License-Identifier: Apache-2.0
#include <pybind11/pybind11.h>
#include <cuda.h>
#include <stdint.h>
#include <stdexcept>
#include <string>
extern "C" int i2_fixed_o8_launch(int64_t,int64_t,int64_t,int64_t,uint64_t,int64_t,int64_t,int64_t,int);
extern "C" int i2_compact_o8_launch(int64_t,int64_t,int64_t,int64_t,uint64_t,int64_t,int64_t,int64_t,int);
extern "C" int i2_raw_o8_launch(int64_t,int64_t,int64_t,int64_t,uint64_t,int64_t,int64_t,int64_t,int);
static uint64_t context_key() {
  CUcontext c=nullptr;
  if (cuCtxGetCurrent(&c)!=CUDA_SUCCESS || !c) throw std::runtime_error("no current CUDA context");
  return reinterpret_cast<uint64_t>(c);
}
static int launch(int mode,int64_t wp,int64_t x,int64_t out,int64_t esc,uint64_t words,
                  int64_t t01,int64_t u01,int64_t stream,uint64_t context,int query) {
  if (context_key()!=context) throw std::runtime_error("CUDA context changed");
  if (!wp || !x || !out || wp%16 || x%16 || out%2 || query<0 || query>2)
    throw std::runtime_error("pointer/alignment/query");
  if (mode==0 && (!esc || esc%4 || words!=4096*32)) throw std::runtime_error("fixed sidecar");
  if (mode==1 && (!esc || esc%4 || words<4097)) throw std::runtime_error("compact sidecar");
  if (mode==2 && (esc || words)) throw std::runtime_error("raw sidecar must be absent");
  switch(mode) {
    case 0:return i2_fixed_o8_launch(wp,x,out,esc,words,t01,u01,stream,query);
    case 1:return i2_compact_o8_launch(wp,x,out,esc,words,t01,u01,stream,query);
    case 2:return i2_raw_o8_launch(wp,x,out,esc,words,t01,u01,stream,query);
    default:throw std::runtime_error("unsupported mode");
  }
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("launch",&launch);m.def("context_key",&context_key);
  m.def("generated_cuda_sha256",[](){return std::string("d54e66441272ba64fbfe37ca65f9da56d123d151e0fcad5e3ffc1c79b38084e8");});
}
