# r17 U rider (lab builds only, MOE_LAB): block-ordered streaming read of the touched experts' packed codes (Triton-like:
# CTA reads contiguous U * 4 KB blocks, block b = blockIdx.x + j * gridDim.x over the concatenated expert regions), to
# compare with r15 lab_stream (per-CTA contiguous slabs, ~3.5-3.65 TB/s on the judge) and with a fresh contiguous buffer.
rep('''  if (acc == 0x9e3779b9u) out[0] = acc;
}
#endif
}  // namespace moe''', '''  if (acc == 0x9e3779b9u) out[0] = acc;
}

template <int U, int NC>
__global__ void __launch_bounds__(256) lab_stream2_k(const uint4* __restrict__ w, const int* __restrict__ el, int ne,
                                                     long long ev, unsigned* out) {
  const long long bpe = ev / (256LL * U);
  const long long nb = bpe * ne;
  uint32_t acc = 0;
  for (long long b = blockIdx.x; b < nb; b += gridDim.x) {
    const int ei = (int)(b / bpe);
    const uint4* p = w + (long long)__ldg(el + ei) * ev + (b - (long long)ei * bpe) * 256LL * U + threadIdx.x;
    uint4 v[U];
#pragma unroll
    for (int k = 0; k < U; k++) {
      if (NC) v[k] = ldg_w(p + 256 * k);
      else asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v[k].x), "=r"(v[k].y), "=r"(v[k].z), "=r"(v[k].w) : "l"(p + 256 * k));
    }
#pragma unroll
    for (int k = 0; k < U; k++) acc ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;
}
#endif
}  // namespace moe''')
rep('''  else moe::lab_stream_k<16><<<grid, 256, 0, st>>>(wp, ep, (int)C, (long long)ev, op);
  C10_CUDA_CHECK(cudaGetLastError());
}
#endif''', '''  else moe::lab_stream_k<16><<<grid, 256, 0, st>>>(wp, ep, (int)C, (long long)ev, op);
  C10_CUDA_CHECK(cudaGetLastError());
}
void lab_stream2(torch::Tensor w, torch::Tensor el, int64_t ev, int64_t grid, int64_t u, int64_t nc, torch::Tensor out) {
  const uint4* wp = reinterpret_cast<const uint4*>(w.data_ptr());
  const int* ep = el.data_ptr<int>();
  unsigned* op = reinterpret_cast<unsigned*>(out.data_ptr());
  const int ne = (int)el.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  if (u == 4 && nc) moe::lab_stream2_k<4, 1><<<(int)grid, 256, 0, st>>>(wp, ep, ne, (long long)ev, op);
  else if (u == 8 && nc) moe::lab_stream2_k<8, 1><<<(int)grid, 256, 0, st>>>(wp, ep, ne, (long long)ev, op);
  else if (u == 16 && nc) moe::lab_stream2_k<16, 1><<<(int)grid, 256, 0, st>>>(wp, ep, ne, (long long)ev, op);
  else if (u == 8) moe::lab_stream2_k<8, 0><<<(int)grid, 256, 0, st>>>(wp, ep, ne, (long long)ev, op);
  else moe::lab_stream2_k<16, 0><<<(int)grid, 256, 0, st>>>(wp, ep, ne, (long long)ev, op);
  C10_CUDA_CHECK(cudaGetLastError());
}
#endif''')
rep('m.def("lab_stream", &lab_stream);\n', 'm.def("lab_stream", &lab_stream);\nm.def("lab_stream2", &lab_stream2);\n')
