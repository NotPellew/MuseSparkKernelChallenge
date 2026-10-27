#include <torch/extension.h>

int64_t lzk_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t minsmem, int64_t q4, double neg_wa, int64_t patch,
                   int64_t stream);
int64_t lzk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lzk_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("lzk_launch", torch::wrap_pybind_function(lzk_launch), "lzk_launch");
m.def("lzk_occupancy", torch::wrap_pybind_function(lzk_occupancy), "lzk_occupancy");
m.def("lzk_decode_launch", torch::wrap_pybind_function(lzk_decode_launch), "lzk_decode_launch");
}