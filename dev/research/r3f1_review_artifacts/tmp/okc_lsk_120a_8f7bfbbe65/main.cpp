#include <torch/extension.h>

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("lsk_launch", torch::wrap_pybind_function(lsk_launch), "lsk_launch");
m.def("lsk_occupancy", torch::wrap_pybind_function(lsk_occupancy), "lsk_occupancy");
}