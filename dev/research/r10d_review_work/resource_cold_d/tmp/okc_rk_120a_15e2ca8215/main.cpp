#include <torch/extension.h>

int64_t rk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t SC, int64_t SA,
                  int64_t evict, int64_t pdl, int64_t minsmem, int64_t stream);
int64_t rk_clusters(int64_t var, int64_t SC, int64_t minsmem);
int64_t rk_zero_launch(int64_t out, int64_t n4, int64_t stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("rk_launch", torch::wrap_pybind_function(rk_launch), "rk_launch");
m.def("rk_clusters", torch::wrap_pybind_function(rk_clusters), "rk_clusters");
m.def("rk_zero_launch", torch::wrap_pybind_function(rk_zero_launch), "rk_zero_launch");
}