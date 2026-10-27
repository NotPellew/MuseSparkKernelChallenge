#include <torch/extension.h>

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lskc_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                    int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                    double neg_wa, int64_t stream);
int64_t lskc_occupancy(int64_t var, int64_t S, int64_t smem_extra, int64_t cap);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("lsk_launch", torch::wrap_pybind_function(lsk_launch), "lsk_launch");
m.def("lsk_occupancy", torch::wrap_pybind_function(lsk_occupancy), "lsk_occupancy");
m.def("lskc_launch", torch::wrap_pybind_function(lskc_launch), "lskc_launch");
m.def("lskc_occupancy", torch::wrap_pybind_function(lskc_occupancy), "lskc_occupancy");
}