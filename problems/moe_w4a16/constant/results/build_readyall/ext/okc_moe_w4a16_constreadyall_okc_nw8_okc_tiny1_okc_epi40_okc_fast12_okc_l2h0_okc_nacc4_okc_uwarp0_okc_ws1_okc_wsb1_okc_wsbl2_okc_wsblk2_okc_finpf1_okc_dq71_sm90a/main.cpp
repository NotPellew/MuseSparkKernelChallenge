#include <torch/extension.h>

#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
void okc_set_coop(int64_t m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("okc_run", torch::wrap_pybind_function(okc_run), "okc_run");
m.def("okc_set_pdl", torch::wrap_pybind_function(okc_set_pdl), "okc_set_pdl");
m.def("okc_set_coop", torch::wrap_pybind_function(okc_set_coop), "okc_set_coop");
}