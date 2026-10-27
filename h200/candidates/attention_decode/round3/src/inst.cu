#include "sl.cu"
template __global__ void sl::sl_kernel<false, 8, 0>(const sl::Params);
template __global__ void sl::sl_kernel<false, 8, 3>(const sl::Params);
template __global__ void sl::sl_kernel<true, 8, 0>(const sl::Params);
template __global__ void sl::sl_kernel<true, 16, 1>(const sl::Params);
