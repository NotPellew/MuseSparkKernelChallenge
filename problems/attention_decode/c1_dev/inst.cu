#include "c1.cu"
template __global__ void c1::dec_kernel<4, 3>(const c1::Params);
template __global__ void c1::dec_kernel<4, 4>(const c1::Params);
template __global__ void c1::ver_kernel<3>(const c1::Params);
template __global__ void c1::ver_kernel<4>(const c1::Params);
