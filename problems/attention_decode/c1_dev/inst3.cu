#include "c3.cu"
template __global__ void c1::dec_kernel<4, 2, false>(const c1::Params);
template __global__ void c1::dec_kernel<4, 3, false>(const c1::Params);
template __global__ void c1::dec_kernel<4, 4, false>(const c1::Params);
template __global__ void c1::ver_kernel<3, false>(const c1::Params);
template __global__ void c1::ver_kernel<4, false>(const c1::Params);
template __global__ void c1::vf_kernel<2>(const c1::Params);
template __global__ void c1::vf_kernel<3>(const c1::Params);
template __global__ void c1::vf_kernel<4>(const c1::Params);
template __global__ void c1::vf_kernel<6>(const c1::Params);
