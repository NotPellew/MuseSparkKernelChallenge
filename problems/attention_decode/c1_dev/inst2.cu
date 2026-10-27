#include "c2.cu"
template __global__ void c1::dec_kernel<4, 2, false>(const c1::Params);
template __global__ void c1::dec_kernel<4, 2, true>(const c1::Params);
template __global__ void c1::dec_kernel<4, 3, false>(const c1::Params);
template __global__ void c1::dec_kernel<4, 3, true>(const c1::Params);
template __global__ void c1::dec_kernel<4, 4, false>(const c1::Params);
template __global__ void c1::dec_kernel<4, 4, true>(const c1::Params);
template __global__ void c1::ver_kernel<2, false>(const c1::Params);
template __global__ void c1::ver_kernel<2, true>(const c1::Params);
template __global__ void c1::ver_kernel<3, false>(const c1::Params);
template __global__ void c1::ver_kernel<3, true>(const c1::Params);
template __global__ void c1::ver_kernel<4, false>(const c1::Params);
template __global__ void c1::ver_kernel<4, true>(const c1::Params);
template __global__ void c1::ver_kernel<6, false>(const c1::Params);
template __global__ void c1::ver_kernel<6, true>(const c1::Params);
