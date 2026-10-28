#!/usr/bin/env bash
# Compile-only probe (CPU lane): which proxy-fence variants does the JUDGE image's nvcc accept for sm_90a, and what SASS do they lower to?
set -u
cd "$(mktemp -d)"
nvcc --version | tail -1
for v in "" "fence.proxy.async.shared::cta;" "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"; do
cat > t.cu <<EOT
__global__ void k(float* o){ __shared__ float s[256]; __shared__ unsigned long long mb; if(threadIdx.x==0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 256;" :: "r"((unsigned)__cvta_generic_to_shared(&mb))); s[threadIdx.x]=threadIdx.x; __syncthreads();
 float v=s[(threadIdx.x*7)&255];
 asm volatile("$v" ::: "memory");
 asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" :: "r"((unsigned)__cvta_generic_to_shared(&mb)) : "memory");
 o[threadIdx.x]=v; }
EOT
echo "=== [${v:-no fence}]"
if nvcc -arch=sm_90a -cubin -o t.cubin t.cu 2>err.txt; then cuobjdump -sass t.cubin | grep -E "LDS|NOP|FENCE|MEMBAR|ARRIVE" | sed 's/^\s*//' | cut -c1-70; else head -3 err.txt; fi
done
