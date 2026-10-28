// Compile-only ISA feature probe; never launched.
extern "C" __global__ void gather4_probe(unsigned dst, const void* map, unsigned bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {0, 0, 1, 2, 3}], [%2];" :: "r"(dst), "l"(map), "r"(bar) : "memory");
}
