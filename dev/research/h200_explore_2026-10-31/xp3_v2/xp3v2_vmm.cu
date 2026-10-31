// XP3 v2: CUDA virtual-memory-management allocation helper, ordinary vs compressible (CU_MEM_ALLOCATION_COMP_GENERIC).
// Pure driver API through dlopen("libcuda.so.1"). The ONLY difference between the two kinds of allocation is
// allocFlags.compressionType in cuMemCreate; granularity, VA reservation, mapping and access are identical.
// v2 vs v1 (review xp3_review_sol.md findings 1 and 7): every CUresult is returned SEPARATELY (the Python side classifies
// "explicitly unsupported" vs "API / init / OOM / unknown" strictly), rollback and free codes are returned per call and never
// OR-ed together, and copy and sync codes are separate. The GRANTED compression type is read back from the handle.
// Nothing here claims that data are physically compressed.
#include <cuda.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static_assert(sizeof(CUmemAllocationProp) == 32, "CUmemAllocationProp layout changed: re-review the ABI");
static_assert(offsetof(CUmemAllocationProp, allocFlags) == 24, "CUmemAllocationProp::allocFlags offset changed");

namespace {
struct Drv {
  void* h = nullptr;
  CUresult (*DeviceGetAttribute)(int*, CUdevice_attribute, CUdevice);
  CUresult (*GetGran)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  CUresult (*Create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  CUresult (*Reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  CUresult (*Map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  CUresult (*SetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
  CUresult (*GetProps)(CUmemAllocationProp*, CUmemGenericAllocationHandle);
  CUresult (*Unmap)(CUdeviceptr, size_t);
  CUresult (*Release)(CUmemGenericAllocationHandle);
  CUresult (*AddrFree)(CUdeviceptr, size_t);
  CUresult (*CopyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
  CUresult (*CtxSync)();
  CUresult (*CtxGetCurrent)(CUcontext*);
  CUresult (*ErrName)(CUresult, const char**);
  bool ok = false;
};
Drv g;

template <typename T>
bool sym(T& f, const char* n) {
  f = reinterpret_cast<T>(dlsym(g.h, n));
  return f != nullptr;
}

bool init() {
  if (g.ok) return true;
  g.h = dlopen("libcuda.so.1", RTLD_NOW);
  if (!g.h) return false;
  g.ok = sym(g.DeviceGetAttribute, "cuDeviceGetAttribute") && sym(g.GetGran, "cuMemGetAllocationGranularity") &&
         sym(g.Create, "cuMemCreate") && sym(g.Reserve, "cuMemAddressReserve") && sym(g.Map, "cuMemMap") &&
         sym(g.SetAccess, "cuMemSetAccess") && sym(g.GetProps, "cuMemGetAllocationPropertiesFromHandle") &&
         sym(g.Unmap, "cuMemUnmap") && sym(g.Release, "cuMemRelease") && sym(g.AddrFree, "cuMemAddressFree") &&
         sym(g.CopyDtoD, "cuMemcpyDtoD_v2") && sym(g.CtxSync, "cuCtxSynchronize") &&
         sym(g.CtxGetCurrent, "cuCtxGetCurrent") && sym(g.ErrName, "cuGetErrorName");
  return g.ok;
}

CUmemAllocationProp prop(int dev, int compress) {
  CUmemAllocationProp p;
  memset(&p, 0, sizeof(p));
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = dev;
  p.allocFlags.compressionType = compress ? (unsigned char)CU_MEM_ALLOCATION_COMP_GENERIC : 0;
  return p;
}
}  // namespace

extern "C" {

// Struct layout receipt: out[0] sizeof(CUmemAllocationProp), out[1] offsetof(allocFlags), out[2] CU_MEM_ALLOCATION_COMP_GENERIC,
// out[3] CUDA_ERROR_NOT_SUPPORTED, out[4] CUDA_VERSION (header).
int xp3v2_layout(long long* out) {
  out[0] = (long long)sizeof(CUmemAllocationProp);
  out[1] = (long long)offsetof(CUmemAllocationProp, allocFlags);
  out[2] = (long long)CU_MEM_ALLOCATION_COMP_GENERIC;
  out[3] = (long long)CUDA_ERROR_NOT_SUPPORTED;
  out[4] = (long long)CUDA_VERSION;
  return 0;
}

// Returns 0 when libcuda loaded and a context is current (1000 = no libcuda/symbols, 1001 = no current context). Then
// out[0] = CUresult of the VMM-supported attribute call, out[1] = its value; out[2], out[3] = the same for generic compression;
// out[4..7] = (rc, value) of minimum, (rc, value) of recommended granularity for an ORDINARY allocation;
// out[8..11] = the same with compression requested. Every rc is a raw CUresult (0 = success); values are valid only when rc == 0.
int xp3v2_query(int dev, long long* out) {
  if (!init()) return 1000;
  CUcontext c = nullptr;
  if (g.CtxGetCurrent(&c) != CUDA_SUCCESS || !c) return 1001;
  for (int i = 0; i < 12; ++i) out[i] = -1;
  int v = -1, cmp = -1;
  out[0] = (long long)g.DeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
  out[1] = v;
  out[2] = (long long)g.DeviceGetAttribute(&cmp, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev);
  out[3] = cmp;
  for (int k = 0; k < 2; ++k) {
    CUmemAllocationProp p = prop(dev, k);
    size_t gmin = 0, grec = 0;
    out[4 + 4 * k] = (long long)g.GetGran(&gmin, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    out[5 + 4 * k] = (long long)gmin;
    out[6 + 4 * k] = (long long)g.GetGran(&grec, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    out[7 + 4 * k] = (long long)grec;
  }
  return 0;
}

// Allocate + map + give the device read/write access + read the granted type back.
// stage: 0 ok, 1 granularity, 2 create, 3 reserve, 4 map, 5 access, 6 props. The return value is the CUresult of the FAILING call
// (0 on success). *granted = compressionType read back from the handle (-1 until read). *rollback = OR-free: number of rollback
// calls that themselves failed (0 = clean rollback). On success *rollback = 0.
int xp3v2_alloc(long long size, int compress, int dev, unsigned long long* ptr, unsigned long long* handle, int* granted,
                long long* rounded, long long* gran_used, int* stage, int* rollback_failures) {
  *stage = 0;
  *granted = -1;
  *rollback_failures = 0;
  if (!init()) { *stage = 1; return 1000; }
  CUmemAllocationProp p = prop(dev, compress);
  size_t gran = 0;
  CUresult r = g.GetGran(&gran, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (r) { *stage = 1; return (int)r; }
  if (gran == 0) { *stage = 1; return 1002; }
  *gran_used = (long long)gran;
  const size_t sz = (size_t)((size + (long long)gran - 1) / (long long)gran * (long long)gran);
  *rounded = (long long)sz;
  CUmemGenericAllocationHandle h = 0;
  r = g.Create(&h, sz, &p, 0);
  if (r) { *stage = 2; return (int)r; }
  CUdeviceptr va = 0;
  r = g.Reserve(&va, sz, gran, 0, 0);
  if (r) { *stage = 3; *rollback_failures += g.Release(h) != CUDA_SUCCESS; return (int)r; }
  r = g.Map(va, sz, 0, h, 0);
  if (r) {
    *stage = 4;
    *rollback_failures += g.AddrFree(va, sz) != CUDA_SUCCESS;
    *rollback_failures += g.Release(h) != CUDA_SUCCESS;
    return (int)r;
  }
  CUmemAccessDesc ad;
  memset(&ad, 0, sizeof(ad));
  ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  ad.location.id = dev;
  ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  r = g.SetAccess(va, sz, &ad, 1);
  if (r) {
    *stage = 5;
    *rollback_failures += g.Unmap(va, sz) != CUDA_SUCCESS;
    *rollback_failures += g.AddrFree(va, sz) != CUDA_SUCCESS;
    *rollback_failures += g.Release(h) != CUDA_SUCCESS;
    return (int)r;
  }
  CUmemAllocationProp q;
  memset(&q, 0, sizeof(q));
  r = g.GetProps(&q, h);
  if (r) {
    *stage = 6;
    *rollback_failures += g.Unmap(va, sz) != CUDA_SUCCESS;
    *rollback_failures += g.AddrFree(va, sz) != CUDA_SUCCESS;
    *rollback_failures += g.Release(h) != CUDA_SUCCESS;
    return (int)r;
  }
  *granted = (int)q.allocFlags.compressionType;
  *ptr = (unsigned long long)va;
  *handle = (unsigned long long)h;
  return 0;
}

// Free one allocation: every call is attempted, each CUresult is returned separately in rcs[0..2] = unmap, address-free, release.
// Returns 0 only when all three are 0 (otherwise the first nonzero code).
int xp3v2_free(unsigned long long ptr, unsigned long long handle, long long rounded, int* rcs) {
  rcs[0] = rcs[1] = rcs[2] = 0;
  if (!init()) { rcs[0] = rcs[1] = rcs[2] = 1000; return 1000; }
  rcs[0] = (int)g.Unmap((CUdeviceptr)ptr, (size_t)rounded);
  rcs[1] = (int)g.AddrFree((CUdeviceptr)ptr, (size_t)rounded);
  rcs[2] = (int)g.Release((CUmemGenericAllocationHandle)handle);
  return rcs[0] ? rcs[0] : (rcs[1] ? rcs[1] : rcs[2]);
}

// device-to-device copy through the driver, then a context sync; rcs[0] = copy code, rcs[1] = sync code (the sync is always
// attempted so that a failed copy cannot leave work in flight).
int xp3v2_copy(unsigned long long dst, unsigned long long src, long long bytes, int* rcs) {
  rcs[0] = rcs[1] = 0;
  if (!init()) { rcs[0] = rcs[1] = 1000; return 1000; }
  rcs[0] = (int)g.CopyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)bytes);
  rcs[1] = (int)g.CtxSync();
  return rcs[0] ? rcs[0] : rcs[1];
}

int xp3v2_errname(int code, char* buf, int n) {
  if (!init()) { strncpy(buf, "NO_LIBCUDA", n - 1); buf[n - 1] = 0; return 1; }
  const char* s = nullptr;
  if (g.ErrName((CUresult)code, &s) != CUDA_SUCCESS || !s) s = "UNKNOWN";
  strncpy(buf, s, n - 1);
  buf[n - 1] = 0;
  return 0;
}

}  // extern "C"
