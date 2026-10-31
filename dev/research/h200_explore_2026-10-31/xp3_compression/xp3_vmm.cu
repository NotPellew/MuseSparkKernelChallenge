// XP3: CUDA virtual-memory-management allocation helper, ordinary vs compressible (CU_MEM_ALLOCATION_COMP_GENERIC).
// Pure driver API through dlopen("libcuda.so.1") (no -lcuda needed). The ONLY difference between the two kinds of
// allocation is allocFlags.compressionType in cuMemCreate; granularity, VA reservation, mapping and access are identical.
// The GRANTED compression type is read back from the handle (cuMemGetAllocationPropertiesFromHandle): a request that the
// driver did not honour is reported as granted = 0, never assumed.
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>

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

// out[0] VMM supported, out[1] generic-compression supported, out[2..3] min/recommended granularity (ordinary),
// out[4..5] min/recommended granularity with compression requested (negative = CUresult of the failed query)
int xp3_query(int dev, long long* out) {
  if (!init()) return 1000;
  CUcontext c = nullptr;
  if (g.CtxGetCurrent(&c) != CUDA_SUCCESS || !c) return 1001;
  int v = -1, cmp = -1;
  CUresult r1 = g.DeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
  CUresult r2 = g.DeviceGetAttribute(&cmp, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev);
  out[0] = r1 ? -(long long)r1 : v;
  out[1] = r2 ? -(long long)r2 : cmp;
  for (int k = 0; k < 2; ++k) {
    CUmemAllocationProp p = prop(dev, k);
    size_t gmin = 0, grec = 0;
    CUresult a = g.GetGran(&gmin, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    CUresult b = g.GetGran(&grec, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    out[2 + 2 * k] = a ? -(long long)a : (long long)gmin;
    out[3 + 2 * k] = b ? -(long long)b : (long long)grec;
  }
  return 0;
}

// Allocate + map + give the device read/write access. stage: 0 ok, 1 granularity, 2 create, 3 reserve, 4 map, 5 access, 6 props.
// *granted = the compressionType read back from the handle (0 = ordinary).
int xp3_alloc(long long size, int compress, int dev, unsigned long long* ptr, unsigned long long* handle, int* granted,
              long long* rounded, int* stage) {
  *stage = 0;
  if (!init()) { *stage = 1; return 1000; }
  CUmemAllocationProp p = prop(dev, compress);
  size_t gran = 0;
  CUresult r = g.GetGran(&gran, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (r) { *stage = 1; return (int)r; }
  const size_t sz = (size_t)((size + (long long)gran - 1) / (long long)gran * (long long)gran);
  *rounded = (long long)sz;
  CUmemGenericAllocationHandle h = 0;
  r = g.Create(&h, sz, &p, 0);
  if (r) { *stage = 2; return (int)r; }
  CUdeviceptr va = 0;
  r = g.Reserve(&va, sz, gran, 0, 0);
  if (r) { *stage = 3; g.Release(h); return (int)r; }
  r = g.Map(va, sz, 0, h, 0);
  if (r) { *stage = 4; g.AddrFree(va, sz); g.Release(h); return (int)r; }
  CUmemAccessDesc ad;
  memset(&ad, 0, sizeof(ad));
  ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  ad.location.id = dev;
  ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  r = g.SetAccess(va, sz, &ad, 1);
  if (r) { *stage = 5; g.Unmap(va, sz); g.AddrFree(va, sz); g.Release(h); return (int)r; }
  CUmemAllocationProp q;
  memset(&q, 0, sizeof(q));
  r = g.GetProps(&q, h);
  if (r) { *stage = 6; g.Unmap(va, sz); g.AddrFree(va, sz); g.Release(h); return (int)r; }
  *granted = (int)q.allocFlags.compressionType;
  *ptr = (unsigned long long)va;
  *handle = (unsigned long long)h;
  return 0;
}

int xp3_free(unsigned long long ptr, unsigned long long handle, long long rounded) {
  if (!init()) return 1000;
  int rc = 0;
  rc |= (int)g.Unmap((CUdeviceptr)ptr, (size_t)rounded);
  rc |= (int)g.AddrFree((CUdeviceptr)ptr, (size_t)rounded);
  rc |= (int)g.Release((CUmemGenericAllocationHandle)handle);
  return rc;
}

// device-to-device copy through the driver (copy engine), then a context sync
int xp3_copy(unsigned long long dst, unsigned long long src, long long bytes) {
  if (!init()) return 1000;
  CUresult r = g.CopyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, (size_t)bytes);
  if (r) return (int)r;
  return (int)g.CtxSync();
}

int xp3_errname(int code, char* buf, int n) {
  if (!init()) { strncpy(buf, "NO_LIBCUDA", n); return 1; }
  const char* s = nullptr;
  if (g.ErrName((CUresult)code, &s) != CUDA_SUCCESS || !s) s = "UNKNOWN";
  strncpy(buf, s, n - 1);
  buf[n - 1] = 0;
  return 0;
}

}  // extern "C"
