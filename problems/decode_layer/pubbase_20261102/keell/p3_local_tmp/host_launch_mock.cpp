
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#define TORCH_CHECK(c, ...) do {if (!(c)) throw std::runtime_error("gate");} while(0)
using cudaError_t=int;
constexpr int cudaSuccess=0, cudaFuncAttributeMaxDynamicSharedMemorySize=1;
constexpr int cudaDevAttrMultiProcessorCount=2, cudaDevAttrCooperativeLaunch=3;
constexpr int cudaLaunchAttributeProgrammaticStreamSerialization=6, cudaLaunchAttributeCooperative=2;
constexpr int OKC_BIGM=64;
struct dim3{unsigned x=1,y=1,z=1;dim3(unsigned v=1):x(v){}};
struct cudaLaunchAttribute {int id; union {int programmaticStreamSerializationAllowed;int cooperative;} val;};
struct cudaLaunchConfig_t {dim3 gridDim,blockDim;size_t dynamicSmemBytes;void* stream;cudaLaunchAttribute* attrs;int numAttrs;};
namespace okc {constexpr int NTL=576;struct Params{int M;};template<bool B>void moe_fused(Params){} }
namespace at {namespace cuda {void* getCurrentCUDAStream(){return (void*)1;}}}
struct Tensor {int get_device(){return 0;}};
int scenario=0, g_okc_pdl=0, launches=0;bool selected_big=false;
size_t okc_smem_bytes(){return 220000;}
const char* cudaGetErrorString(int){return "mock";}
cudaError_t cudaFuncSetAttribute(void(*fn)(okc::Params), int a, int sm){
 if(a!=cudaFuncAttributeMaxDynamicSharedMemorySize||sm!=220000)throw std::logic_error("smem");
 return (scenario==1 && fn==okc::moe_fused<false>) || (scenario==2 && fn==okc::moe_fused<true>);}
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* o,void(*fn)(okc::Params),int nt,size_t sm){
 if(nt!=576||sm!=220000)throw std::logic_error("actual resource inputs");
 bool big=fn==okc::moe_fused<true>;*o=big?2:1;
 if((scenario==5&&!big)||(scenario==6&&big))*o=0;
 return (scenario==3&&!big)||(scenario==4&&big);}
cudaError_t cudaGetDevice(int* d){*d=scenario==7?1:0;return scenario==8;}
cudaError_t cudaDeviceGetAttribute(int* v,int attr,int dev){
 if(dev!=0)throw std::logic_error("device");
 *v=attr==cudaDevAttrMultiProcessorCount?(scenario==10?0:4):(scenario==12?0:1);
 return (scenario==9&&attr==cudaDevAttrMultiProcessorCount)||(scenario==11&&attr==cudaDevAttrCooperativeLaunch);}
cudaError_t cudaLaunchKernelEx(cudaLaunchConfig_t* cfg,void(*fn)(okc::Params),okc::Params p){
 ++launches;selected_big=fn==okc::moe_fused<true>;
 if(cfg->blockDim.x!=576||cfg->dynamicSmemBytes!=220000||cfg->stream!=(void*)1)throw std::logic_error("launch config");
 int coop=0,pdl=0;
 for(int i=0;i<cfg->numAttrs;++i){
  if(cfg->attrs[i].id==cudaLaunchAttributeCooperative)coop+=cfg->attrs[i].val.cooperative;
  else if(cfg->attrs[i].id==cudaLaunchAttributeProgrammaticStreamSerialization)pdl+=cfg->attrs[i].val.programmaticStreamSerializationAllowed;
  else throw std::logic_error("attribute");}
 if(coop!=1||pdl!=g_okc_pdl||cfg->numAttrs!=1+g_okc_pdl)throw std::logic_error("cooperative + PDL");
 return scenario==13;
}
void run(okc::Params p,Tensor x,int64_t grid){
  const size_t sm = okc_smem_bytes();
  const cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  const cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "WGS smem attribute failed: ",
              cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
  int occ0 = 0, occ1 = 0, dev = -1, nsm = 0, coop = 0;
  const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, okc::moe_fused<false>, okc::NTL, sm);
  const cudaError_t o1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, okc::moe_fused<true>, okc::NTL, sm);
  TORCH_CHECK(o0 == cudaSuccess && o1 == cudaSuccess && occ0 >= 1 && occ1 >= 1,
              "WGS requires resident CTAs with actual block size and dynamic smem");
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess && dev == x.get_device(), "WGS device mismatch");
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && nsm > 0,
              "WGS SM count query failed");
  TORCH_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop,
              "WGS requires cooperative-launch support");
  const int occ = p.M >= OKC_BIGM ? occ1 : occ0;
  TORCH_CHECK(grid > 0 && grid <= (int64_t)nsm * occ, "WGS grid exceeds cooperative residency: ", grid,
              " > ", (int64_t)nsm * occ);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(okc::NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2] = {};
  int na = 0;
  if (g_okc_pdl) {
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  attrs[na].id = cudaLaunchAttributeCooperative;
  attrs[na++].val.cooperative = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  const cudaError_t err = p.M >= OKC_BIGM ? cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p)
                                         : cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
  TORCH_CHECK(err == cudaSuccess, "WGS cooperative launch failed: ", cudaGetErrorString(err));
}
int main(int argc,char**argv){
 scenario=std::atoi(argv[1]);g_okc_pdl=std::atoi(argv[2]);bool big=std::atoi(argv[3]);
 int64_t grid=std::atoll(argv[4]);bool rejected=false;
 try{run(okc::Params{big?64:63},Tensor{},grid);}catch(const std::runtime_error&){rejected=true;}
 bool want_reject=scenario!=0||grid<=0||grid>(big?8:4);
 if(rejected!=want_reject)return 1;
 if(!want_reject && (launches!=1 || selected_big!=big))return 2;
 if(want_reject && scenario!=13 && launches!=0)return 3;
 std::cout<<"PASS\n";
}
