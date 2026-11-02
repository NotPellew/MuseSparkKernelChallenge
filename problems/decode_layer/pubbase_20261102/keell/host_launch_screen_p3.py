"""CPU mock of the verbatim WGS launch tail: gate/attribute control flow only."""
import pathlib, subprocess, json, hashlib, os
root=pathlib.Path(__file__).resolve().parent
p=root/'cand_keell_p3.py';s=p.read_text()
a=s.index('  const size_t sm = okc_smem_bytes();',s.index('void okc_run('));b=s.index('\n}\n',a)
tail=s[a:b]
preamble=r'''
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
'''
post=r'''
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
'''
src=root/'p3_local_tmp'/'host_launch_mock.cpp'; exe=src.with_suffix('')
src.write_text(preamble+tail+post)
avail=int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
assert avail>=10485760 and os.environ['MAX_JOBS']=='1'
subprocess.run(['g++','-std=c++17','-O0',str(src),'-o',str(exe)],check=True,capture_output=True)
rows=[]
for pdl in (0,1):
 for big in (0,1):
  for scenario,grid in [(0,1),(0,8 if big else 4),(0,0),(0,-1),(0,9 if big else 5)]+[(sc,1) for sc in range(1,14)]:
   r=subprocess.run([str(exe),str(scenario),str(pdl),str(big),str(grid)],capture_output=True,text=True)
   assert r.returncode==0,(scenario,pdl,big,grid,r.returncode,r.stderr)
   rows.append(dict(scenario=scenario,pdl=pdl,big=big,grid=grid,passed=True))
out=dict(verdict='PASS',candidate_md5=hashlib.md5(p.read_bytes()).hexdigest(),host_gpp_invocations=1,nvcc_invocations=0,gpu_launches=0,memavailable_kb=avail,scope='verbatim WGS host tail with CPU CUDA mocks; no CUDA runtime acceptance proof',cases=rows)
(root/'P3_HOST_LAUNCH_SCREEN.json').write_text(json.dumps(out,indent=2)+'\n')
print('WGS host-tail mock PASS:',len(rows),'cases')
