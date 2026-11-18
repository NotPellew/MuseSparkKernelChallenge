"""Instrument B's actual grouped task and producer loops on CPU; check independent expected traces."""
import argparse
import ast
import os
from pathlib import Path
import re
import resource
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import PKG


def one(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


def contracts(grouped, pipe, runner):
    launch = grouped.split("void wgs_grouped_forward",1)[1]
    ops = re.findall(r"(\w+(?:<(?:true|false)>)?)<<<([^>]+)>>>\((.*?)\);", launch, re.S)
    assert [name for name, cfg, args in ops] == ["grouped_gather", "grouped_projection<false>", "grouped_projection<true>"]
    assert all(cfg.split(",")[-1].strip() == "stream" for name, cfg, args in ops)
    assert "const auto stream = at::cuda::getCurrentCUDAStream();" in launch
    assert "p.xA = reinterpret_cast<__nv_bfloat16*>(p.ybuf);" in launch and 'p.ybuf = workspace.data_ptr<float>();' in launch
    assert "p.xB = reinterpret_cast<__nv_bfloat16*>(intermediate.data_ptr<at::BFloat16>());" in launch
    assert "reinterpret_cast<uint4*>(p.xA)" in ops[0][2] and ops[1][2] == ops[2][2] and ops[1][2].startswith("p, map, total, static_cast<int>(sms)")
    assert "wgs_seg<PB, WGS_NT, true>(p, S, ring, unit, k0, k1, -1, seq, pending," in grouped
    assert pipe.index("wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);") < pipe.index("if constexpr (GROUPED) return;")
    assert grouped.count("__syncthreads();") == 2
    body = ast.parse(runner)
    grouped_fn = next(n for n in body.body if getattr(n, "name", "") == "_run_device_grouped")
    calls = [ast.unparse(n.func) for n in ast.walk(grouped_fn) if isinstance(n, ast.Call)]
    for attrib in ("tolist", "item", "cpu", "synchronize"):
        assert not any(n.endswith("." + attrib) for n in calls)
    loop = next(n for n in grouped_fn.body if isinstance(n, ast.For))
    ops = [ast.unparse(n.value.func) for n in loop.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    assert ops == ["fast.ext.wgs_grouped_forward", "finalize.route_norm_pass"]
    assert not any(isinstance(n,ast.Call) and ast.unparse(n.func) == "torch.empty" for n in ast.walk(loop))
    cap = next(n.value.value for n in body.body if isinstance(n, ast.Assign) and
               any(isinstance(t, ast.Name) and t.id == "REGROUP_MAX_ROWS" for t in n.targets))
    max_rows = cap
    assert cap == 24576 and "if leaves <= 64:" in runner
    # 159 is the launcher's largest supported SM count. Include the fragment
    # scratch and the worst supported leaf metadata in the analytic bound.
    assert cap * 4096 * 6 + 159 * 4 * 64 * 256 * 4 + 64 * cap * 4 < 2_000_000_000
    assert "constexpr int GROUPED_RING_SLOTS = 2;" in pipe and "GROUPED ? GROUPED_RING_SLOTS : WGS_NS" in pipe and "GROUPED ? GROUPED_RING_SLOTS : WGS_NX" in pipe
    assert "partials" not in ast.unparse(grouped_fn)
    assert "+ GROUPED_RING_SLOTS * (WEIGHT_SLOT_BYTES + WGS_XS) + FT_T * 256 * sizeof(float)" in launch
    return max_rows


PREFIX = r"""
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
struct Dim { int x = 0; };
Dim gridDim, blockIdx, threadIdx;
constexpr int FT_T=64, HD=8, NT=512, NTL=576, NW=16, WGS_NT=8;
constexpr int GROUPED_RING_SLOTS=2, WGS_NS=3, WGS_NX=3, WGS_PRMT_SCALES=1, BW_F=0, BW_E=3, BX_F=6, BX_E=9;
// Scale byte pitches for the CPU model. Keep unequal gmem/smem weight pitch
// and keep the production relation WGS_XS*16 == FT_T*HD*sizeof(BF16).
constexpr int WGS_STG=20, WEIGHT_SLOT_BYTES=24, WGS_XS=64;
struct Smem { unsigned bars[12],lut[256]; int jC[1],jE[1],jS[1],jrow[1],wgr[4]; };
using bf16 = uint16_t;
struct Params { unsigned char *wAs,*wBs; bf16 *xA,*xB; };
alignas(128) unsigned char smem_raw[4096];
int unit_count, live_tiles, cursor, ordinal, expect_bytes, wait_calls, seen_bar, init_count;
bool down;
Params param;
std::vector<int> visited, oracle_owner;
std::vector<std::vector<int>> labels, stages;

constexpr int MMAX=384;
constexpr int WGS_CA[8]={112,135,140,158,173,185,200,207}, WGS_CB[8]={100,104,115,123,132,144,156,174};
constexpr int WGS_UNIT_COST_A=80, WGS_UNIT_COST_B=70;
using std::min;
int __clz(unsigned v) { return __builtin_clz(v); }
int __ffs(unsigned v) { return __builtin_ffs(v); }
void reference_plan(int sms) {
  // Apply the old wgs_range / wgs_stage_at equations CTA by CTA.
  // A six-job launch and its final short launch get separate schedules.
  int cs=down ? 174 : 207, epi=down ? 70 : 80, cu=16*cs+epi;
  stages.clear(); labels.clear();
  for (int first=0;first<live_tiles;first+=6) {
    int jobs=min(live_tiles-first,6), units=unit_count*jobs, total=units*cu;
    std::vector<int> ends;
    for(int c=0;c<sms;++c) {
      int x=total*c/sms, u=x/cu, rem=x%cu;
      ends.push_back(16*u + std::max(0,min(15,(rem-epi)/cs)));
    }
    ends.push_back(16*units);
    for(int unit=0;unit<units;++unit) {
      std::vector<int> owner(16), start={0}, stage;
      for(int k=0;k<16;++k) {
        owner[k]=static_cast<int>(std::upper_bound(ends.begin(),ends.end(),unit*16+k)-ends.begin())-1;
        if(k && owner[k]!=owner[k-1]) start.push_back(k);
      }
      auto emit=[&](int i) {int end=i+1==static_cast<int>(start.size()) ? 16 : start[i+1];
        for(int k=start[i];k<end;++k) stage.push_back(k);};
      emit(0); if(start.size()>1) emit(start.size()-1);
      for(int i=1;i+1<static_cast<int>(start.size());++i) emit(i);
      assert(stage.size()==16);
      stages.push_back(stage); labels.push_back(owner);
    }
  }
}
long long total_tasks, total_stage_copies;
const int sms_set[] = {1,3,7,127,132,159};
unsigned __float_as_uint(float x) { unsigned u; std::memcpy(&u,&x,4); return u; }
float __int_as_float(int u) { float x; std::memcpy(&x,&u,4); return x; }
void __syncthreads() {}
int smem_u32(const void* p) { return static_cast<const unsigned char*>(p)-smem_raw; }
Smem& shared = *reinterpret_cast<Smem*>(smem_raw);
unsigned char* ring() { return smem_raw + ((sizeof(Smem)+127)/128)*128; }
void mbar_init(unsigned* p, int count) {
  int i=p-shared.bars; assert(i==init_count++ && count==((i/3)%2 ? NW : 1));
}
void mbar_wait(unsigned* p, unsigned parity) {
  const bool weight=threadIdx.x==NT;
  int i=cursor;
  assert(i>=2 && p==shared.bars + (weight?BW_E:BX_E) + i%2 && parity==unsigned(((i/2)&1)^1));
  ++wait_calls;
}
void tx(int bar,int bytes) { seen_bar=bar; expect_bytes=bytes; }
void cp(int dst,const unsigned char* src,int bytes,int bar) {
  bool weight=threadIdx.x==NT;
  int i=cursor++, task=blockIdx.x + (i/16)*gridDim.x;
  int tile=task/unit_count, unit=task%unit_count;
  assert(task < live_tiles*unit_count);
  const int expert=oracle_owner.at(tile), st=stages[task][i%16], slot=i%2;
  assert(bar==seen_bar && bar==smem_u32(shared.bars + (weight?BW_F:BX_F) + slot));
  assert(bytes==expect_bytes && bytes==(weight?WGS_STG:WGS_XS));
  assert(dst==smem_u32(ring() + (weight?0:2*WEIGHT_SLOT_BYTES) + slot*(weight?WEIGHT_SLOT_BYTES:WGS_XS)));
  const unsigned char* bank = down ? param.wBs : param.wAs;
  const auto* activation = reinterpret_cast<unsigned char*>(down ? param.xB : param.xA);
  assert(src==(weight ? bank+((expert*unit_count+unit)*16+st)*WGS_STG : activation+(tile*16+st)*WGS_XS));
  assert(wait_calls==std::max(0,cursor-2));
  ++total_stage_copies;
}
struct WgsPend {};
template<bool PB,int NTT,bool GROUPED>
void wgs_seg(const Params&,Smem& s,unsigned char*,int unit,int k0,int k1,int split,int& seq,
             WgsPend&,float* partial,bool first,bool final) {
  int task=blockIdx.x + ordinal*gridDim.x, tile=task/unit_count;
  assert(PB==down && NTT==8 && GROUPED && split==-1 && k0>=0 && k1<=16 && k0<k1);
  assert(first==(seq%16==0));
  if(first) {
    assert(unit==task%unit_count && s.jC[0]==64 && s.jrow[0]==tile*64 && s.jS[0]==tile*64);
    assert(s.jE[0]==oracle_owner.at(tile) && ++visited.at(task)==1);
    assert(partial==reinterpret_cast<float*>(ring()+2*(WEIGHT_SLOT_BYTES+WGS_XS)));
    ++total_tasks;
  }
  for(int k=k0;k<k1;++k,++seq) assert(stages[task][seq%16]==k);
  assert(final==(seq%16==0));
  if(final) ++ordinal;
}
"""


def loop_on_host(text):
    helpers = text[text.index("__device__ __forceinline__ int grouped_stage_owner"):text.index("template <bool PB>")]
    helpers = helpers.replace("__device__ __forceinline__", "inline")
    body = text.split("template <bool PB>\n__global__ void __launch_bounds__(NTL, 1) grouped_projection", 1)[1].split("}  // namespace muse_wgs",1)[0]
    # Run the warp ballot on CPU for each simulated producer/consumer. The
    # mask is made from the actual grouped helper, and then checked against
    # the independent A partition above for each of the 16 stages.
    begin = body.index("    if (tid < 32)")
    end = body.index("    if (tid == 0)", begin)
    # First inner if is a single statement on the ballot mask; replace the
    # entire outer branch, preserving the second if that initializes S.jE.
    end = body.index("    if (tid == 0) {", end)
    ballot = body[begin:end]
    assert "tid < 16 && (tid == 0 || owner != prev)" in ballot and "__shfl_up_sync(0xffffffffu, owner, 1)" in ballot
    body = body[:begin] + '''    unsigned m = 0; int prev=-1;
    for(int k=0;k<16;++k) {
      int id=grouped_stage_owner(tiles,tile,unit,units,sms,k);
      assert(id==labels[task][k]);
      if(id!=prev) m|=1u<<k;
      prev=id;
    }
    S.wgr[0]=m;
''' + body[end:]
    body = one(body, 'asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");', '')
    body = one(body, 'asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");', 'tx(bar, bytes);')
    begin = body.index('asm volatile("cp.async.bulk.shared::cluster.global')
    end = body.index(': "memory");', begin) + len(': "memory");')
    old = body[begin:end]
    assert '"r"(smem_u32(base + slot * pitch)), "l"(src + k * bytes), "r"(bytes), "r"(bar)' in old
    body = body[:begin] + "cp(smem_u32(base + slot * pitch), src + k * bytes, bytes, bar);" + body[end:]
    return PREFIX + helpers + "\ntemplate<bool PB> void projection" + body + SUFFIX


SUFFIX = r"""
template<bool PB>
void test(int tiles,int sms) {
  live_tiles=tiles; down=PB; unit_count=down?16:32; gridDim.x=sms*4;
  oracle_owner.resize(tiles);
  for(int t=0;t<tiles;++t) oracle_owner[t]=(t*7+t/3)%32;
  visited.assign(tiles*unit_count,0); reference_plan(sms);

  for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) {
    int tasks=blockIdx.x>=tiles*unit_count?0:1+(tiles*unit_count-1-blockIdx.x)/gridDim.x;
    for(int tid : {0, NT, NT+32}) {
      threadIdx.x=tid; cursor=ordinal=wait_calls=init_count=0;
      projection<PB>(param,oracle_owner.data(),&tiles,sms);
      if(tid==0) { assert(ordinal==tasks && init_count==(tasks?12:0)); }
      else { assert(cursor==tasks*16); }
    }
  }
  assert(std::all_of(visited.begin(),visited.end(),[](int n) {return n==1;}));
}
int main() {
  std::vector<unsigned char> wa(32*32*16*WGS_STG), wb(32*16*16*WGS_STG);
  std::vector<bf16> xa(544*64*HD), xb(544*64*HD);
  param={wa.data(),wb.data(),xa.data(),xb.data()};
  for(int tiles:{0,1,2,3,4,5,6,7,16,17,47,384}) for(int sms:sms_set) {test<false>(tiles,sms);test<true>(tiles,sms);}
  std::printf("PERSISTENT_CPU %lld unique tiles x column units, %lld stage copies\n",total_tasks,total_stage_copies);
}
"""


def version(tree, changes=()):
    csrc = tree / PKG / "csrc"
    group = (csrc / "wgs_grouped.cu").read_text()
    for before, after in changes:
        group = one(group, before, after)
    pipeline = (csrc / "wgs_pipeline.cuh").read_text()
    # Cross-check the real wgs_seg consumer's ring indexing and release
    # protocol, including the last wait before a CTA starts a new tile.
    segment = pipeline.split("void wgs_seg(",1)[1].split("void wgs_phase(",1)[0]
    for expr in ("ws = seq % weight_slots, xs = seq % x_slots", "++seq;", "stage(std::true_type{});",
                 "for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});",
                 "mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / weight_slots) & 1u);",
                 "mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / x_slots) & 1u);",
                 "mbar_arrive1(S.bars + BW_E + ws)", "mbar_arrive1(S.bars + BX_E + prev)",
                 "wg_wait<0>();", "if constexpr (GROUPED) return;"):
        assert expr in segment, expr
    return group, pipeline, (tree / PKG / "runner.py").read_text()


def execute(tree):
    scratch = Path(os.environ["DEV_JOB_SCRATCH"])
    work = scratch / "test_b_persistent"
    work.mkdir(exist_ok=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for label, changes in [
        ("unmodified", []),
        ("omitted_task", [("task += gridDim.x", "task += gridDim.x + 1")]),
        ("lost_phase_between_tasks", [("const int tile = task / units", "seq = 0; const int tile = task / units")]),
        ("wrong_empty_phase", [("((seq / GROUPED_RING_SLOTS) & 1u) ^ 1u", "((seq / GROUPED_RING_SLOTS) & 1u)")]),
        ("wrong_row_base", [("S.jS[0] = S.jrow[0] = tile * FT_T;", "S.jS[0] = S.jrow[0] = tile * FT_T + 1;")]),
        ("overlap_shared_partial", [("ring + GROUPED_RING_SLOTS * (WEIGHT_SLOT_BYTES + WGS_XS)","ring + GROUPED_RING_SLOTS * WEIGHT_SLOT_BYTES")]),
        ("wrong_final_launch", [("min(packet_tiles, tiles - first)", "packet_tiles")]),
        ("incorrect_middle_order", [("return __ffs(remaining) - 1;", "return 31 - __clz(remaining);")]),
        ("early_alias_write", [("grouped_projection<false><<<sms * 4", "grouped_projection<true><<<sms * 4")]),
    ]:
        group, pipe, runner = version(tree, changes)
        try:
            rows = contracts(group, pipe, runner)
        except AssertionError:
            assert label == "early_alias_write"
            print("CAUGHT", label)
            continue
        src, exe = work / (label + ".cpp"), work / label
        src.write_text(loop_on_host(group))
        subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wno-unknown-pragmas", str(src), "-o", str(exe)], check=True)
        cmd = subprocess.run([str(exe)], cwd=work, text=True, capture_output=True)
        if label == "unmodified":
            assert cmd.returncode == 0, cmd.stderr
            print(cmd.stdout.strip(), "worst stripe rows", rows, "bytes in the two aliased phase buffers", rows * 4096 * 6)
        else:
            assert cmd.returncode != 0 and "Assertion" in cmd.stderr, (label, cmd)
            print("CAUGHT", label)
    print("B_PERSISTENT_PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    execute(ap.parse_args().tree)
