#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
from pathlib import Path

FENCES = {
    "fence_read": (
        'asm volatile("fence.proxy.async.shared::cta;" ::: "memory");',
        'asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory");',
        'asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb) : "memory");',
    ),
    "fence_alias_release": (
        'asm volatile("fence.proxy.alias;" ::: "memory");',
        'asm volatile("fence.proxy.alias.release.sys;" ::: "memory");',
        '',
    ),
    "fence_alias_acquire": (
        'asm volatile("fence.proxy.alias;" ::: "memory");',
        'asm volatile("fence.proxy.alias.acquire.sys;" ::: "memory");',
        '',
    ),
}

LD_PROXY = '''
asm volatile("ld.global.b32 %0, [%1];" : "=r"(u) : "l"(p + threadIdx.x) : "memory");
''', '''
asm volatile("ld.global.b32.proxy::readonly %0, [%1];" : "=r"(u) : "l"(p + threadIdx.x) : "memory");
'''

BULK_OLD = 'cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes'
BULK_NEW = 'cp.async.bulk.relaxed.cta.shared::cta.global.mbarrier::complete_tx::bytes.b128'
REDUCE_OLD = 'cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32'
REDUCE_NEW = 'cp.reduce.async.bulk.relaxed.cta.global.shared::cta.bulk_group.add.f32'

WAIT_OLD = 'mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;'
WAIT_PRIMARY = 'mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 done, [%0], %1;'
WAIT_CONDITIONAL = 'mbarrier.try_wait.parity.phase_type::conditional.acquire.cta.shared::cta.b64 done, [%0], %1;'


def wait_body(inst):
    return '''{
  unsigned phase = it & 1;
  asm volatile("{ .reg .pred done; W: ''' + inst + ''' @!done bra W; }" :: "r"(mb), "r"(phase) : "memory");
}'''


def arithmetic(op, packed=False):
    if packed:
        if op == "fma":
            old = '''a = fmaf(a, b, 1.0001f); b = fmaf(b, a, 0.9999f);'''
            ins = f'{op}.f32x2 %0, %1, %2, %3;'
            args = '"=l"(z) : "l"(x), "l"(y), "l"(q)'
        else:
            old = f'a = a {op} b; b = b {op} a;'.replace('add', '+').replace('sub', '-').replace('mul', '*')
            ins = f'{op}.f32x2 %0, %1, %2;'
            args = '"=l"(z) : "l"(x), "l"(y)'
        new = f'''unsigned long long x = ((unsigned long long)__float_as_uint(b) << 32) | __float_as_uint(a);
unsigned long long y = ((unsigned long long)__float_as_uint(a) << 32) | __float_as_uint(b);
unsigned long long q = p[threadIdx.x];
unsigned long long z;
asm volatile("{ins}" : {args});
a += __uint_as_float((unsigned)z) + __uint_as_float((unsigned)(z >> 32));'''
        return old, new
    ins = f'{op}.bf16x2 %0, %1, %2;' if op != 'fma' else 'fma.rn.bf16x2 %0, %1, %2, %3;'
    if op == 'fma':
        old = new = f'''unsigned v = u ^ (unsigned)it, w;
asm volatile("{ins}" : "=r"(w) : "r"(u), "r"(v), "r"(u)); u = w;'''
    else:
        old = new = f'''unsigned v = u ^ (unsigned)it, w;
asm volatile("{ins}" : "=r"(w) : "r"(u), "r"(v)); u = w;'''
    return old, new


probes = {}
for name, (old_fence, new_fence, arrive) in FENCES.items():
    probes[name] = {
        "old": f'a += s[(threadIdx.x + it) & 127]; {old_fence} {arrive}',
        "new": f'a += s[(threadIdx.x + it) & 127]; {new_fence} {arrive}',
    }
probes["fence_read_none"] = {
    "old": 'a += s[(threadIdx.x + it) & 127]; asm volatile("" ::: "memory"); asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb) : "memory");',
    "new": probes["fence_read"]["new"],
}
for sem in ("release", "acquire"):
    for old_name, old_inst in (("membar", "membar.sys;"), ("fence", f"fence.{sem}.sys;")):
        probes[f"fence_alias_{sem}_{old_name}"] = {
            "old": f'a += s[(threadIdx.x + it) & 127]; asm volatile("{old_inst}" ::: "memory");',
            "new": probes[f"fence_alias_{sem}"]["new"],
        }
probes["ld_proxy"] = {"old": LD_PROXY[0], "new": LD_PROXY[1]}
for op in ("ld", "st"):
    if op == "ld":
        old_inst = 'ld.local.b32 %0, [%1];'
        new_inst = 'ld.volatile.local.b32 %0, [%1];'
        asm = lambda inst: f'''unsigned loc[4]; loc[it & 3] = u;
unsigned la = (unsigned)__cvta_generic_to_local(&loc[it & 3]);
asm volatile("{inst}" : "=r"(u) : "r"(la) : "memory");'''
    else:
        old_inst = 'st.local.b32 [%0], %1;'
        new_inst = 'st.volatile.local.b32 [%0], %1;'
        asm = lambda inst: f'''unsigned loc[4];
unsigned la = (unsigned)__cvta_generic_to_local(&loc[it & 3]);
asm volatile("{inst}" :: "r"(la), "r"(u) : "memory");'''
    probes[f"{op}_local_volatile"] = {"old": asm(old_inst), "new": asm(new_inst)}
probes["bulk_sem"] = {
    "old": f'''if (threadIdx.x == 0) {{
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" :: "r"(mb) : "memory");
 asm volatile("{BULK_OLD} [%0], [%1], 512, [%2];" :: "r"(sp), "l"(g + it * 128), "r"(mb) : "memory");
}}''',
    "new": f'''if (threadIdx.x == 0) {{
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" :: "r"(mb) : "memory");
 asm volatile("{BULK_NEW} [%0], [%1], 512, [%2];" :: "r"(sp), "l"(g + it * 128), "r"(mb) : "memory");
}}''',
}
probes["bulk_ignore_oob"] = {
    "old": probes["bulk_sem"]["old"],
    "new": '''if (threadIdx.x == 0) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" :: "r"(mb) : "memory");
 asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [%0], [%1], 512, 0, 0, [%2];" :: "r"(sp), "l"(g + it * 128), "r"(mb) : "memory");
}''',
}
probes["bulk_multicast32"] = {
    "old": probes["bulk_sem"]["old"],
    "new": '''if (threadIdx.x == 0) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster::32b [%0], [%1], 512, [%2], 1;" :: "r"(sp), "l"(g + it * 128), "r"(mb) : "memory");
}''',
}
probes["bulk_report"] = {
    "old": probes["bulk_sem"]["old"],
    "new": '''if (threadIdx.x == 0) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8000 [%0], [%1], 512, [%2];" :: "r"(sp), "l"(g + it * 128), "r"(mb) : "memory");
}''',
}
for name, old, new in [
    ("reduce_sem", REDUCE_OLD, REDUCE_NEW),
    ("reduce_noftz", REDUCE_OLD, REDUCE_OLD.replace('.add.f32', '.add.noftz.f32')),
]:
    probes[name] = {
        "old": f'asm volatile("{old} [%0], [%1], 512;" :: "l"(o), "r"(sp) : "memory");',
        "new": f'asm volatile("{new} [%0], [%1], 512;" :: "l"(o), "r"(sp) : "memory");',
    }
probes["red_noftz"] = {
    "old": 'asm volatile("red.global.add.f32 [%0], %1;" :: "l"(o + threadIdx.x), "f"(a) : "memory");',
    "new": 'asm volatile("red.global.add.noftz.f32 [%0], %1;" :: "l"(o + threadIdx.x), "f"(a) : "memory");',
}
probes["bulk_prefetch_evict"] = {
    "old": '''unsigned long long policy = 0x10F0000000000000ULL;
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], 512, %1;" :: "l"(g + it * 128), "l"(policy) : "memory");''',
    "new": 'asm volatile("cp.async.bulk.prefetch.L2.global.L2::evict_last [%0], 512;" :: "l"(g + it * 128) : "memory");',
}
probes["prefetch_32b"] = {
    "old": 'asm volatile("prefetch.global.L1 [%0];" :: "l"(g + ((threadIdx.x + it) & 127)) : "memory");',
    "new": 'asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(g + ((threadIdx.x + it) & 127)) : "memory");',
}
probes["mbar_primary"] = {"old": wait_body(WAIT_OLD), "new": wait_body(WAIT_PRIMARY)}
probes["mbar_conditional"] = {"old": wait_body(WAIT_OLD), "new": wait_body(WAIT_CONDITIONAL)}
report_new = wait_body(WAIT_OLD).replace(
    '.reg .pred done;', '.reg .pred done; .reg .pred report; .reg .b8 rv; .reg .b32 rv32;'
).replace(
    'mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;',
    'mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 done|report, rv, [%0], %1;'
).replace('@!done bra W;', '@!done bra W; cvt.u32.u8 rv32, rv; selp.b32 %2, 1, 0, report; add.u32 %2, %2, rv32;').replace(
    ':: "r"(mb), "r"(phase) : "memory");', ': "=r"(u) : "r"(mb), "r"(phase) : "memory");'
)
probes["mbar_report"] = {"old": wait_body(WAIT_OLD), "new": report_new}
probes["mbar_report_v0_codegen"] = {"old": wait_body(WAIT_OLD) + '\nu = 0;', "new": report_new}
probes["mbar_layout_v0"] = {
    "init_old": 'asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mb) : "memory");',
    "init_new": 'asm volatile("mbarrier.init.layout::v0.shared::cta.b64 [%0], 128;" :: "r"(mb) : "memory");',
    "old": wait_body(WAIT_OLD), "new": wait_body(WAIT_OLD),
}
probes["mbar_check_layout"] = {
    "old": wait_body(WAIT_OLD),
    "new": wait_body(WAIT_OLD) + '''
asm volatile("{ .reg .pred q; mbarrier.check_layout.layout::v1.shared::cta.b64 q, [%0]; selp.b32 %1, 1, 0, q; }" : "=r"(u) : "r"(mb) : "memory");''',
}
probes["st_async_b128"] = {
    "old": '''if (threadIdx.x == 0) {
 asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %1, %1, %1}, [%2];" :: "r"(sp), "r"(u), "r"(mb) : "memory");
}''',
    "new": '''if (threadIdx.x == 0) {
 asm volatile("{ .reg .b128 v; mov.b128 v, {%1, %1, %1, %1}; st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128 [%0], v, [%2]; }" :: "r"(sp), "r"(u), "r"(mb) : "memory");
}''',
}
probes["cvt_bf16_e4m3"] = {
    "old": '''asm volatile("{ .reg .b16 lo, hi, d; .reg .f32 f0, f1; mov.b32 {lo, hi}, %1; cvt.f32.bf16 f0, lo; cvt.f32.bf16 f1, hi; cvt.rn.satfinite.e4m3x2.f32 d, f1, f0; cvt.u32.u16 %0, d; }" : "=r"(u) : "r"(u));''',
    "new": '''asm volatile("{ .reg .b16 d; cvt.rn.satfinite.e4m3x2.bf16x2 d, %1; cvt.u32.u16 %0, d; }" : "=r"(u) : "r"(u));''',
}
probes["cvt_e4m3_bf16"] = {
    "old": '''asm volatile("{ .reg .b16 lo, hi, src; .reg .b32 tmp; .reg .f32 f0, f1; cvt.u16.u32 src, %1; cvt.rn.f16x2.e4m3x2 tmp, src; mov.b32 {lo, hi}, tmp; cvt.f32.f16 f0, lo; cvt.f32.f16 f1, hi; cvt.rn.bf16x2.f32 %0, f1, f0; }" : "=r"(u) : "r"(u));''',
    "new": '''asm volatile("{ .reg .b16 src; cvt.u16.u32 src, %1; cvt.rn.bf16x2.e4m3x2 %0, src; }" : "=r"(u) : "r"(u));''',
}
probes["cvt_bf16_e2m1"] = {
    "old": 'asm volatile("" ::: "memory");',
    "new": '''asm volatile("{ .reg .b8 d; cvt.rn.satfinite.e2m1x2.bf16x2 d, %1; cvt.u32.u8 %0, d; }" : "=r"(u) : "r"(u));''',
}
probes["cvt_bf16_e4m3_rz"] = {
    "old": probes["cvt_bf16_e4m3"]["old"],
    "new": '''asm volatile("{ .reg .b16 d; cvt.rz.satfinite.e4m3x2.bf16x2 d, %1; cvt.u32.u16 %0, d; }" : "=r"(u) : "r"(u));''',
}
for typ in ("f32x2", "bf16x2"):
    for op in ("add", "mul", "fma"):
        old, new = arithmetic(op, typ == "f32x2")
        probes[f"arith_{typ}_{op}"] = {"old": old, "new": new}

TEMPLATE = r'''#ifndef NEW
#define NEW 0
#endif
__global__ void __launch_bounds__(128) k(const float* __restrict__ g, float* __restrict__ o,
                                        const unsigned long long* __restrict__ p, int iters) {
  __shared__ __align__(128) float s[128];
  __shared__ __align__(8) unsigned long long barrier;
  unsigned mb = (unsigned)__cvta_generic_to_shared(&barrier);
  unsigned sp = (unsigned)__cvta_generic_to_shared(&s[0]);
  unsigned u = (unsigned)p[threadIdx.x];
  float a = g[threadIdx.x], b = g[threadIdx.x + 128];
  if (threadIdx.x == 0) { INIT }
  __syncthreads();
  for (int it = 0; it < iters; ++it) {
    s[threadIdx.x] = a;
    __syncthreads();
    a += s[(threadIdx.x + 1) & 127];
    BODY
    __syncthreads();
  }
  o[threadIdx.x] = a + b * 0.0f + (float)u;
}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nvcc', default='nvcc')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nvcc = Path(args.nvcc) if args.nvcc == 'nvcc' else Path(args.nvcc).resolve()
    cuobjdump = nvcc.parent / 'cuobjdump'
    version = subprocess.run([str(nvcc), '--version'], text=True, capture_output=True).stdout
    (out / 'nvcc_version.txt').write_text(version)
    selected = set(filter(None, args.only.split(',')))
    manifest = []
    for name, spec in probes.items():
        if selected and name not in selected:
            continue
        init = spec.get('init_old', 'asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mb) : "memory");')
        src = out / f'{name}.cu'
        src.write_text(TEMPLATE.replace('INIT', init).replace('BODY', spec['old']))
        for kind in ('old', 'new'):
            if kind == 'new':
                init = spec.get('init_new', init)
                src.write_text(TEMPLATE.replace('INIT', init).replace('BODY', spec['new']))
            cubin = out / f'{name}.{kind}.cubin'
            err = out / f'{name}.{kind}.error.txt'
            cmd = [str(nvcc), '-arch=sm_90a', '-std=c++17', '-O3', f'-DNEW={int(kind == "new")}', '-cubin', '-o', str(cubin), str(src)]
            cp = subprocess.run(cmd, text=True, capture_output=True, timeout=90)
            err.write_text(cp.stderr)
            record = {'name': name, 'kind': kind, 'rc': cp.returncode, 'command': cmd}
            if cp.returncode == 0:
                sass = subprocess.run([str(cuobjdump), '-sass', str(cubin)], text=True, capture_output=True, check=True).stdout
                (out / f'{name}.{kind}.sass.txt').write_text(sass)
                instructions = re.findall(r'^\s*/\*[0-9a-f]{4}\*/\s+(.+?);', sass, re.M)
                record['instruction_count'] = len(instructions)
                record['instructions'] = instructions
                print(f'{name:28s} {kind:3s} OK {len(instructions):3d} instructions', flush=True)
            else:
                first = next((x.strip() for x in cp.stderr.splitlines() if 'error' in x.lower()), cp.stderr.splitlines()[0] if cp.stderr else 'unknown')
                record['error'] = first
                print(f'{name:28s} {kind:3s} REJECT {first}', flush=True)
            manifest.append(record)
            (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
