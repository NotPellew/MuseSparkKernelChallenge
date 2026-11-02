"""Deterministic minimal portability/safety patch; never imports upstream code."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
s = (HERE / 'cand_keell_orig.py').read_text()
changes = []
def patch(old, new, label, count=1):
    global s
    assert s.count(old) == count, (label, s.count(old), count)
    s = s.replace(old, new)
    changes.append({'change': label, 'sites': count})

# The portable host only launches CUDA_SRC. VAR_SRC stays verbatim for provenance,
# unreachable: no skinny/mid/PS build and no alternate input-dependent dispatch.
start = s.index('# ------------------------------------------------------- per-batch-size builds')
s = s[:start]
changes.append({'change': 'Remove dedicated bs8 PS build and synthetic prepare self-check', 'sites': 1})
patch('TINY_DEFINES += ("-DOKC_DF=0", "@var")\nTINY2_DEFINES += ("-DOKC_DF=0", "@var")\nMID_DEFINES += ("-DOKC_WSH0=1", "@helper0")',
      '# B3: all token counts consume the same WGS bank. No skinny builds.\nTINY_DEFINES = TINY2_DEFINES = MID_DEFINES = ()', 'Disable alternate-layout builds')
patch('    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):\n        return MAIN_FALLBACK_DEFINES\n    return MAIN_DEFINES',
      '    # Generic byte scales use the same WGS bank with the exact shared LUT.\n    return MAIN_DEFINES', 'Same-bank generic scale fallback')

p0 = s.index('def prepare(weights):')
p1 = s.index('\n\n\nMFAB =', p0)
s = s[:p0] + '''def prepare(weights):
    """One lossless expert bank per layer; all builds finish before capture."""
    dev = weights["w13"].device
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    I, H = weights["w13"].shape[1] // 2, weights["w2"].shape[1]
    assert I == HIDDEN and H == HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16
    assert weights["w13_gs"].dtype == weights["w2_gs"].dtype == torch.float32
    rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sc6w = bool(prmt) and SC6_WGS and _sc6_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    wa = torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA), sc6w) for e in range(lo, lo + cnt)])
    wb = torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, sc6w) for e in range(lo, lo + cnt)])
    # ABI placeholders alias the sole bank; no second codes/scales allocation.
    dummy = torch.empty(0, dtype=torch.int32, device=dev)
    state = {"w": [wa, wa, weights["w13_gs"][lo:lo + cnt].clone(),
                   wb, wb, weights["w2_gs"][lo:lo + cnt].clone(),
                   dummy, weights["post_norm_w"].clone(), wa, wb, wa, wb, wa, wb],
             "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
             "grid": torch.cuda.get_device_properties(dev).multi_processor_count}
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    state["sfxm"] = state["sfx"] + (("-DOKC_SC6W=1",) if sc6w else ())
    state["sfxs"] = state["sfx"]
    state["ext"] = _ext(tuple(MAIN_DEFINES) + state["sfxm"])
    torch.cuda.synchronize()
    return state
''' + s[p1:]
changes.append({'change': 'Build and retain only WGS NVFP4 bank; per-layer scale suffix/module; no synthetic tests or tuning', 'sites': 1})
sel0 = s.index('    sfx = state.get("sfx", ())', s.index('# ------------------------------------------------------------------ timed path'))
sel1 = s.index('    for m0 in range', sel0)
s = s[:sel0] + '    ext = state["ext"]  # already compiled for THIS layer\n' + s[sel1:]
changes.append({'change': 'Timed path uses precompiled per-layer module for all M', 'sites': 1})

# Modify only the live MAIN CUDA string, leave dead VAR source as received.
a = s.index("CUDA_SRC = r'''")
b = s.index("\n'''", a) + 4
pre, c, post = s[:a], s[a:b], s[b:]
def cuda(old, new, label, count=1):
    global c
    assert c.count(old) == count, (label, c.count(old), count)
    c = c.replace(old, new)
    changes.append({'change': label, 'sites': count})

cuda('#if !OKC_B4FIN\n#define OKC_YBF 1   // ybf: WGS ybuf in bf16\n#else\n#define OKC_YBF 0\n#endif',
     '#define OKC_YBF 0  // preserve FP32 norm-weight multiplication after BF16 GEMM2', 'Keep weighted norm input FP32, no extra BF16 boundary')
cuda('const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;',
     'const float gt = __bfloat162float(__float2bfloat16_rn(d4[h] * gsc));\n        const float up = __bfloat162float(__float2bfloat16_rn(d4[2 + h] * gsc));', 'BF16 GEMM1 completion before SiLU')
cuda('const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;',
     'const float w0 = __bfloat162float(__float2bfloat16_rn(1.f + __bfloat162float(__ldg(p.normw + n0))));\n    const float w1 = __bfloat162float(__float2bfloat16_rn(1.f + __bfloat162float(__ldg(p.normw + n0 + 8))));', 'Match BF16 effective norm weight')
cuda('d4[h] * w0', '__bfloat162float(__float2bfloat16_rn(d4[h] * gsc)) * w0', 'BF16 GEMM2 completion before norm multiply (row 0)', 2)
cuda('d4[2 + h] * w1', '__bfloat162float(__float2bfloat16_rn(d4[2 + h] * gsc)) * w1', 'BF16 GEMM2 completion before norm multiply (row 8)', 2)
cuda('  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at',
     '  if (nj == 0) { g0 = g1 = 0; return; }  // no unset S.jC[0] access\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at', 'Empty-local-route guard')
cuda('      uint64_t* bar = S.bars + BX_F + xs;',
     '      asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // acquired xA/xB publication -> TMA\n      uint64_t* bar = S.bars + BX_F + xs;', 'Consumer global-proxy fence')
cuda('  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job',
     '  asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // every xA writer\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job', 'Gather writer global-proxy fence')
cuda('  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush',
     '  }\n  if (!PB) asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // every xB writer\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush', 'Epilogue writer global-proxy fence')
cuda('      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);',
     '      } else {\n        asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n        __syncwarp();\n        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);', 'Full shared WAR fence before weight-slot release')
cuda('          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;',
     '''#if OKC_PRMTSC
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#else
          const uint32_t s0 = S.lut[(sw >> (8u * sb)) & 255u];
          const uint32_t s1 = S.lut[(sw >> (8u * (sb + 1u))) & 255u];
          const uint32_t sgp = (s0 & 65535u) | (s1 << 16);
#endif''', 'Exact LUT decode of non-PRMT scales in same WGS bank')
cuda('for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n)',
     'while (ld_acquire(cp) < target)', 'No timeout escape into unready MFIN output')
# Host checks execute during capture, never on GPU graph replay.
cuda('    (void)e0; (void)e1;\n    attr = true;',
     '''    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "WGS smem attribute failed");
    int occ0 = 0, occ1 = 0;
    cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, okc::moe_fused<false>, okc::NTL, sm);
    cudaError_t o1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, okc::moe_fused<true>, okc::NTL, sm);
    TORCH_CHECK(o0 == cudaSuccess && o1 == cudaSuccess && occ0 >= 1 && occ1 >= 1,
                "WGS requires one resident CTA per SM with actual dynamic smem");
    attr = true;''', 'Check smem and actual cooperative occupancy')
launch0 = c.index('  if (g_okc_pdl) {', c.index('void okc_run('))
launch1 = c.index('\n}\n', launch0)
c = c[:launch0] + '''  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(okc::NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = st;
  cudaLaunchAttribute attrs[2];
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
  TORCH_CHECK(err == cudaSuccess, "WGS cooperative launch failed: ", cudaGetErrorString(err));''' + c[launch1:]
changes.append({'change': 'Cooperative launch with checked return code; no unsafe plain launch mode', 'sites': 1})
s = pre + c + post
notice = (HERE / 'NOTICE').read_text()
header = '''# Portable derivative of https://github.com/keell0renz/muse-open-kernel-challenge
# Upstream commit: 34352903efb5f394b6fb2fb0ba7848afc39162f0
# Apache-2.0; modified by team NotPellew. Full upstream NOTICE retained below.
# Changes (complete list):
''' + ''.join('# - ' + x['change'] + '\n' for x in changes) + '#\n' + ''.join('# ' + ln + '\n' for ln in notice.splitlines()) + '# End retained NOTICE.\n'
s = s.replace('# okc: problem=muse_moe_w4a16\n', '# okc: problem=muse_moe_w4a16\n' + header, 1)
(HERE / 'cand_keell_p.py').write_text(s)
(HERE / 'CHANGES.json').write_text(json.dumps(changes, indent=2) + '\n')
print(hashlib.md5(s.encode()).hexdigest(), 'portable bytes', len(s.encode()))
