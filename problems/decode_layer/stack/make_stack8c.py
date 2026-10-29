"""stack8c = stack/cand_stack8b.py (f26366b8, the submitted decode base, read only, md5-checked) + the two cheap add-ons of
NEXT_LEVERS.md (Yannic's go, 10-29):
  A (lever 6) the o projection's stream-only O1 work BEFORE its PDL wait: consumer warps 2-3 (idle until the CTA barrier,
    which waits for thread 0's griddepcontrol.wait) compute a1 / b1 / (1 + w) per column, write the s-part rows
    bf16((1 + w) a1 s) of x2 (and the zero rows of the 16-row layout) and the per-thread sum (a1 s)^2 into shared memory;
    the epilogue keeps only the a-dependent part (a-part rows, sum a^2, sum (a1 s)(b1 a), sum (b1 a)^2). Replaces o1c's
    register preload (stream / gate / norm weight). Same values as stack8b (the same per-column float math, the same
    per-thread 4-column sums, the same shuffle order). o8h instance only.
  B (lever 7) a packed 8-row layout at T <= 4: x2 = [s-part rows 0..T-1 | a-part rows T..2T-1] (2T rows), the fused
    pooler + router runs its 8-token instance (packed, PK) instead of the 16-token one; the a-part offset (8 or T) is a
    one-shot host value (sk2_set_o1 gains it) passed to both launches as a kernel argument (o1aoff). The combines read
    row tt + o1aoff (pooler epilogue: escape corrections + k-warp sums; rw8 routing warps: router partials), so no
    register shuffle is needed. T 5..8 keep the 16-row layout and the 16-token instance.
Also: a stray `#pragma unroll` in front of declarations (from o1c's edit) goes away with the rewritten epilogue.
Extension name rw8d_ (on stack8b) / rw8f_ (on stack8d); MoE builds = the base's (_ur_s8b_).
usage: python3 problems/decode_layer/stack/make_stack8c.py [s8b|s8d]
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
# base: s8b (stack8b f26366b8 -> cand_stack8c.py) or s8d (stack8d 3f6bb41c, rw8 only with O1 -> cand_stack8e.py)
BV = sys.argv[1] if len(sys.argv) > 1 else "s8b"
BASES = {"s8b": ("cand_stack8b.py", "f26366b89f5a7f2e604d225025dbbff8", "rw8c_", "rw8d_", "stack8b", "cand_stack8c.py", "stack8c"),
         "s8d": ("cand_stack8d.py", "1c73881733467fb67222300e3d266b92", "rw8e_", "rw8f_", "stack8d", "cand_stack8e.py", "stack8e")}
fn, md5, NAME_OLD, NAME_NEW, BNAME, OUTN, CNAME = BASES[BV]
s = (HERE / fn).read_text()
if hashlib.md5(s.encode()).hexdigest() != md5:
    sys.exit(f"{fn} is not the base this generator was written for")
OUT = HERE / OUTN


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:140]!r}")
    s = s.replace(old, new)


O8 = "!FUSE && sizeof(OutT) == 2 && CL == 1 && MT == 1 && TOKR == 8 && R == 32 && NT == 4 && NWR == 1 && WSK == 4 && UPW == 1"

# ---------------------------------------------------------------------------------- B: the a-part offset (host)
sub("""static int g_o1_taken = 0;
void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl) {""", """static int g_o1_taken = 0;
static int g_o1_aoff = 8;   // NotPellew stack8c: x2's a-part row offset (8: 16-row layout; T: packed 2T rows, T <= 4)
void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl, int64_t aoff) {
  g_o1_aoff = (int)aoff;""")
sub("""  g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;
  return n;""", """  g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;
  g_o1_aoff = 8;
  return n;""")
sub("""void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl);""",
    """void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl, int64_t aoff);""")
sub("""                'void sk2_set_o1(int64_t, int64_t, int64_t, int64_t, int64_t) {}\\n'""",
    """                'void sk2_set_o1(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {}\\n'""")
# kernel argument
sub("""           const __nv_bfloat16* __restrict__ o1a) {""", """           const __nv_bfloat16* __restrict__ o1a, int o1aoff) {""")
sub("""  const bool o1f = FUSE && MT == 1 && TOKR == 16 && o1sl != nullptr;
  const int Mx = o1f ? 8 + M : M;   // x rows (TMA box, packing, escape lanes)""",
    """  const bool o1f = FUSE && MT == 1 && (TOKR == 16 || TOKR == 8) && o1sl != nullptr;   // (stack8c: + the packed 8-row)
  const int Mx = o1f ? (o1aoff == 8 ? 8 + M : 2 * M) : M;   // x rows (TMA box, packing, escape lanes)""")
# launcher
sub("""  const bool o1f = FUSE && MT == 1 && TOKR == 16 && g_o1f_sl != nullptr && g_rr_ids != nullptr && M <= 8;
  const int Mx = o1f ? 8 + M : M;""", """  const bool o1f = FUSE && MT == 1 && g_o1f_sl != nullptr && g_rr_ids != nullptr && M <= 8 &&
                   (TOKR == 16 ? g_o1_aoff == 8 : (TOKR == 8 && g_o1_aoff == M && 2 * M <= 8));   // stack8c: packed 8-row
  const int Mx = o1f ? (g_o1_aoff == 8 ? 8 + M : 2 * M) : M;
  const int q7 = g_o1_aoff;   // (stack8c) both O1 launches: the a-part offset""")
sub("""r0, r1, r2, r3, r4, r5, r6, q0, q1, q2, q3, q4, q5, q6));""", """r0, r1, r2, r3, r4, r5, r6, q0, q1, q2, q3, q4, q5, q6, q7));""")
sub("""                                                                               q0, q1, q2, q3, q4, q5, q6);""",
    """                                                                               q0, q1, q2, q3, q4, q5, q6, q7);""")
# combines: row tt + o1aoff / tok + o1aoff
for k in ("x", "y", "z", "w"):
    pass
sub("""                u.x += corr[c * CSZ + (tt + 8) * CP + row];
                u.y += corr[c * CSZ + (tt + 8) * CP + row + 1];
                u.z += corr[c * CSZ + (tt + 8) * CP + row + 2];
                u.w += corr[c * CSZ + (tt + 8) * CP + row + 3];""", """                u.x += corr[c * CSZ + (tt + o1aoff) * CP + row];
                u.y += corr[c * CSZ + (tt + o1aoff) * CP + row + 1];
                u.z += corr[c * CSZ + (tt + o1aoff) * CP + row + 2];
                u.w += corr[c * CSZ + (tt + o1aoff) * CP + row + 3];""")
sub("""              const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt + 8) * RP + row);""",
    """              const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt + o1aoff) * RP + row);""")
sub("""              va += np_redr[(w * TOKS + tok + 8) * 8 + row];""", """              va += np_redr[(w * TOKS + tok + o1aoff) * 8 + row];""")

# ---------------------------------------------------------------------------------- A: stream-only work before the wait
sub("""  // NotPellew o1c: the o projection's epilogue inputs (stream, gate, norm weight; no producer dependency) now, used
  // only in the epilogue, so their latency hides behind the main loop
  float4 o1_sv = make_float4(0.f, 0.f, 0.f, 0.f);
  uint2 o1_gr = make_uint2(0u, 0u), o1_wr = make_uint2(0u, 0u);
  // (only the o projection's instance: o8h at 8 tokens; every other sk2 instance keeps its registers)
  if constexpr (!FUSE && sizeof(OutT) == 2 && CL == 1 && MT == 1 && TOKR == 8 && R == 32 && NT == 4 && NWR == 1 &&
                WSK == 4 && UPW == 1) {
    static_assert(NW * 32 >= (R / 4) * 8, "o1c: one epilogue pass");
    if (o1x2 != nullptr && tid < (R / 4) * 8) {
      const int tt_ = tid / (R / 4), col_ = cta * R + (tid - tt_ * (R / 4)) * 4;
      if (tt_ < M) o1_sv = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)tt_ * 8192 + col_));
      o1_gr = __ldg(reinterpret_cast<const uint2*>(o1g1 + col_));
      o1_wr = __ldg(reinterpret_cast<const uint2*>(o1gw + col_));
    }
  }
""", "")
sub("""  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;""",
    f"""  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // NotPellew stack8c (A): the o projection's stream-only O1 work before the PDL wait (consumer warps 2-3; the barrier
  // below waits for thread 0's griddepcontrol.wait): a1 a b1 a (1 + w) per column, the s-part rows of x2 (and the
  // 16-row layout's zero rows), sum (a1 s)^2 per epilogue slot; the epilogue keeps the a-dependent part
  constexpr bool O8I = {O8};
  __shared__ float4 np_o1pre[O8I ? (R / 4) * 8 : 1][3];   // per epilogue slot (token, 4 columns): a1 s, b1, b1 (1 + w)
  __shared__ float np_o1pss[O8I ? (R / 4) * 8 : 1];        // per epilogue slot: sum (a1 s)^2 over its 4 columns
  if constexpr (O8I) {{
    static_assert(NW * 32 >= (R / 4) * 8 * 2, "stack8c: epilogue slots on warps 0-1, the pre-wait work on the next two");
    if (o1x2 != nullptr && tid >= (R / 4) * 8 && tid < (R / 4) * 16) {{
      const int j = tid - (R / 4) * 8, tt_ = j / (R / 4), col_ = cta * R + (j - tt_ * (R / 4)) * 4;
      if (tt_ < M) {{
        const float4 sv4 = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)tt_ * 8192 + col_));
        const uint2 gr = __ldg(reinterpret_cast<const uint2*>(o1g1 + col_));
        const uint2 wr = __ldg(reinterpret_cast<const uint2*>(o1gw + col_));
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
        const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
        const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
        const float sv[4] = {{sv4.x, sv4.y, sv4.z, sv4.w}}, gv[4] = {{g01.x, g01.y, g23.x, g23.y}};
        const float wv[4] = {{w01.x, w01.y, w23.x, w23.y}};
        float as4[4], b14[4], bw4[4], us[4], sss = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {{   // a1, b1 as _gate_ab (the checkpoint's BF16 gate / 0.3)
          const float gw_ = gv[c] / 0.3f;
          const float b1 = 1.f / (1.f + expf(-gw_));
          const float a1 = sqrtf(fmaxf((1.f / (1.f + expf(gw_))) * (1.f + b1), 1e-3f));
          const float wn = 1.f + wv[c];
          as4[c] = a1 * sv[c];
          b14[c] = b1;
          bw4[c] = b1 * wn;
          us[c] = as4[c] * wn;
          sss += as4[c] * as4[c];
        }}
        __nv_bfloat162 u0 = __floats2bfloat162_rn(us[0], us[1]), u1 = __floats2bfloat162_rn(us[2], us[3]);
        uint2 pu;
        pu.x = *reinterpret_cast<uint32_t*>(&u0); pu.y = *reinterpret_cast<uint32_t*>(&u1);
        *reinterpret_cast<uint2*>(o1x2 + (size_t)tt_ * 8192 + col_) = pu;
        np_o1pre[j][0] = make_float4(as4[0], as4[1], as4[2], as4[3]);
        np_o1pre[j][1] = make_float4(b14[0], b14[1], b14[2], b14[3]);
        np_o1pre[j][2] = make_float4(bw4[0], bw4[1], bw4[2], bw4[3]);
        np_o1pss[j] = sss;
      }} else if (o1aoff == 8) {{   // 16-row layout: s-part rows M..7 are zeros (the fused kernel's absent-token MMA rows)
        *reinterpret_cast<uint2*>(o1x2 + (size_t)tt_ * 8192 + col_) = make_uint2(0u, 0u);
      }}
    }}
  }}""")
# epilogue: only the a-dependent part
sub("""          const float2 al = __bfloat1622float2(lo), ah = __bfloat1622float2(hi);
          const float av[4] = {al.x, al.y, ah.x, ah.y};
          const float4 sv4 = o1_sv;   // (o1c: loaded before the main loop; idx == tid in the single pass)
          const float sv[4] = {sv4.x, sv4.y, sv4.z, sv4.w};
          float us[4], ua[4];
#pragma unroll
          const float2 g01_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_gr.x));
          const float2 g23_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_gr.y));
          const float2 w01_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_wr.x));
          const float2 w23_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_wr.y));
          const float gv_[4] = {g01_.x, g01_.y, g23_.x, g23_.y}, wv_[4] = {w01_.x, w01_.y, w23_.x, w23_.y};
#pragma unroll
          for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab (the checkpoint's BF16 gate / 0.3)
            const float gw_ = gv_[c] / 0.3f;
            const float b1 = 1.f / (1.f + expf(-gw_));
            const float a1 = sqrtf(fmaxf((1.f / (1.f + expf(gw_))) * (1.f + b1), 1e-3f));
            const float wn = 1.f + wv_[c];
            const float as_ = a1 * sv[c], ba = b1 * av[c];
            us[c] = as_ * wn;
            ua[c] = ba * wn;
            sm.x += av[c] * av[c]; sm.y += as_ * as_; sm.z += as_ * ba; sm.w += ba * ba;
          }
          __nv_bfloat162 u0 = __floats2bfloat162_rn(us[0], us[1]), u1 = __floats2bfloat162_rn(us[2], us[3]);
          __nv_bfloat162 w0 = __floats2bfloat162_rn(ua[0], ua[1]), w1 = __floats2bfloat162_rn(ua[2], ua[3]);
          uint2 pu, pa;
          pu.x = *reinterpret_cast<uint32_t*>(&u0); pu.y = *reinterpret_cast<uint32_t*>(&u1);
          pa.x = *reinterpret_cast<uint32_t*>(&w0); pa.y = *reinterpret_cast<uint32_t*>(&w1);
          *reinterpret_cast<uint2*>(o1x2 + (size_t)tt * 8192 + col) = pu;
          *reinterpret_cast<uint2*>(o1x2 + (size_t)(8 + tt) * 8192 + col) = pa;
        } else if (ok) {   // s-part rows M..7: zeros (the fused kernel's MMA rows of absent tokens)
          *reinterpret_cast<uint2*>(o1x2 + (size_t)tt * 8192 + col) = make_uint2(0u, 0u);
        }""", """          const float2 al = __bfloat1622float2(lo), ah = __bfloat1622float2(hi);
          const float av[4] = {al.x, al.y, ah.x, ah.y};
          if constexpr (O8I) {   // NotPellew stack8c: the stream-only part came from before the PDL wait
            const float4 pa4 = np_o1pre[idx][0], pb4 = np_o1pre[idx][1], pw4 = np_o1pre[idx][2];
            const float as_[4] = {pa4.x, pa4.y, pa4.z, pa4.w}, b1v[4] = {pb4.x, pb4.y, pb4.z, pb4.w};
            const float bwv[4] = {pw4.x, pw4.y, pw4.z, pw4.w};
            float ua[4];
            float sx = 0.f, sz = 0.f, sw = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const float ba = b1v[c] * av[c];
              ua[c] = bwv[c] * av[c];
              sx += av[c] * av[c]; sz += as_[c] * ba; sw += ba * ba;
            }
            sm = make_float4(sx, np_o1pss[idx], sz, sw);
            __nv_bfloat162 w0 = __floats2bfloat162_rn(ua[0], ua[1]), w1 = __floats2bfloat162_rn(ua[2], ua[3]);
            uint2 pa;
            pa.x = *reinterpret_cast<uint32_t*>(&w0); pa.y = *reinterpret_cast<uint32_t*>(&w1);
            *reinterpret_cast<uint2*>(o1x2 + (size_t)(o1aoff + tt) * 8192 + col) = pa;
          }
        }""")

# ---------------------------------------------------------------------------------- B: glue
sub("""        x2 = torch.empty((8 + T, HIDDEN), device=dev, dtype=torch.bfloat16)   # [s-part rows 0..7 | a-part rows 8..]
        o1sl = torch.empty((T * 256 * 4,), **f32)                            # [token][o CTA] float4 partial sums
        bfp__get_ext().sk2_set_o1(data["stream"].data_ptr(), state["gate1"].data_ptr(), state["g_preffn"].data_ptr(),
                                  x2.data_ptr(), o1sl.data_ptr())""",
    """        o1pk = T <= 4   # NotPellew stack8c: packed [s-part rows 0..T-1 | a-part rows T..2T-1], the 8-token instance
        o1aoff = T if o1pk else 8
        x2 = torch.empty(((2 * T) if o1pk else (8 + T), HIDDEN), device=dev, dtype=torch.bfloat16)   # (else rows 0..7 | 8..)
        o1sl = torch.empty((T * 256 * 4,), **f32)                            # [token][o CTA] float4 partial sums
        bfp__get_ext().sk2_set_o1(data["stream"].data_ptr(), state["gate1"].data_ptr(), state["g_preffn"].data_ptr(),
                                  x2.data_ptr(), o1sl.data_ptr(), o1aoff)""")
sub("""            P, S = bfp_fused_pooler_router(x2, state["bfp"], m=T, tokr=16), -1""",
    """            P, S = bfp_fused_pooler_router(x2, state["bfp"], m=T, tokr=8 if o1pk else 16), -1""")
# (s8d base) Kimi F3: the FA3 fallback runs kernel_fn on a dict copy of the state; copy the path record back so the
# caller's state shows the epilogue that actually ran (diagnostic only; no numerical change)
if BV == "s8d":
    sub("""def _kernel_fn_fa3(data, state):
    st2 = dict(state)
    st2["att_ok"] = False
    return kernel_fn(data, st2)""", """def _kernel_fn_fa3(data, state):
    st2 = dict(state)
    st2["att_ok"] = False
    out = kernel_fn(data, st2)
    state["np_last_path"] = st2.get("np_last_path")   # NotPellew stack8e (Kimi F3): the fallback's path, back to the caller
    return out""")
sub(f'name=f"{NAME_OLD}dl_okc_bf16proj_v86y4_{{arch}}"', f'name=f"{NAME_NEW}dl_okc_bf16proj_v86y4_{{arch}}"')
sub(f"# Changes by team NotPellew ({BNAME} = ", f"# Changes by team NotPellew ({CNAME} = {BNAME} + the o projection's stream-only O1 work before its "
    f"PDL wait + a packed 8-row O1 layout at T <= 4 (problems/decode_layer/stack/make_stack8c.py {BV}); {BNAME} = ")
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
