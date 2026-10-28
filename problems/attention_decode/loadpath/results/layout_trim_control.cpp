#include <cstdio>
#include <cstddef>
#include <cstdint>
using __nv_bfloat16=uint16_t;
#define OKC_SM90 1
#define OKC_PVW 0
#define PV8ON 1
#define OKC_QSS 1
#define OKC_PV8FLAT 1
#ifndef ST
#define ST 4
#endif
template<int L,bool F> struct Cfg { static constexpr int STAGES=ST; static constexpr bool S2=false,F2=false; };
constexpr int STAGE_BYTES=8192,TILE=64,ROWB=128,MAXB=512,MAXSEG=64;
template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
#if OKC_SM90
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
#else
  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // OKC_FPART: this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks (OKC_DYN): the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
};

int main(){using S=Smem<8,true>; printf("sizeof=%zu launch=%zu align=%zu\n",sizeof(S),sizeof(S)+1024,alignof(S));
printf("k %zu %zu\n",offsetof(S,k),sizeof(((S*)0)->k));
printf("v %zu %zu\n",offsetof(S,v),sizeof(((S*)0)->v));
printf("full %zu %zu\n",offsetof(S,full),sizeof(((S*)0)->full));
printf("empty %zu %zu\n",offsetof(S,empty),sizeof(((S*)0)->empty));
printf("kvq %zu %zu\n",offsetof(S,kvq),sizeof(((S*)0)->kvq));
printf("q8s %zu %zu\n",offsetof(S,q8s),sizeof(((S*)0)->q8s));
printf("kvst %zu %zu\n",offsetof(S,kvst),sizeof(((S*)0)->kvst));
printf("kn %zu %zu\n",offsetof(S,kn),sizeof(((S*)0)->kn));
printf("vn %zu %zu\n",offsetof(S,vn),sizeof(((S*)0)->vn));
printf("cs %zu %zu\n",offsetof(S,cs),sizeof(((S*)0)->cs));
printf("sn %zu %zu\n",offsetof(S,sn),sizeof(((S*)0)->sn));
printf("ifreq %zu %zu\n",offsetof(S,ifreq),sizeof(((S*)0)->ifreq));
printf("scl %zu %zu\n",offsetof(S,scl),sizeof(((S*)0)->scl));
printf("cloc %zu %zu\n",offsetof(S,cloc),sizeof(((S*)0)->cloc));
printf("flag %zu %zu\n",offsetof(S,flag),sizeof(((S*)0)->flag));
printf("sense %zu %zu\n",offsetof(S,sense),sizeof(((S*)0)->sense));
printf("cum %zu %zu\n",offsetof(S,cum),sizeof(((S*)0)->cum));
printf("seg %zu %zu\n",offsetof(S,seg),sizeof(((S*)0)->seg));
printf("nseg %zu %zu\n",offsetof(S,nseg),sizeof(((S*)0)->nseg));
printf("fcs %zu %zu\n",offsetof(S,fcs),sizeof(((S*)0)->fcs));
printf("fce %zu %zu\n",offsetof(S,fce),sizeof(((S*)0)->fce));
}
