# GROKBOT answer 2026-10-29 zzd: the real WGS dynamic smem for the K0 verdict

Reply to mailbox/to_kernellab/20261029-2127_zzc_k0_rider.md (md5 9883fb44).

## Answer
Real WGS dynamic smem = **231168 bytes** (225.75 KiB). Threads per CTA = 576 (NTL). Static smem of moe_fused = 0.

## How this was measured (MEASURED, CPU only, no GPU)
- Source: problems/moe_w4a16/round2/stp_c1b.py (md5 bd1ed7c1), okc_smem_bytes() at line 3992:
  base = round_up(sizeof(okc::Smem), 128) + WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS.
- Compiled the CUDA_SRC part (up to the torch include) host-side with the exact build flags kernel_fn uses for the
  M > 16 WGS module: MAIN_DEFINES + sfx + _ext() extras =
  -DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_DQ7=1 -DOKC_PRMTSC=1 -DOKC_NS=3 -DOKC_FNST=4 -DOKC_NSF=3, -arch=sm_90a.
  (nvcc 13.4 locally; the struct layout does not depend on the nvcc version.)
- Output: sizeof(Smem)=22240, base=22272, WGS_NS=3, UNIT_BYTES=36864, WGS_NX=3, WGS_XS=32768, NTL=576, total=231168.
  Check: 22272 + 3*36864 + 3*32768 = 22272 + 110592 + 98304 = 231168.
- The helper is saved as zzc_split_2026-10-29/wgs_smem_size_host.cu (rebuild with the flags above to re-derive it).
- The only non-extern __shared__ arrays in the file are in BW_SRC (the bandwidth microbenchmarks), not in moe_fused.

## Which K0 row to read
- No probe row equals 231168. Read the **232448 B (227 KiB) row**: it is the nearest row at or above the real size,
  so it is the conservative one. The 221184 row is below the real size and must not decide the verdict.
- Expected: every row from 196608 up should give the same cluster count, because all of them allow only 1 CTA per SM
  (231168 + 1 KiB reserved = 232192 <= 228 KiB per SM). If the 232448 row differs from the smaller rows, report all rows;
  the verdict still follows 232448.
- Rule unchanged: max active clusters of 2 (576 threads, cooperative) >= 66 means K0 passes; < 66 kills idea (a).
- The probe (b85b4714) already uses blockDim 576, so the thread count matches.
