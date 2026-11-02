#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
namespace a {
__device__ __forceinline__ float rt_lo(uint32_t w) { return __uint_as_float(w << 16); }          // BF16 pair -> FP32
__device__ __forceinline__ float rt_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t rt_word(const uint4& q, int k) { return k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w; }
__device__ __forceinline__ float rt_pair(float a, float b) { return __fmaf_rn(a, a, __fmul_rn(b, b)); }  // a^2 + b^2 as Triton
// sm_90 tree: balanced over adjacent pairs of f_i = fma(x_2i, x_2i, x_2i+1^2) (the two halves of word i & 3 of q[i >> 2]),
// i = B .. B + N - 1; written depth first (same tree, few live values)
template <int N, int B>
__device__ __forceinline__ float rt_t90(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t w = rt_word(q[B >> 2], B & 3);
    return rt_pair(rt_lo(w), rt_hi(w));
  } else {
    return __fadd_rn(rt_t90<N / 2, B>(q), rt_t90<N / 2, B + N / 2>(q));
  }
}
// sm_120 tree (f32x2 pairs): balanced over g_j = fma(x_4j, x_4j, x_4j+2^2) (HI false) or h_j = fma(x_4j+1, x_4j+1,
// x_4j+3^2) (HI true), j = B .. B + N - 1
template <int N, int B, bool HI>
__device__ __forceinline__ float rt_t120(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t a = rt_word(q[B >> 1], 2 * (B & 1)), b = rt_word(q[B >> 1], 2 * (B & 1) + 1);
    return HI ? rt_pair(rt_hi(a), rt_hi(b)) : rt_pair(rt_lo(a), rt_lo(b));
  } else {
    return __fadd_rn(rt_t120<N / 2, B, HI>(q), rt_t120<N / 2, B + N / 2, HI>(q));
  }
}
// per-lane sum of squares of the lane's 128 values q (16 x 8 BF16)
__device__ __forceinline__ float rt_sumsq(const uint4 (&q)[16]) {
#if 1
  return rt_t90<64, 0>(q);
#else
  return __fadd_rn(rt_t120<32, 0, false>(q), rt_t120<32, 0, true>(q));
#endif
}
}
namespace b {
__device__ __forceinline__ float rt_lo(uint32_t w) { return __uint_as_float(w << 16); }          // BF16 pair -> FP32
__device__ __forceinline__ float rt_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t rt_word(const uint4& q, int k) { return k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w; }
__device__ __forceinline__ float rt_pair(float a, float b) { return __fmaf_rn(a, a, __fmul_rn(b, b)); }  // a^2 + b^2 as Triton
// sm_90 tree: balanced over adjacent pairs of f_i = fma(x_2i, x_2i, x_2i+1^2) (the two halves of word i & 3 of q[i >> 2]),
// i = B .. B + N - 1; written depth first (same tree, few live values)
template <int N, int B>
__device__ __forceinline__ float rt_t90(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t w = rt_word(q[B >> 2], B & 3);
    return rt_pair(rt_lo(w), rt_hi(w));
  } else {
    return __fadd_rn(rt_t90<N / 2, B>(q), rt_t90<N / 2, B + N / 2>(q));
  }
}
// sm_120 tree (f32x2 pairs): balanced over g_j = fma(x_4j, x_4j, x_4j+2^2) (HI false) or h_j = fma(x_4j+1, x_4j+1,
// x_4j+3^2) (HI true), j = B .. B + N - 1
template <int N, int B, bool HI>
__device__ __forceinline__ float rt_t120(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t a = rt_word(q[B >> 1], 2 * (B & 1)), b = rt_word(q[B >> 1], 2 * (B & 1) + 1);
    return HI ? rt_pair(rt_hi(a), rt_hi(b)) : rt_pair(rt_lo(a), rt_lo(b));
  } else {
    return __fadd_rn(rt_t120<N / 2, B, HI>(q), rt_t120<N / 2, B + N / 2, HI>(q));
  }
}
// per-lane sum of squares of the lane's 128 values q (16 x 8 BF16)
__device__ __forceinline__ float rt_sumsq(const uint4 (&q)[16]) {
#if 0
  return rt_t90<64, 0>(q);
#else
  return __fadd_rn(rt_t120<32, 0, false>(q), rt_t120<32, 0, true>(q));
#endif
}
}
__device__ __noinline__ float dag90(const float* x) {
  const float v0 = __fmul_rn(x[1], x[1]);
  const float v1 = __fmaf_rn(x[0], x[0], v0);
  const float v2 = __fmul_rn(x[3], x[3]);
  const float v3 = __fmaf_rn(x[2], x[2], v2);
  const float v4 = __fadd_rn(v1, v3);
  const float v5 = __fmul_rn(x[5], x[5]);
  const float v6 = __fmaf_rn(x[4], x[4], v5);
  const float v7 = __fmul_rn(x[7], x[7]);
  const float v8 = __fmaf_rn(x[6], x[6], v7);
  const float v9 = __fadd_rn(v6, v8);
  const float v10 = __fadd_rn(v4, v9);
  const float v11 = __fmul_rn(x[9], x[9]);
  const float v12 = __fmaf_rn(x[8], x[8], v11);
  const float v13 = __fmul_rn(x[11], x[11]);
  const float v14 = __fmaf_rn(x[10], x[10], v13);
  const float v15 = __fadd_rn(v12, v14);
  const float v16 = __fmul_rn(x[13], x[13]);
  const float v17 = __fmaf_rn(x[12], x[12], v16);
  const float v18 = __fmul_rn(x[15], x[15]);
  const float v19 = __fmaf_rn(x[14], x[14], v18);
  const float v20 = __fadd_rn(v17, v19);
  const float v21 = __fadd_rn(v15, v20);
  const float v22 = __fadd_rn(v10, v21);
  const float v23 = __fmul_rn(x[17], x[17]);
  const float v24 = __fmaf_rn(x[16], x[16], v23);
  const float v25 = __fmul_rn(x[19], x[19]);
  const float v26 = __fmaf_rn(x[18], x[18], v25);
  const float v27 = __fadd_rn(v24, v26);
  const float v28 = __fmul_rn(x[21], x[21]);
  const float v29 = __fmaf_rn(x[20], x[20], v28);
  const float v30 = __fmul_rn(x[23], x[23]);
  const float v31 = __fmaf_rn(x[22], x[22], v30);
  const float v32 = __fadd_rn(v29, v31);
  const float v33 = __fadd_rn(v27, v32);
  const float v34 = __fmul_rn(x[25], x[25]);
  const float v35 = __fmaf_rn(x[24], x[24], v34);
  const float v36 = __fmul_rn(x[27], x[27]);
  const float v37 = __fmaf_rn(x[26], x[26], v36);
  const float v38 = __fadd_rn(v35, v37);
  const float v39 = __fmul_rn(x[29], x[29]);
  const float v40 = __fmaf_rn(x[28], x[28], v39);
  const float v41 = __fmul_rn(x[31], x[31]);
  const float v42 = __fmaf_rn(x[30], x[30], v41);
  const float v43 = __fadd_rn(v40, v42);
  const float v44 = __fadd_rn(v38, v43);
  const float v45 = __fadd_rn(v33, v44);
  const float v46 = __fadd_rn(v22, v45);
  const float v47 = __fmul_rn(x[33], x[33]);
  const float v48 = __fmaf_rn(x[32], x[32], v47);
  const float v49 = __fmul_rn(x[35], x[35]);
  const float v50 = __fmaf_rn(x[34], x[34], v49);
  const float v51 = __fadd_rn(v48, v50);
  const float v52 = __fmul_rn(x[37], x[37]);
  const float v53 = __fmaf_rn(x[36], x[36], v52);
  const float v54 = __fmul_rn(x[39], x[39]);
  const float v55 = __fmaf_rn(x[38], x[38], v54);
  const float v56 = __fadd_rn(v53, v55);
  const float v57 = __fadd_rn(v51, v56);
  const float v58 = __fmul_rn(x[41], x[41]);
  const float v59 = __fmaf_rn(x[40], x[40], v58);
  const float v60 = __fmul_rn(x[43], x[43]);
  const float v61 = __fmaf_rn(x[42], x[42], v60);
  const float v62 = __fadd_rn(v59, v61);
  const float v63 = __fmul_rn(x[45], x[45]);
  const float v64 = __fmaf_rn(x[44], x[44], v63);
  const float v65 = __fmul_rn(x[47], x[47]);
  const float v66 = __fmaf_rn(x[46], x[46], v65);
  const float v67 = __fadd_rn(v64, v66);
  const float v68 = __fadd_rn(v62, v67);
  const float v69 = __fadd_rn(v57, v68);
  const float v70 = __fmul_rn(x[49], x[49]);
  const float v71 = __fmaf_rn(x[48], x[48], v70);
  const float v72 = __fmul_rn(x[51], x[51]);
  const float v73 = __fmaf_rn(x[50], x[50], v72);
  const float v74 = __fadd_rn(v71, v73);
  const float v75 = __fmul_rn(x[53], x[53]);
  const float v76 = __fmaf_rn(x[52], x[52], v75);
  const float v77 = __fmul_rn(x[55], x[55]);
  const float v78 = __fmaf_rn(x[54], x[54], v77);
  const float v79 = __fadd_rn(v76, v78);
  const float v80 = __fadd_rn(v74, v79);
  const float v81 = __fmul_rn(x[57], x[57]);
  const float v82 = __fmaf_rn(x[56], x[56], v81);
  const float v83 = __fmul_rn(x[59], x[59]);
  const float v84 = __fmaf_rn(x[58], x[58], v83);
  const float v85 = __fadd_rn(v82, v84);
  const float v86 = __fmul_rn(x[61], x[61]);
  const float v87 = __fmaf_rn(x[60], x[60], v86);
  const float v88 = __fmul_rn(x[63], x[63]);
  const float v89 = __fmaf_rn(x[62], x[62], v88);
  const float v90 = __fadd_rn(v87, v89);
  const float v91 = __fadd_rn(v85, v90);
  const float v92 = __fadd_rn(v80, v91);
  const float v93 = __fadd_rn(v69, v92);
  const float v94 = __fadd_rn(v46, v93);
  const float v95 = __fmul_rn(x[65], x[65]);
  const float v96 = __fmaf_rn(x[64], x[64], v95);
  const float v97 = __fmul_rn(x[67], x[67]);
  const float v98 = __fmaf_rn(x[66], x[66], v97);
  const float v99 = __fadd_rn(v96, v98);
  const float v100 = __fmul_rn(x[69], x[69]);
  const float v101 = __fmaf_rn(x[68], x[68], v100);
  const float v102 = __fmul_rn(x[71], x[71]);
  const float v103 = __fmaf_rn(x[70], x[70], v102);
  const float v104 = __fadd_rn(v101, v103);
  const float v105 = __fadd_rn(v99, v104);
  const float v106 = __fmul_rn(x[73], x[73]);
  const float v107 = __fmaf_rn(x[72], x[72], v106);
  const float v108 = __fmul_rn(x[75], x[75]);
  const float v109 = __fmaf_rn(x[74], x[74], v108);
  const float v110 = __fadd_rn(v107, v109);
  const float v111 = __fmul_rn(x[77], x[77]);
  const float v112 = __fmaf_rn(x[76], x[76], v111);
  const float v113 = __fmul_rn(x[79], x[79]);
  const float v114 = __fmaf_rn(x[78], x[78], v113);
  const float v115 = __fadd_rn(v112, v114);
  const float v116 = __fadd_rn(v110, v115);
  const float v117 = __fadd_rn(v105, v116);
  const float v118 = __fmul_rn(x[81], x[81]);
  const float v119 = __fmaf_rn(x[80], x[80], v118);
  const float v120 = __fmul_rn(x[83], x[83]);
  const float v121 = __fmaf_rn(x[82], x[82], v120);
  const float v122 = __fadd_rn(v119, v121);
  const float v123 = __fmul_rn(x[85], x[85]);
  const float v124 = __fmaf_rn(x[84], x[84], v123);
  const float v125 = __fmul_rn(x[87], x[87]);
  const float v126 = __fmaf_rn(x[86], x[86], v125);
  const float v127 = __fadd_rn(v124, v126);
  const float v128 = __fadd_rn(v122, v127);
  const float v129 = __fmul_rn(x[89], x[89]);
  const float v130 = __fmaf_rn(x[88], x[88], v129);
  const float v131 = __fmul_rn(x[91], x[91]);
  const float v132 = __fmaf_rn(x[90], x[90], v131);
  const float v133 = __fadd_rn(v130, v132);
  const float v134 = __fmul_rn(x[93], x[93]);
  const float v135 = __fmaf_rn(x[92], x[92], v134);
  const float v136 = __fmul_rn(x[95], x[95]);
  const float v137 = __fmaf_rn(x[94], x[94], v136);
  const float v138 = __fadd_rn(v135, v137);
  const float v139 = __fadd_rn(v133, v138);
  const float v140 = __fadd_rn(v128, v139);
  const float v141 = __fadd_rn(v117, v140);
  const float v142 = __fmul_rn(x[97], x[97]);
  const float v143 = __fmaf_rn(x[96], x[96], v142);
  const float v144 = __fmul_rn(x[99], x[99]);
  const float v145 = __fmaf_rn(x[98], x[98], v144);
  const float v146 = __fadd_rn(v143, v145);
  const float v147 = __fmul_rn(x[101], x[101]);
  const float v148 = __fmaf_rn(x[100], x[100], v147);
  const float v149 = __fmul_rn(x[103], x[103]);
  const float v150 = __fmaf_rn(x[102], x[102], v149);
  const float v151 = __fadd_rn(v148, v150);
  const float v152 = __fadd_rn(v146, v151);
  const float v153 = __fmul_rn(x[105], x[105]);
  const float v154 = __fmaf_rn(x[104], x[104], v153);
  const float v155 = __fmul_rn(x[107], x[107]);
  const float v156 = __fmaf_rn(x[106], x[106], v155);
  const float v157 = __fadd_rn(v154, v156);
  const float v158 = __fmul_rn(x[109], x[109]);
  const float v159 = __fmaf_rn(x[108], x[108], v158);
  const float v160 = __fmul_rn(x[111], x[111]);
  const float v161 = __fmaf_rn(x[110], x[110], v160);
  const float v162 = __fadd_rn(v159, v161);
  const float v163 = __fadd_rn(v157, v162);
  const float v164 = __fadd_rn(v152, v163);
  const float v165 = __fmul_rn(x[113], x[113]);
  const float v166 = __fmaf_rn(x[112], x[112], v165);
  const float v167 = __fmul_rn(x[115], x[115]);
  const float v168 = __fmaf_rn(x[114], x[114], v167);
  const float v169 = __fadd_rn(v166, v168);
  const float v170 = __fmul_rn(x[117], x[117]);
  const float v171 = __fmaf_rn(x[116], x[116], v170);
  const float v172 = __fmul_rn(x[119], x[119]);
  const float v173 = __fmaf_rn(x[118], x[118], v172);
  const float v174 = __fadd_rn(v171, v173);
  const float v175 = __fadd_rn(v169, v174);
  const float v176 = __fmul_rn(x[121], x[121]);
  const float v177 = __fmaf_rn(x[120], x[120], v176);
  const float v178 = __fmul_rn(x[123], x[123]);
  const float v179 = __fmaf_rn(x[122], x[122], v178);
  const float v180 = __fadd_rn(v177, v179);
  const float v181 = __fmul_rn(x[125], x[125]);
  const float v182 = __fmaf_rn(x[124], x[124], v181);
  const float v183 = __fmul_rn(x[127], x[127]);
  const float v184 = __fmaf_rn(x[126], x[126], v183);
  const float v185 = __fadd_rn(v182, v184);
  const float v186 = __fadd_rn(v180, v185);
  const float v187 = __fadd_rn(v175, v186);
  const float v188 = __fadd_rn(v164, v187);
  const float v189 = __fadd_rn(v141, v188);
  const float v190 = __fadd_rn(v94, v189);
  return v190;
}
__device__ __noinline__ float dag120(const float* x) {
  const float v0 = __fmul_rn(x[2], x[2]);
  const float v1 = __fmaf_rn(x[0], x[0], v0);
  const float v2 = __fmul_rn(x[6], x[6]);
  const float v3 = __fmaf_rn(x[4], x[4], v2);
  const float v4 = __fadd_rn(v1, v3);
  const float v5 = __fmul_rn(x[10], x[10]);
  const float v6 = __fmaf_rn(x[8], x[8], v5);
  const float v7 = __fmul_rn(x[14], x[14]);
  const float v8 = __fmaf_rn(x[12], x[12], v7);
  const float v9 = __fadd_rn(v6, v8);
  const float v10 = __fadd_rn(v4, v9);
  const float v11 = __fmul_rn(x[18], x[18]);
  const float v12 = __fmaf_rn(x[16], x[16], v11);
  const float v13 = __fmul_rn(x[22], x[22]);
  const float v14 = __fmaf_rn(x[20], x[20], v13);
  const float v15 = __fadd_rn(v12, v14);
  const float v16 = __fmul_rn(x[26], x[26]);
  const float v17 = __fmaf_rn(x[24], x[24], v16);
  const float v18 = __fmul_rn(x[30], x[30]);
  const float v19 = __fmaf_rn(x[28], x[28], v18);
  const float v20 = __fadd_rn(v17, v19);
  const float v21 = __fadd_rn(v15, v20);
  const float v22 = __fadd_rn(v10, v21);
  const float v23 = __fmul_rn(x[34], x[34]);
  const float v24 = __fmaf_rn(x[32], x[32], v23);
  const float v25 = __fmul_rn(x[38], x[38]);
  const float v26 = __fmaf_rn(x[36], x[36], v25);
  const float v27 = __fadd_rn(v24, v26);
  const float v28 = __fmul_rn(x[42], x[42]);
  const float v29 = __fmaf_rn(x[40], x[40], v28);
  const float v30 = __fmul_rn(x[46], x[46]);
  const float v31 = __fmaf_rn(x[44], x[44], v30);
  const float v32 = __fadd_rn(v29, v31);
  const float v33 = __fadd_rn(v27, v32);
  const float v34 = __fmul_rn(x[50], x[50]);
  const float v35 = __fmaf_rn(x[48], x[48], v34);
  const float v36 = __fmul_rn(x[54], x[54]);
  const float v37 = __fmaf_rn(x[52], x[52], v36);
  const float v38 = __fadd_rn(v35, v37);
  const float v39 = __fmul_rn(x[58], x[58]);
  const float v40 = __fmaf_rn(x[56], x[56], v39);
  const float v41 = __fmul_rn(x[62], x[62]);
  const float v42 = __fmaf_rn(x[60], x[60], v41);
  const float v43 = __fadd_rn(v40, v42);
  const float v44 = __fadd_rn(v38, v43);
  const float v45 = __fadd_rn(v33, v44);
  const float v46 = __fadd_rn(v22, v45);
  const float v47 = __fmul_rn(x[66], x[66]);
  const float v48 = __fmaf_rn(x[64], x[64], v47);
  const float v49 = __fmul_rn(x[70], x[70]);
  const float v50 = __fmaf_rn(x[68], x[68], v49);
  const float v51 = __fadd_rn(v48, v50);
  const float v52 = __fmul_rn(x[74], x[74]);
  const float v53 = __fmaf_rn(x[72], x[72], v52);
  const float v54 = __fmul_rn(x[78], x[78]);
  const float v55 = __fmaf_rn(x[76], x[76], v54);
  const float v56 = __fadd_rn(v53, v55);
  const float v57 = __fadd_rn(v51, v56);
  const float v58 = __fmul_rn(x[82], x[82]);
  const float v59 = __fmaf_rn(x[80], x[80], v58);
  const float v60 = __fmul_rn(x[86], x[86]);
  const float v61 = __fmaf_rn(x[84], x[84], v60);
  const float v62 = __fadd_rn(v59, v61);
  const float v63 = __fmul_rn(x[90], x[90]);
  const float v64 = __fmaf_rn(x[88], x[88], v63);
  const float v65 = __fmul_rn(x[94], x[94]);
  const float v66 = __fmaf_rn(x[92], x[92], v65);
  const float v67 = __fadd_rn(v64, v66);
  const float v68 = __fadd_rn(v62, v67);
  const float v69 = __fadd_rn(v57, v68);
  const float v70 = __fmul_rn(x[98], x[98]);
  const float v71 = __fmaf_rn(x[96], x[96], v70);
  const float v72 = __fmul_rn(x[102], x[102]);
  const float v73 = __fmaf_rn(x[100], x[100], v72);
  const float v74 = __fadd_rn(v71, v73);
  const float v75 = __fmul_rn(x[106], x[106]);
  const float v76 = __fmaf_rn(x[104], x[104], v75);
  const float v77 = __fmul_rn(x[110], x[110]);
  const float v78 = __fmaf_rn(x[108], x[108], v77);
  const float v79 = __fadd_rn(v76, v78);
  const float v80 = __fadd_rn(v74, v79);
  const float v81 = __fmul_rn(x[114], x[114]);
  const float v82 = __fmaf_rn(x[112], x[112], v81);
  const float v83 = __fmul_rn(x[118], x[118]);
  const float v84 = __fmaf_rn(x[116], x[116], v83);
  const float v85 = __fadd_rn(v82, v84);
  const float v86 = __fmul_rn(x[122], x[122]);
  const float v87 = __fmaf_rn(x[120], x[120], v86);
  const float v88 = __fmul_rn(x[126], x[126]);
  const float v89 = __fmaf_rn(x[124], x[124], v88);
  const float v90 = __fadd_rn(v87, v89);
  const float v91 = __fadd_rn(v85, v90);
  const float v92 = __fadd_rn(v80, v91);
  const float v93 = __fadd_rn(v69, v92);
  const float v94 = __fadd_rn(v46, v93);
  const float v95 = __fmul_rn(x[3], x[3]);
  const float v96 = __fmaf_rn(x[1], x[1], v95);
  const float v97 = __fmul_rn(x[7], x[7]);
  const float v98 = __fmaf_rn(x[5], x[5], v97);
  const float v99 = __fadd_rn(v96, v98);
  const float v100 = __fmul_rn(x[11], x[11]);
  const float v101 = __fmaf_rn(x[9], x[9], v100);
  const float v102 = __fmul_rn(x[15], x[15]);
  const float v103 = __fmaf_rn(x[13], x[13], v102);
  const float v104 = __fadd_rn(v101, v103);
  const float v105 = __fadd_rn(v99, v104);
  const float v106 = __fmul_rn(x[19], x[19]);
  const float v107 = __fmaf_rn(x[17], x[17], v106);
  const float v108 = __fmul_rn(x[23], x[23]);
  const float v109 = __fmaf_rn(x[21], x[21], v108);
  const float v110 = __fadd_rn(v107, v109);
  const float v111 = __fmul_rn(x[27], x[27]);
  const float v112 = __fmaf_rn(x[25], x[25], v111);
  const float v113 = __fmul_rn(x[31], x[31]);
  const float v114 = __fmaf_rn(x[29], x[29], v113);
  const float v115 = __fadd_rn(v112, v114);
  const float v116 = __fadd_rn(v110, v115);
  const float v117 = __fadd_rn(v105, v116);
  const float v118 = __fmul_rn(x[35], x[35]);
  const float v119 = __fmaf_rn(x[33], x[33], v118);
  const float v120 = __fmul_rn(x[39], x[39]);
  const float v121 = __fmaf_rn(x[37], x[37], v120);
  const float v122 = __fadd_rn(v119, v121);
  const float v123 = __fmul_rn(x[43], x[43]);
  const float v124 = __fmaf_rn(x[41], x[41], v123);
  const float v125 = __fmul_rn(x[47], x[47]);
  const float v126 = __fmaf_rn(x[45], x[45], v125);
  const float v127 = __fadd_rn(v124, v126);
  const float v128 = __fadd_rn(v122, v127);
  const float v129 = __fmul_rn(x[51], x[51]);
  const float v130 = __fmaf_rn(x[49], x[49], v129);
  const float v131 = __fmul_rn(x[55], x[55]);
  const float v132 = __fmaf_rn(x[53], x[53], v131);
  const float v133 = __fadd_rn(v130, v132);
  const float v134 = __fmul_rn(x[59], x[59]);
  const float v135 = __fmaf_rn(x[57], x[57], v134);
  const float v136 = __fmul_rn(x[63], x[63]);
  const float v137 = __fmaf_rn(x[61], x[61], v136);
  const float v138 = __fadd_rn(v135, v137);
  const float v139 = __fadd_rn(v133, v138);
  const float v140 = __fadd_rn(v128, v139);
  const float v141 = __fadd_rn(v117, v140);
  const float v142 = __fmul_rn(x[67], x[67]);
  const float v143 = __fmaf_rn(x[65], x[65], v142);
  const float v144 = __fmul_rn(x[71], x[71]);
  const float v145 = __fmaf_rn(x[69], x[69], v144);
  const float v146 = __fadd_rn(v143, v145);
  const float v147 = __fmul_rn(x[75], x[75]);
  const float v148 = __fmaf_rn(x[73], x[73], v147);
  const float v149 = __fmul_rn(x[79], x[79]);
  const float v150 = __fmaf_rn(x[77], x[77], v149);
  const float v151 = __fadd_rn(v148, v150);
  const float v152 = __fadd_rn(v146, v151);
  const float v153 = __fmul_rn(x[83], x[83]);
  const float v154 = __fmaf_rn(x[81], x[81], v153);
  const float v155 = __fmul_rn(x[87], x[87]);
  const float v156 = __fmaf_rn(x[85], x[85], v155);
  const float v157 = __fadd_rn(v154, v156);
  const float v158 = __fmul_rn(x[91], x[91]);
  const float v159 = __fmaf_rn(x[89], x[89], v158);
  const float v160 = __fmul_rn(x[95], x[95]);
  const float v161 = __fmaf_rn(x[93], x[93], v160);
  const float v162 = __fadd_rn(v159, v161);
  const float v163 = __fadd_rn(v157, v162);
  const float v164 = __fadd_rn(v152, v163);
  const float v165 = __fmul_rn(x[99], x[99]);
  const float v166 = __fmaf_rn(x[97], x[97], v165);
  const float v167 = __fmul_rn(x[103], x[103]);
  const float v168 = __fmaf_rn(x[101], x[101], v167);
  const float v169 = __fadd_rn(v166, v168);
  const float v170 = __fmul_rn(x[107], x[107]);
  const float v171 = __fmaf_rn(x[105], x[105], v170);
  const float v172 = __fmul_rn(x[111], x[111]);
  const float v173 = __fmaf_rn(x[109], x[109], v172);
  const float v174 = __fadd_rn(v171, v173);
  const float v175 = __fadd_rn(v169, v174);
  const float v176 = __fmul_rn(x[115], x[115]);
  const float v177 = __fmaf_rn(x[113], x[113], v176);
  const float v178 = __fmul_rn(x[119], x[119]);
  const float v179 = __fmaf_rn(x[117], x[117], v178);
  const float v180 = __fadd_rn(v177, v179);
  const float v181 = __fmul_rn(x[123], x[123]);
  const float v182 = __fmaf_rn(x[121], x[121], v181);
  const float v183 = __fmul_rn(x[127], x[127]);
  const float v184 = __fmaf_rn(x[125], x[125], v183);
  const float v185 = __fadd_rn(v182, v184);
  const float v186 = __fadd_rn(v180, v185);
  const float v187 = __fadd_rn(v175, v186);
  const float v188 = __fadd_rn(v164, v187);
  const float v189 = __fadd_rn(v141, v188);
  const float v190 = __fadd_rn(v94, v189);
  return v190;
}

__device__ unsigned long long cnt[8];
__device__ __forceinline__ uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ uint16_t rbf(uint32_t h, int mode) {
  const uint32_t m = mix(h);
  if (mode == 0) return (uint16_t)(((m & 1u) << 15) | ((((m >> 1) % 41u) + 107u) << 7) | ((m >> 8) & 127u));   // 2^-20 .. 2^20
  if (mode == 1) return (uint16_t)(((m & 1u) << 15) | ((((m >> 1) % 121u) + 67u) << 7) | ((m >> 8) & 127u));   // 2^-60 .. 2^60
  if (mode == 2) { uint16_t u = (uint16_t)m; if (((u >> 7) & 255u) == 255u) u &= 0xBFFFu; return u; }        // finite patterns
  return (m & 3u) ? 0 : (uint16_t)(((m & 1u) << 15) | ((((m >> 2) % 41u) + 107u) << 7) | ((m >> 9) & 127u));  // mostly zeros
}
__global__ void k(uint32_t base, int mode) {
  const uint32_t id = base + blockIdx.x * blockDim.x + threadIdx.x;
  uint4 q[16];
  float x[128];
  uint32_t h = mix(id * 2654435761u + 977u * (uint32_t)mode);
  for (int r = 0; r < 16; ++r) {
    uint32_t w[4];
    for (int t = 0; t < 4; ++t) {
      h = mix(h + 0x9e3779b9u);
      const uint16_t lo = rbf(h, mode), hi = rbf(h ^ 0x5bd1e995u, mode);
      w[t] = (uint32_t)lo | ((uint32_t)hi << 16);
      x[8 * r + 2 * t] = __uint_as_float((uint32_t)lo << 16);
      x[8 * r + 2 * t + 1] = __uint_as_float((uint32_t)hi << 16);
    }
    q[r] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  const float s90 = a::rt_sumsq(q), s120 = b::rt_sumsq(q);
  const float d90 = dag90(x), d120 = dag120(x);
  if (__float_as_uint(s90) != __float_as_uint(d90)) atomicAdd(&cnt[0], 1ull);
  if (__float_as_uint(s120) != __float_as_uint(d120)) atomicAdd(&cnt[1], 1ull);
  if (__float_as_uint(s90) != __float_as_uint(d120)) atomicAdd(&cnt[2], 1ull);   // control
  atomicAdd(&cnt[3], 1ull);
}
int main() {
  unsigned long long z[8] = {0};
  const char* names[4] = {"exp [-20, 20]", "exp [-60, 60]", "finite bit patterns", "mostly zeros"};
  int fail = 0;
  for (int mode = 0; mode < 4; ++mode) {
    cudaMemcpyToSymbol(cnt, z, sizeof(z));
    for (uint32_t b = 0; b < 4; ++b) k<<<(1u << 20) / 128, 128>>>(b << 20, mode);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error\n"); return 2; }
    unsigned long long c[8];
    cudaMemcpyFromSymbol(c, cnt, sizeof(c));
    printf("%-22s lanes %llu  T90 mismatches %llu  T120 mismatches %llu  control (90 tree vs 120 DAG) differs %llu  %s\n",
           names[mode], c[3], c[0], c[1], c[2], (c[0] || c[1]) ? "FAIL" : "PASS");
    fail |= (c[0] != 0) || (c[1] != 0) || (mode < 2 && c[2] == 0);
  }
  return fail;
}
