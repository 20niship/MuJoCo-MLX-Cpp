#pragma once
// MJMLX_SOLVER_ISLAND=1: 木ごとのブロックGauss-Seidel(双対PGS)。nv x nvの行列を持たず、1スレッド=1本の木で接触数に比例した仕事だけにする。
#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "solver.hpp"

namespace mjmlx::mkx_kernels {

constexpr int ISL_ND_MAX = 16;  // 木のdof数の上限(ローカル配列の大きさ)

struct IslandShape {
  int nt = 0, nd = 0;  // 木の数、木のdof数の最大
  int rs() const { return 28 + 3 * nd; }  // ヘッダ(vec4 x7) + 2側 x 3行 x nd個のfp16(=nd/2 float)
  int chs() const { return (nd * (nd + 1) / 2 + 3) & ~3; }  // 4の倍数(vec4アクセスの整列のため)
};
inline int island_env_stride(const IslandShape& s, int nrec) { return (nrec * s.rs() + s.nt * s.chs() + 2 * nrec + 3) & ~3; }
inline int island_scratch_floats(const IslandShape& s, int max_con, int nfl, int nlim, int neq) {
  const int nrec = max_con + nfl + nlim + neq;
  return island_env_stride(s, nrec);
}

inline mkx::fast::Kernel<> make_island_solver_kernel(const IslandShape& sh, int nb, int nv, int nq, float timestep, bool refsafe, float impratio, int iters, int nlim, int nfl, int neq, int max_con, int W, float omega = 1.0f, float tol = 0.0f, bool warm = false) {
  const int nd = sh.nd, nt = sh.nt, rs = sh.rs(), chs = sh.chs();
  const int nrec = max_con + nfl + nlim + neq;
  const int S_REC = 0, S_CHOL = nrec * rs, S_LST = S_CHOL + nt * chs;
  auto I = [](int x) { return std::to_string(x); };
  auto F = [](float x) { return detail_solver::solver_fmt_float(x) + "f"; };

  std::ostringstream h;
  h << "const int NV = " << nv << ";\nconst int NB = " << nb << ";\nconst int NQ = " << nq << ";\nconst int NT = " << nt << ";\nconst int ND = " << nd << ";\nconst int CHS = " << chs << ";\n"
    << "layout(std430, binding = " << (int)16 + 1 + (warm ? 1 : 0) << ") buffer BUF_scr4 { vec4 scr4[]; };\n"
    << "const int RS = " << rs << ";\nconst int WG = " << W << ";\nconst int MAX_CON = " << max_con << ";\nconst int NFL = " << nfl << ";\nconst int NLIM = " << nlim << ";\nconst int NEQ = " << neq << ";\n"
    << "const int NIT = " << iters << ";\nconst int S_REC = " << S_REC << ";\nconst int S_CHOL = " << S_CHOL << ";\nconst int S_LST = " << S_LST << ";\n"
    << "const int WSE = " << max_con * 8 << ";\n"
    << "const float TOL = " << F(tol) << ";\nconst float OMEGA = " << F(omega) << ";\nconst float IMPRATIO = " << F(impratio) << ";\nconst float TIMESTEP = " << F(timestep) << ";\n"
    // 質量行列ブロックのコレスキー(下三角パック、L(i,j)=L[i(i+1)/2+j])
    << R"GLSL(
// 記録(1拘束)のフィールド位置
const int R_J = 28;  // 記録 = vec4 x7のヘッダ + J1,M1,J2,M2(各3行 x ND)
// ヘッダ: [0]=KIND,T1,T2,OWN [1]=F.xyz,P0 [2]=FS.xyz,P1 [3]=AREF.xyz,P2 [4]=R.xyz,D1*32+N1 [5]=AI0..3 [6]=AI4,AI5,D2*32+N2,0
void chol_solve(in float L[CHS], int n, inout float y[ND]) {
    for (int i = 0; i < n; i++) { float s = y[i]; for (int k = 0; k < i; k++) s -= L[i*(i+1)/2+k]*y[k]; y[i] = s / L[i*(i+1)/2+i]; }
    for (int i = n-1; i >= 0; i--) { float s = y[i]; for (int k = i+1; k < n; k++) s -= L[k*(k+1)/2+i]*y[k]; y[i] = s / L[i*(i+1)/2+i]; }
}
void efc_kbi(float solref0, float solref1, float si0, float si1, float si2, float si3, float si4, float pos, out float k_val, out float b_val, out float imp_val) {
    float tc = solref0;
)GLSL"
    << (refsafe ? "" : "    tc = max(tc, 2.0f * TIMESTEP);\n")
    << R"GLSL(    float dmin = clamp(si0, 0.0001f, 0.9999f);
    float dmax_v = clamp(si1, 0.0001f, 0.9999f);
    float width_v = max(si2, 1e-12f);
    float mid_v = clamp(si3, 0.0001f, 0.9999f);
    float power_v = max(si4, 1.0f);
    k_val = (tc > 0.0) ? 1.0f/(dmax_v*dmax_v*tc*tc*solref1*solref1) : -tc/(dmax_v*dmax_v);
    b_val = (solref1 > 0.0) ? 2.0f/(dmax_v*tc) : -solref1/dmax_v;
    float x = abs(pos) / width_v;
    float y;
    if (x < mid_v) y = pow(x, power_v) / pow(mid_v, power_v - 1.0f);
    else y = 1.0f - pow(1.0f - x, power_v) / pow(1.0f - mid_v, power_v - 1.0f);
    imp_val = clamp(dmin + y * (dmax_v - dmin), dmin, dmax_v);
    if (x > 1.0f) imp_val = dmax_v;
}
shared float qsh[NV];
shared float s_cdof[NV*6];
shared float s_com[NB*3];
shared int s_cnt[NT+1];
shared int s_start[NT+1];
shared int s_cur[NT+1];
shared int s_chg[3];
)GLSL";
  std::string header = h.str();

  // 段2のGLSLを、dofの添字が全て定数になるよう展開して作る(動的添字の配列はローカルメモリに落ちて遅いため)
  // 段1: 木ごとにM^-1を作る(dofの添字を全て展開してレジスタ上で計算。nがNDに満たない分は単位行列で埋める)
  std::string mv_load;
  auto sym = [&](int i, int j) { return I(i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i); };
  // fp16のJの行(vec4 = 8個)を読む補助関数。dofの添字は全て展開する
  std::string helpers;
  {
    const int nq8 = nd / 8;
    const std::string NQ8 = I(nq8);
    std::string t = "float jrow(uint j4, int d0, int n) {\n float a = 0.0f;\n";
    for (int q = 0; q < nq8; q++) {
      t += " { vec4 v = scr4[j4 + " + I(q) + "u];\n";
      for (int c = 0; c < 4; c++) {
        const int i = 8 * q + 2 * c;
        t += "  { vec2 p = unpackHalf2x16(floatBitsToUint(v[" + I(c) + "]));\n   if (n > " + I(i) + ") a += p.x*qsh[d0+" + I(i) + "];\n   if (n > " + I(i + 1) + ") a += p.y*qsh[d0+" + I(i + 1) + "]; }\n";
      }
      t += " }\n";
    }
    t += " return a;\n}\n";
    t += "void apply_j(uint j4, int d0, int n, vec3 df, in float Mv[CHS]) {   // qsh[d0..] += M^-1 J^T df\n float g[ND];\n";
    for (int q = 0; q < nq8; q++) {
      t += " { vec4 v0 = scr4[j4 + " + I(q) + "u], v1 = scr4[j4 + " + I(nq8 + q) + "u], v2 = scr4[j4 + " + I(2 * nq8 + q) + "u];\n";
      for (int c = 0; c < 4; c++) {
        const int i = 8 * q + 2 * c;
        t += "  { vec2 a = unpackHalf2x16(floatBitsToUint(v0[" + I(c) + "])), b = unpackHalf2x16(floatBitsToUint(v1[" + I(c) + "])), e = unpackHalf2x16(floatBitsToUint(v2[" + I(c) + "]));\n";
        t += "   g[" + I(i) + "] = a.x*df.x + b.x*df.y + e.x*df.z; g[" + I(i + 1) + "] = a.y*df.x + b.y*df.y + e.y*df.z; }\n";
      }
      t += " }\n";
    }
    for (int i = 0; i < nd; i++) {
      t += " if (n > " + I(i) + ") qsh[d0+" + I(i) + "] += ";
      for (int j = 0; j < nd; j++) t += std::string(j ? " + " : "") + "Mv[" + sym(i, j) + "]*g[" + I(j) + "]";
      t += ";\n";
    }
    t += "}\n";
    t += "void acc_j(uint j4, vec3 f, inout float acc[ND]) {\n";
    for (int q = 0; q < nq8; q++) {
      t += " { vec4 v0 = scr4[j4 + " + I(q) + "u], v1 = scr4[j4 + " + I(nq8 + q) + "u], v2 = scr4[j4 + " + I(2 * nq8 + q) + "u];\n";
      for (int c = 0; c < 4; c++) {
        const int i = 8 * q + 2 * c;
        t += "  { vec2 a = unpackHalf2x16(floatBitsToUint(v0[" + I(c) + "])), b = unpackHalf2x16(floatBitsToUint(v1[" + I(c) + "])), e = unpackHalf2x16(floatBitsToUint(v2[" + I(c) + "]));\n";
        t += "   acc[" + I(i) + "] += a.x*f.x + b.x*f.y + e.x*f.z; acc[" + I(i + 1) + "] += a.y*f.x + b.y*f.y + e.y*f.z; }\n";
      }
      t += " }\n";
    }
    helpers = t + "}\n";
    // 木のM^-1(下三角パック)を記録領域から読む
    std::string m = "float Mv[CHS];\n { uint cb4 = (s_off + uint(S_CHOL + t*CHS)) >> 2;\n";
    for (int q = 0; q < sh.chs() / 4; q++) {
      m += "  { vec4 mv = scr4[cb4 + " + I(q) + "u];\n";
      for (int c = 0; c < 4 && 4 * q + c < nd * (nd + 1) / 2; c++) m += "   Mv[" + I(4 * q + c) + "] = mv[" + I(c) + "];\n";
      m += "  }\n";
    }
    mv_load = m + " }\n";
  }
  std::string stage1;
  {
    auto T = [&](int i, int j) { return I(i * (i + 1) / 2 + j); };
    std::string t = "for (int t = tid; t < NT; t += WG) {\n int d0 = int(isl_tab[t*3]), d1 = int(isl_tab[t*3+1]), bo = int(isl_tab[t*3+2]);\n int n = d1 - d0;\n float L[CHS], X[CHS], rd[ND];\n";
    for (int i = 0; i < nd; i++) for (int j = 0; j <= i; j++) t += "L[" + T(i, j) + "] = (n > " + I(i) + ") ? qM_in[uint(bo + " + T(i, j) + ")*NBATCH + bid] : " + (i == j ? "1.0f" : "0.0f") + ";\n";
    for (int i = 0; i < nd; i++) {
      for (int j = 0; j <= i; j++) {
        std::string e = "L[" + T(i, j) + "]";
        for (int k = 0; k < j; k++) e += " - L[" + T(i, k) + "]*L[" + T(j, k) + "]";
        if (i == j) t += "L[" + T(i, i) + "] = sqrt(max(" + e + ", 1e-12f)); rd[" + I(i) + "] = 1.0f / L[" + T(i, i) + "];\n";
        else t += "L[" + T(i, j) + "] = (" + e + ") * rd[" + I(j) + "];\n";
      }
    }
    // X = L^-1(下三角)
    for (int c = 0; c < nd; c++) {
      t += "X[" + T(c, c) + "] = rd[" + I(c) + "];\n";
      for (int i = c + 1; i < nd; i++) {
        std::string e;
        for (int k = c; k < i; k++) e += std::string(k > c ? " + " : "") + "L[" + T(i, k) + "]*X[" + T(k, c) + "]";
        t += "X[" + T(i, c) + "] = -(" + e + ") * rd[" + I(i) + "];\n";
      }
    }
    // M^-1 = X^T X(下三角パック) を記録領域へvec4で書き、qacc0 = M^-1 qfrc_smooth
    t += "float fs[ND];\n";
    for (int i = 0; i < nd; i++) t += "fs[" + I(i) + "] = (n > " + I(i) + ") ? qfrc_smooth_in[uint(d0+" + I(i) + ")*NBATCH + bid] : 0.0f;\n";
    t += "float Mv[CHS];\n";
    for (int i = 0; i < nd; i++) for (int j = 0; j <= i; j++) {
      std::string e;
      for (int k = i; k < nd; k++) e += std::string(k > i ? " + " : "") + "X[" + T(k, i) + "]*X[" + T(k, j) + "]";
      t += "Mv[" + T(i, j) + "] = " + e + ";\n";
    }
    t += "uint cb4 = (s_off + uint(S_CHOL + t*CHS)) >> 2;\n";
    const int chs = sh.chs();
    for (int q = 0; q < chs / 4; q++) {
      t += "scr4[cb4 + " + I(q) + "u] = vec4(";
      for (int c = 0; c < 4; c++) { int k = 4 * q + c; t += std::string(c ? "," : "") + (k < nd * (nd + 1) / 2 ? "Mv[" + I(k) + "]" : "0.0f"); }
      t += ");\n";
    }
    for (int i = 0; i < nd; i++) {
      std::string e;
      for (int j = 0; j < nd; j++) e += std::string(j ? " + " : "") + "Mv[" + I(i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i) + "]*fs[" + I(j) + "]";
      t += "if (n > " + I(i) + ") qsh[d0+" + I(i) + "] = " + e + ";\n";
    }
    stage1 = t + "}\n";
  }
  // warm start: 前stepの接触力(世界系)を、同じペア・近い接触点の接触の初期値にする。ws_in/ws_outはenvごとにMAX_CON個x8 float([ペア+1,点xyz,力xyz,(先頭のみ[7]=前stepの接触数)])
  std::string warm_load, warm_pre, warm_store;
  if (warm) {
    warm_load = R"GLSL(
            {
                int np = min(int(ws_in[bid*uint(WSE) + 7u]), MAX_CON);
                float pid1 = contact_data_in[cio+7] + 1.0f;
                int j = np > 0 ? u % np : 0;
                for (int k = 0; k < np; k++) {
                    uint wo = bid*uint(WSE) + uint(j*8);
                    if (ws_in[wo] == pid1) {
                        vec3 dp = vec3(ws_in[wo+1u], ws_in[wo+2u], ws_in[wo+3u]) - cp;
                        if (dot(dp, dp) < 1e-4f) {
                            vec3 fw = vec3(ws_in[wo+4u], ws_in[wo+5u], ws_in[wo+6u]);
                            f0 = vec3(dot(fw, nn), dot(fw, tt1), dot(fw, tt2));
                            break;
                        }
                    }
                    if (++j >= np) j = 0;
                }
                if (f0.x <= 0.0f) f0 = vec3(0.0f);
                else if (cone) { float sc = length(vec2(f0.y / pr0, f0.z / pr1)); if (sc > f0.x) { float kk = f0.x / sc; f0.y *= kk; f0.z *= kk; } }
                else f0 = vec3(f0.x, 0.0f, 0.0f);
            }
)GLSL";
    warm_pre = R"GLSL(
for (int t = tid; t < NT; t += WG) {
    int a = s_start[t], b = s_start[t+1];
    if (a == b) continue;
)GLSL" + mv_load + R"GLSL(
    for (int e = a; e < b; e++) {
        int ent = int(SC(LSTB + uint(e)));
        int u = ent >> 1, sd = ent & 1;
        uint r4 = RECB(REC_OF(u)) >> 2;
        if (sd != int(scr4[r4].w)) continue;
        vec3 f = scr4[r4+1].xyz;
        if (f.x == 0.0f) continue;
        int dn = int(sd == 0 ? scr4[r4+4].w : scr4[r4+6].z);
        apply_j(r4 + uint((R_J + (sd == 0 ? 0 : 3*ND/2)) >> 2), dn >> 5, dn & 31, f, Mv);
    }
}
)GLSL";
    warm_store = R"GLSL(
for (int u = tid; u < ncon; u += WG) {
    int cio = int(bid) * MAX_CON * 8 + u * 8;
    uint r4 = RECB(u) >> 2;
    uint wo = bid*uint(WSE) + uint(u*8);
    if (scr4[r4].x > 0.5f) {
        vec3 nn = vec3(contact_data_in[cio+3], contact_data_in[cio+4], contact_data_in[cio+5]);
        vec3 tt1;
        if (abs(nn.z) < 0.999f) tt1 = cross(nn, vec3(0,0,1)); else tt1 = cross(nn, vec3(0,1,0));
        float tl = length(tt1); tt1 = tl > 1e-12f ? tt1 / tl : vec3(0,0,1);
        vec3 tt2 = cross(nn, tt1);
        vec3 f = scr4[r4+1].xyz;
        vec3 fw = f.x*nn + f.y*tt1 + f.z*tt2;
        ws_out[wo] = contact_data_in[cio+7] + 1.0f;
        ws_out[wo+1u] = contact_data_in[cio]; ws_out[wo+2u] = contact_data_in[cio+1]; ws_out[wo+3u] = contact_data_in[cio+2];
        ws_out[wo+4u] = fw.x; ws_out[wo+5u] = fw.y; ws_out[wo+6u] = fw.z;
    } else ws_out[wo] = 0.0f;
}
if (tid == 0) ws_out[bid*uint(WSE) + 7u] = float(ncon);
)GLSL";
  }
  std::string stage2;
  {
    // 側sdのJ(配列J、tr/nは定義済み)から J M^-1 を作り、Aへ足し込み、記録へJとMを書く
    auto jm = [&](int sd) {
      std::string t = "{ uint cbm = s_off + uint(S_CHOL + tr*CHS);\n float Mi[CHS];\n float M[3*ND];\n";
      for (int q = 0; q < sh.chs() / 4; q++) {
        t += "{ vec4 mv = scr4[(cbm >> 2) + " + I(q) + "u];\n";
        for (int c = 0; c < 4 && 4 * q + c < nd * (nd + 1) / 2; c++) t += "Mi[" + I(4 * q + c) + "] = mv[" + I(c) + "];\n";
        t += "}\n";
      }
      for (int k = 0; k < 3; k++) for (int i = 0; i < nd; i++) {
        t += "M[" + I(k * nd + i) + "] = ";
        for (int j = 0; j < nd; j++) t += std::string(j ? " + " : "") + "Mi[" + sym(i, j) + "]*J[" + I(k * nd + j) + "]";
        t += ";\n";
      }
      for (int k = 0; k < 3; k++) for (int q = 0; q < nd / 8; q++) {  // Jはfp16で2個ずつuintにパックし、vec4(=8個)でまとめて書く(1スレッドが別々の記録へ書くので、命令数=メモリ処理の数が律速)
        std::string j4 = "vec4(";
        for (int c = 0; c < 4; c++) { const int b0 = k * nd + 8 * q + 2 * c; j4 += std::string(c ? "," : "") + "uintBitsToFloat(packHalf2x16(vec2(J[" + I(b0) + "], J[" + I(b0 + 1) + "])))"; }
        t += "scr4[(rb + uint(R_J + " + I(sd * 3 * nd / 2 + k * nd / 2 + 4 * q) + ")) >> 2] = " + j4 + ");\n";
      }
      for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) {
        t += "A[" + I(k * 3 + l) + "] += ";
        for (int i = 0; i < nd; i++) t += std::string(i ? " + " : "") + "J[" + I(k * nd + i) + "]*M[" + I(l * nd + i) + "]";
        t += ";\n";
      }
      return t + "}\n";
    };
    // 1自由度の拘束: J(1行目)=cond(i)式、他の行は0
    auto single = [&](const std::string& expr) {
      std::string t = "{ int tr = tr1, n = n1; float J[3*ND];\n";
      for (int i = 0; i < nd; i++) { std::string e = expr; for (size_t p; (p = e.find("$i")) != std::string::npos;) e.replace(p, 2, I(i)); t += "J[" + I(i) + "] = (" + e + ");\n"; }
      for (int i = nd; i < 3 * nd; i++) t += "J[" + I(i) + "] = 0.0f;\n";
      return t + jm(0) + "}\n";
    };
    std::ostringstream c;
    c << R"GLSL(
    if (u < ncon) {
        int cio = int(bid) * MAX_CON * 8 + u * 8;
        vec3 cp = vec3(contact_data_in[cio], contact_data_in[cio+1], contact_data_in[cio+2]);
        vec3 nn = vec3(contact_data_in[cio+3], contact_data_in[cio+4], contact_data_in[cio+5]);
        float c_dist = contact_data_in[cio+6];
        int pp = int(contact_data_in[cio+7]) * 18;
        int body1 = int(pair_props[pp]), body2 = int(pair_props[pp+1]);
        int condim = int(pair_props[pp+2]);
        float margin = pair_props[pp+3];
        if (c_dist < margin) {
            float fri0 = pair_props[pp+4], fri1 = pair_props[pp+5];
            float pos = c_dist - margin;
            float k_val, b_val, imp_val;
            efc_kbi(pair_props[pp+9], pair_props[pp+10], pair_props[pp+11], pair_props[pp+12], pair_props[pp+13], pair_props[pp+14], pair_props[pp+15], pos, k_val, b_val, imp_val);
            float invw_t = pair_props[pp+16];
            vec3 tt1;
            if (abs(nn.z) < 0.999f) tt1 = cross(nn, vec3(0,0,1)); else tt1 = cross(nn, vec3(0,1,0));
            float tl = length(tt1); tt1 = tl > 1e-12f ? tt1 / tl : vec3(0,0,1);
            vec3 tt2 = cross(nn, tt1);
            bool cone = (condim >= 3 && fri0 > 1e-5f);
            tr1 = TBODY(body1); tr2 = TBODY(body2);
            float jd0 = 0.0f, jd1 = 0.0f, jd2 = 0.0f;
)GLSL";
    for (int sd = 0; sd < 2; sd++) {
      const std::string S = I(sd + 1);
      c << "            if (tr" << S << " >= 0) {\n"
        << "                int tr = tr" << S << ", body = body" << S << ";\n"
        << "                const float sg = " << (sd == 0 ? "-1.0f" : "1.0f") << ";\n"
        << "                int d0 = int(isl_tab[tr*3]), n = int(isl_tab[tr*3+1]) - d0;\n"
        << "                e" << S << " = d0; n" << S << " = n;\n"
        << "                int rid = int(body_rootid_buf[body]);\n"
        << "                vec3 o = cp - vec3(s_com[rid*3], s_com[rid*3+1], s_com[rid*3+2]);\n"
        << "                float J[3*ND];\n";
      for (int i = 0; i < nd; i++) {
        c << "                J[" << i << "] = 0.0f; J[" << nd + i << "] = 0.0f; J[" << 2 * nd + i << "] = 0.0f;\n"
          << "                if (n > " << i << " && body_dof_masks_buf[body*NV+d0+" << i << "] > 0.5f) {\n"
          << "                    int di = d0 + " << i << ";\n"
          << "                    vec3 a = vec3(s_cdof[di*6], s_cdof[di*6+1], s_cdof[di*6+2]);\n"
          << "                    vec3 l = vec3(s_cdof[di*6+3], s_cdof[di*6+4], s_cdof[di*6+5]);\n"
          << "                    vec3 jp = sg * (l + cross(a, o));\n"
          << "                    float j0 = dot(nn, jp), j1 = dot(tt1, jp), j2 = dot(tt2, jp);\n"
          << "                    J[" << i << "] = j0; J[" << nd + i << "] = j1; J[" << 2 * nd + i << "] = j2;\n"
          << "                    float qv = qvel_in[int(bid)*NV + di];\n"
          << "                    jd0 += j0*qv; jd1 += j1*qv; jd2 += j2*qv;\n"
          << "                }\n";
      }
      c << jm(sd) << "            }\n";
    }
    c << R"GLSL(            kind = cone ? 1 : 3;
            aref0 = -b_val*jd0 - k_val*imp_val*pos;
            float r_n = max(invw_t*(1.0f-imp_val)/imp_val, 1e-12f);
            R0 = r_n;
            if (cone) {
                float s2 = max(fri1, 1e-5f);
                aref1 = -b_val*jd1; aref2 = -b_val*jd2;
                R1 = r_n / IMPRATIO; R2 = R1 * (fri0*fri0)/(s2*s2);
                pr0 = fri0; pr1 = s2;
            }
)GLSL" << warm_load << R"GLSL(
        }
    } else {
        int q = u - ncon;
        if (q < NFL) {
            int fp = q * 10;
            int dof = int(fric_tab[fp]);
            float fl = fric_tab[fp+1];
            float k_f, b_f, imp_f;
            efc_kbi(fric_tab[fp+2], fric_tab[fp+3], fric_tab[fp+4], fric_tab[fp+5], fric_tab[fp+6], fric_tab[fp+7], fric_tab[fp+8], 0.0f, k_f, b_f, imp_f);
            tr1 = TDOF(dof);
            e1 = int(isl_tab[tr1*3]); n1 = int(isl_tab[tr1*3+1]) - e1;
)GLSL"
      << single("dof - e1 == $i ? 1.0f : 0.0f") << R"GLSL(
            R0 = max(fric_tab[fp+9] * (1.0f - imp_f) / imp_f, 1e-12f);
            aref0 = -b_f * qvel_in[int(bid)*NV + dof];
            pr2 = fl;
            kind = 2;
        } else if (q >= NFL + NLIM) {
            int ep = (q - NFL - NLIM) * 21;
            int d1 = int(eq_tab[ep]), d2 = int(eq_tab[ep+1]);
            float poly = eq_tab[ep+6], dpoly = 0.0f;
            if (d2 >= 0) {
                float x = qpos_in[int(bid)*NQ + int(eq_tab[ep+3])] - eq_tab[ep+5];
                poly = eq_tab[ep+6] + x*(eq_tab[ep+7] + x*(eq_tab[ep+8] + x*(eq_tab[ep+9] + x*eq_tab[ep+10])));
                dpoly = eq_tab[ep+7] + x*(2.0f*eq_tab[ep+8] + x*(3.0f*eq_tab[ep+9] + x*4.0f*eq_tab[ep+10]));
            }
            float pos = qpos_in[int(bid)*NQ + int(eq_tab[ep+2])] - eq_tab[ep+4] - poly;
            float vel = qvel_in[int(bid)*NV + d1] - ((d2 >= 0) ? dpoly * qvel_in[int(bid)*NV + d2] : 0.0f);
            float k_e, b_e, imp_e;
            efc_kbi(eq_tab[ep+11], eq_tab[ep+12], eq_tab[ep+13], eq_tab[ep+14], eq_tab[ep+15], eq_tab[ep+16], eq_tab[ep+17], pos, k_e, b_e, imp_e);
            tr1 = TDOF(d1);
            e1 = int(isl_tab[tr1*3]); n1 = int(isl_tab[tr1*3+1]) - e1;
)GLSL"
      << single("d1 - e1 == $i ? 1.0f : ((d2 >= 0 && d2 - e1 == $i) ? -dpoly : 0.0f)") << R"GLSL(
            R0 = max(eq_tab[ep+18] * (1.0f - imp_e) / imp_e, 1e-12f);
            aref0 = -b_e * vel - k_e * imp_e * pos;
            kind = 4;
        } else {
            int li = q - NFL;
            int lp = li * 13;
            int dof = int(lim_tab[lp]);
            int qa = int(lim_tab[lp+1]);
            float qv_j = qpos_in[int(bid)*NQ + qa];
            float dist_lo = qv_j - lim_tab[lp+2];
            float dist_hi = lim_tab[lp+3] - qv_j;
            float pos = min(dist_lo, dist_hi) - lim_tab[lp+4];
            if (pos < 0.0f) {
                float sgn = (dist_lo < dist_hi) ? 1.0f : -1.0f;
                float k_l, b_l, imp_l;
                efc_kbi(lim_tab[lp+5], lim_tab[lp+6], lim_tab[lp+7], lim_tab[lp+8], lim_tab[lp+9], lim_tab[lp+10], lim_tab[lp+11], pos, k_l, b_l, imp_l);
                tr1 = TDOF(dof);
                e1 = int(isl_tab[tr1*3]); n1 = int(isl_tab[tr1*3+1]) - e1;
)GLSL"
      << single("dof - e1 == $i ? sgn : 0.0f") << R"GLSL(
                R0 = max(lim_tab[lp+12] * (1.0f - imp_l) / imp_l, 1e-12f);
                aref0 = -b_l * (sgn * qvel_in[int(bid)*NV + dof]) - k_l * imp_l * pos;
                kind = 3;
            }
        }
    }
    if (kind == 0) continue;
)GLSL";
    stage2 = c.str();
  }


  std::ostringstream s;
  s << R"GLSL(
uint bid = gl_WorkGroupID.x;
uint NBATCH = gl_NumWorkGroups.x;
int tid = int(gl_LocalInvocationID.x);
)GLSL"
    << "uint s_off = bid * uint(" << island_env_stride(sh, nrec) << ");\n"
    << R"GLSL(
#define SC(i) solver_scratch[(i)]
#define RECB(r) (s_off + uint((r)*RS))
#define LSTB (s_off + uint(S_LST))
#define TBODY(b) int(isl_tab[3*NT + (b)])
#define TDOF(d) int(isl_tab[3*NT + NB + (d)])
int ncon = min(int(contact_count_in[bid]), MAX_CON);
int nrec_u = ncon + NFL + NLIM + NEQ;   // 処理する記録の数(uの番号: u<nconは接触、以降はfrictionloss, limit)
#define REC_OF(u) ((u) < ncon ? (u) : MAX_CON + ((u) - ncon))
// ---- 段1: 木ごとにコレスキー、qacc0 = M^-1 qfrc_smooth ----
)GLSL" << stage1 << R"GLSL(
// 接触のJ作りで何度も読むcdof/subtree_comを、envごとに共有メモリへ(SoAなので1スレッド1要素ずつ読むと1要素ごとに1メモリ処理になる)
for (int k = tid; k < NV*6; k += WG) s_cdof[k] = cdof_in[uint(k)*NBATCH + bid];
for (int k = tid; k < NB*3; k += WG) s_com[k] = subtree_com_in[uint(k)*NBATCH + bid];
for (int t = tid; t <= NT; t += WG) { s_cnt[t] = 0; s_cur[t] = 0; }
if (tid < 3) s_chg[tid] = 0;
barrier(); memoryBarrierBuffer();

// ---- 段2: 拘束の記録を作る(スレッド=拘束) ----
for (int u = tid; u < nrec_u; u += WG) {
    int r = REC_OF(u);
    uint rb = RECB(r);
    scr4[rb >> 2] = vec4(0.0f);
    // 記録の入力(2つの側)。Jは側ごとにレジスタ上(添字は全て定数に展開)で作り、J M^-1とAへの足し込み、記録への書き込みまで済ませる
    int tr1 = -1, tr2 = -1, e1 = 0, e2 = 0, n1 = 0, n2 = 0;
    int kind = 0;
    float aref0 = 0.0f, aref1 = 0.0f, aref2 = 0.0f;
    float R0 = 0.0f, R1 = 0.0f, R2 = 0.0f;
    float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f;
    vec3 f0 = vec3(0.0f);
    float A[9];
    for (int i = 0; i < 9; i++) A[i] = 0.0f;
)GLSL" << stage2 << R"GLSL(
    float ai[6];
    if (kind == 1) {
        A[0] += R0; A[4] += R1; A[8] += R2;
        float a00 = A[0], a01 = 0.5f*(A[1]+A[3]), a02 = 0.5f*(A[2]+A[6]), a11 = A[4], a12 = 0.5f*(A[5]+A[7]), a22 = A[8];
        float c00 = a11*a22 - a12*a12, c01 = a02*a12 - a01*a22, c02 = a01*a12 - a02*a11;
        float det = a00*c00 + a01*c01 + a02*c02;
        float id = 1.0f / det;
        ai[0] = c00*id; ai[1] = c01*id; ai[2] = c02*id;
        ai[3] = (a00*a22 - a02*a02)*id; ai[4] = (a01*a02 - a00*a12)*id; ai[5] = (a00*a11 - a01*a01)*id;
    } else {
        ai[0] = 1.0f / (A[0] + R0); ai[1] = 0.0f; ai[2] = 0.0f; ai[3] = 0.0f; ai[4] = 0.0f; ai[5] = 0.0f;
    }
    uint r4 = rb >> 2;
    scr4[r4+1] = vec4(f0, pr0);
    scr4[r4+2] = vec4(0.0f, 0.0f, 0.0f, pr1);
    scr4[r4+3] = vec4(aref0, aref1, aref2, pr2);
    scr4[r4+4] = vec4(R0, R1, R2, float(e1*32 + n1));
    scr4[r4+5] = vec4(ai[0], ai[1], ai[2], ai[3]);
    scr4[r4+6] = vec4(ai[4], ai[5], float(e2*32 + n2), 0.0f);
    scr4[r4] = vec4(float(kind), float(tr1), float(tr2), (tr1 >= tr2) ? 0.0f : 1.0f);
    if (tr1 >= 0) atomicAdd(s_cnt[tr1], 1);
    if (tr2 >= 0) atomicAdd(s_cnt[tr2], 1);
}
barrier(); memoryBarrierBuffer();

// ---- 段3: 木ごとの拘束リスト(拘束番号の昇順で決定的) ----
if (tid == 0) { int acc = 0; for (int t = 0; t < NT; t++) { s_start[t] = acc; acc += s_cnt[t]; } s_start[NT] = acc; }
barrier();
for (int u = tid; u < nrec_u; u += WG) {
    int r = REC_OF(u);
    uint rb = RECB(r);
    vec4 h0 = scr4[rb >> 2];
    if (h0.x < 0.5f) continue;
    int tr1 = int(h0.y), tr2 = int(h0.z);
    if (tr1 >= 0) { int p = atomicAdd(s_cur[tr1], 1); SC(LSTB + uint(s_start[tr1] + p)) = float(u*2); }
    if (tr2 >= 0) { int p = atomicAdd(s_cur[tr2], 1); SC(LSTB + uint(s_start[tr2] + p)) = float(u*2+1); }
}
barrier(); memoryBarrierBuffer();
for (int t = tid; t < NT; t += WG) {
    int a = s_start[t], b = s_start[t+1];
    for (int i = a+1; i < b; i++) { float v = SC(LSTB + uint(i)); int j = i-1; while (j >= a && SC(LSTB + uint(j)) > v) { SC(LSTB + uint(j+1)) = SC(LSTB + uint(j)); j--; } SC(LSTB + uint(j+1)) = v; }
}
barrier(); memoryBarrierBuffer();

// ---- 段4: PGS反復 ----
)GLSL" << warm_pre << R"GLSL(
for (int it = 0; it < NIT; it++) {
    float chg = 0.0f;
    if (tid == 0) s_chg[(it+1)%3] = 0;  // 次の反復の変化量。3つ回して、前の反復の判定読みと衝突しないようにする
    for (int t = tid; t < NT; t += WG) {
        int a = s_start[t], b = s_start[t+1];
        if (a == b) continue;
)GLSL" << mv_load << R"GLSL(
        // 相手側が更新した力の差分を取り込む(非持ち主の側)/持ち主の拘束を更新(持ち主の側)を、リスト順の1回の走査で行う
        for (int e = a; e < b; e++) {
            int ent = int(SC(LSTB + uint(e)));
            int u = ent >> 1, sd = ent & 1;
            uint r4 = RECB(REC_OF(u)) >> 2;
            vec4 h0 = scr4[r4];
            if (sd != int(h0.w)) {
                vec4 h1 = scr4[r4+1];
                vec4 h2 = scr4[r4+2];
                vec3 df = h1.xyz - h2.xyz;
                if (df.x != 0.0f || df.y != 0.0f || df.z != 0.0f) {
                    scr4[r4+2] = vec4(h1.xyz, h2.w);
                    int dn = int(sd == 0 ? scr4[r4+4].w : scr4[r4+6].z);
                    apply_j(r4 + uint((R_J + (sd == 0 ? 0 : 3*ND/2)) >> 2), dn >> 5, dn & 31, df, Mv);
                }
                continue;
            }
            // 持ち主の拘束を更新
            vec4 h1 = scr4[r4+1], h2 = scr4[r4+2], h3 = scr4[r4+3], h4 = scr4[r4+4], h5 = scr4[r4+5], h6 = scr4[r4+6];
            int kind = int(h0.x);
            int d1 = int(h4.w) >> 5, n1 = int(h4.w) & 31, d2 = int(h6.z) >> 5, n2 = int(h6.z) & 31;
            uint jb1 = r4 + uint(R_J >> 2), jb2 = r4 + uint((R_J + 3*ND/2) >> 2);
            vec3 jar = -h3.xyz;
            int nk = (kind == 1) ? 3 : 1;
            for (int k = 0; k < nk; k++) {
                float a1 = 0.0f;
                if (n1 > 0) a1 += jrow(jb1 + uint(k*(ND/8)), d1, n1);
                if (n2 > 0) a1 += jrow(jb2 + uint(k*(ND/8)), d2, n2);
                jar[k] += a1;
            }
            vec3 f = h1.xyz;
            vec3 fn;
            if (kind == 1) {
                vec3 g = jar + h4.xyz * f;
                fn = f - vec3(h5.x*g.x + h5.y*g.y + h5.z*g.z, h5.y*g.x + h5.w*g.y + h6.x*g.z, h5.z*g.x + h6.x*g.y + h6.y*g.z);
                if (fn.x <= 0.0f) fn = vec3(0.0f);
                else {
                    float sc = length(vec2(fn.y / h1.w, fn.z / h2.w));
                    if (sc > fn.x) { float kk = fn.x / sc; fn.y *= kk; fn.z *= kk; }
                }
            } else {
                float g = jar.x + h4.x * f.x;
                float v = f.x - h5.x * g;
                if (kind == 2) { float fl = h3.w; v = clamp(v, -fl, fl); } else if (kind == 3) v = max(v, 0.0f);
                fn = vec3(v, 0.0f, 0.0f);
            }
            if (h0.y > -0.5f && h0.z > -0.5f) fn = f + OMEGA * (fn - f);
            vec3 dlt = fn - f;
            chg = max(chg, max(abs(dlt.x), max(abs(dlt.y), abs(dlt.z))));
            scr4[r4+1] = vec4(fn, h1.w);
            if (sd == 0) apply_j(jb1, d1, n1, dlt, Mv);
            else apply_j(jb2, d2, n2, dlt, Mv);
        }
    }
    if (TOL > 0.0f) atomicMax(s_chg[it%3], floatBitsToInt(chg));
    barrier(); memoryBarrierBuffer();
    if (TOL > 0.0f && it >= 1 && intBitsToFloat(s_chg[it%3]) < TOL) break;  // 全木で力がほぼ動かなくなったら打ち切る(envごとに判断。接触の少ないenvは早く終わる)
}

// ---- 段5: 出力 qfrc_constraint = J^T f ----
for (int t = tid; t < NT; t += WG) {
    int d0 = int(isl_tab[t*3]), n = int(isl_tab[t*3+1]) - d0;
    int a = s_start[t], b = s_start[t+1];
    float acc[ND];
    for (int i = 0; i < ND; i++) acc[i] = 0.0f;
    for (int e = a; e < b; e++) {
        int ent = int(SC(LSTB + uint(e)));
        int u = ent >> 1, sd = ent & 1;
        uint r4 = RECB(REC_OF(u)) >> 2;
        vec3 f = scr4[r4+1].xyz;
        acc_j(r4 + uint((R_J + (sd == 0 ? 0 : 3*ND/2)) >> 2), f, acc);
    }
    for (int i = 0; i < n; i++) {
        qfrc_constraint_out[int(bid)*NV + d0 + i] = acc[i];
        qacc_out[uint(d0+i)*NBATCH + bid] = qsh[d0+i];
    }
}
for (int u = tid; u < ncon; u += WG) {
    uint r4 = RECB(u) >> 2;
    contact_fn_out[bid * uint(MAX_CON) + uint(u)] = scr4[r4].x > 0.5f ? scr4[r4+1].x : 0.0f;
}
if (tid == 0) overflow_out[bid] = 0.0f;
)GLSL" << warm_store;
  std::string body = s.str();
  std::vector<std::string> in_names = {"qM_in", "qfrc_smooth_in", "cdof_in", "subtree_com_in", "qvel_in", "contact_data_in", "contact_count_in", "pair_props", "body_dof_masks_buf", "body_rootid_buf", "qpos_in", "lim_tab", "fric_tab", "eq_tab", "mtab", "isl_tab"};
  if (warm) in_names.push_back("ws_in");
  std::vector<std::string> out_names = {"qfrc_constraint_out", "solver_scratch", "contact_fn_out", "qacc_out", "overflow_out"};
  if (warm) out_names.push_back("ws_out");
  return mkx::fast::compute_kernel("mjmlx_island_solver", in_names, out_names, body, header + helpers);
}

}  // namespace mjmlx::mkx_kernels
