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
  int rs() const { return 32 + 12 * nd; }
  int chs() const { return nd * (nd + 1) / 2; }
};
inline int island_scratch_floats(const IslandShape& s, int max_con, int nfl, int nlim, int neq) {
  const int nrec = max_con + nfl + nlim + neq;
  return nrec * s.rs() + s.nt * s.chs() + 2 * nrec;
}

inline mkx::fast::Kernel<> make_island_solver_kernel(const IslandShape& sh, int nb, int nv, int nq, float timestep, bool refsafe, float impratio, int iters, int nlim, int nfl, int neq, int max_con, int W, float omega = 1.0f, float tol = 0.0f) {
  const int nd = sh.nd, nt = sh.nt, rs = sh.rs(), chs = sh.chs();
  const int nrec = max_con + nfl + nlim + neq;
  const int S_REC = 0, S_CHOL = nrec * rs, S_LST = S_CHOL + nt * chs;
  auto I = [](int x) { return std::to_string(x); };
  auto F = [](float x) { return detail_solver::solver_fmt_float(x) + "f"; };

  std::ostringstream h;
  h << "const int NV = " << nv << ";\nconst int NB = " << nb << ";\nconst int NQ = " << nq << ";\nconst int NT = " << nt << ";\nconst int ND = " << nd << ";\nconst int CHS = " << chs << ";\n"
    << "const int RS = " << rs << ";\nconst int WG = " << W << ";\nconst int MAX_CON = " << max_con << ";\nconst int NFL = " << nfl << ";\nconst int NLIM = " << nlim << ";\nconst int NEQ = " << neq << ";\n"
    << "const int NIT = " << iters << ";\nconst int S_REC = " << S_REC << ";\nconst int S_CHOL = " << S_CHOL << ";\nconst int S_LST = " << S_LST << ";\n"
    << "const float TOL = " << F(tol) << ";\nconst float OMEGA = " << F(omega) << ";\nconst float IMPRATIO = " << F(impratio) << ";\nconst float TIMESTEP = " << F(timestep) << ";\n"
    // 質量行列ブロックのコレスキー(下三角パック、L(i,j)=L[i(i+1)/2+j])
    << R"GLSL(
// 記録(1拘束)のフィールド位置
const int R_KIND = 0, R_T1 = 1, R_T2 = 2, R_OWN = 3, R_F = 4, R_FS = 7, R_AREF = 10, R_R = 13, R_AI = 16, R_P = 22, R_D1 = 25, R_D2 = 26, R_N1 = 27, R_N2 = 28, R_J = 32;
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
shared int s_cnt[NT+1];
shared int s_start[NT+1];
shared int s_cur[NT+1];
shared int s_chg[3];
)GLSL";
  std::string header = h.str();

  std::ostringstream s;
  s << R"GLSL(
uint bid = gl_WorkGroupID.x;
uint NBATCH = gl_NumWorkGroups.x;
int tid = int(gl_LocalInvocationID.x);
)GLSL"
    << "uint s_off = bid * uint(" << (S_LST + 2 * nrec) << ");\n"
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
for (int t = tid; t < NT; t += WG) {
    int d0 = int(isl_tab[t*3]), d1 = int(isl_tab[t*3+1]), bo = int(isl_tab[t*3+2]);
    int n = d1 - d0;
    float L[CHS];
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) L[i*(i+1)/2+j] = qM_in[uint(bo + i*(i+1)/2 + j)*NBATCH + bid];
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
        float sm = L[i*(i+1)/2+j];
        for (int k = 0; k < j; k++) sm -= L[i*(i+1)/2+k]*L[j*(j+1)/2+k];
        if (i == j) L[i*(i+1)/2+i] = sqrt(max(sm, 1e-12f)); else L[i*(i+1)/2+j] = sm / L[j*(j+1)/2+j];
    }
    uint cb = s_off + uint(S_CHOL + t*CHS);
    for (int k = 0; k < n*(n+1)/2; k++) SC(cb + uint(k)) = L[k];
    float y[ND];
    for (int i = 0; i < n; i++) y[i] = qfrc_smooth_in[uint(d0+i)*NBATCH + bid];
    chol_solve(L, n, y);
    for (int i = 0; i < n; i++) qsh[d0+i] = y[i];
}
for (int t = tid; t <= NT; t += WG) { s_cnt[t] = 0; s_cur[t] = 0; }
if (tid < 3) s_chg[tid] = 0;
barrier(); memoryBarrierBuffer();

// ---- 段2: 拘束の記録を作る(スレッド=拘束) ----
for (int u = tid; u < nrec_u; u += WG) {
    int r = REC_OF(u);
    uint rb = RECB(r);
    SC(rb + uint(R_KIND)) = 0.0f;
    // 記録の入力(2つの側): 木のdof範囲d0/本数n、J(3行 x ND)
    float J1[3*ND], J2[3*ND], M1[3*ND], M2[3*ND];
    for (int i = 0; i < 3*ND; i++) { J1[i] = 0.0f; J2[i] = 0.0f; M1[i] = 0.0f; M2[i] = 0.0f; }
    int tr1 = -1, tr2 = -1, e1 = 0, e2 = 0, n1 = 0, n2 = 0;
    int kind = 0;
    float aref0 = 0.0f, aref1 = 0.0f, aref2 = 0.0f;
    float R0 = 0.0f, R1 = 0.0f, R2 = 0.0f;
    float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f;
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
            for (int sd = 0; sd < 2; sd++) {
                int body = sd == 0 ? body1 : body2;
                int tr = sd == 0 ? tr1 : tr2;
                float sg = sd == 0 ? -1.0f : 1.0f;
                if (tr < 0) continue;
                int d0 = int(isl_tab[tr*3]), nn_ = int(isl_tab[tr*3+1]) - d0;
                int rid = int(body_rootid_buf[body]);
                vec3 o = cp - vec3(subtree_com_in[uint(rid*3)*NBATCH+bid], subtree_com_in[uint(rid*3+1)*NBATCH+bid], subtree_com_in[uint(rid*3+2)*NBATCH+bid]);
                if (sd == 0) { e1 = d0; n1 = nn_; } else { e2 = d0; n2 = nn_; }
                for (int i = 0; i < nn_; i++) {
                    int di = d0 + i;
                    if (body_dof_masks_buf[body*NV+di] < 0.5f) continue;
                    vec3 a = vec3(cdof_in[uint(di*6)*NBATCH+bid], cdof_in[uint(di*6+1)*NBATCH+bid], cdof_in[uint(di*6+2)*NBATCH+bid]);
                    vec3 l = vec3(cdof_in[uint(di*6+3)*NBATCH+bid], cdof_in[uint(di*6+4)*NBATCH+bid], cdof_in[uint(di*6+5)*NBATCH+bid]);
                    vec3 jp = sg * (l + cross(a, o));
                    float j0 = dot(nn, jp), j1 = dot(tt1, jp), j2 = dot(tt2, jp);
                    if (sd == 0) { J1[i] = j0; J1[ND+i] = j1; J1[2*ND+i] = j2; } else { J2[i] = j0; J2[ND+i] = j1; J2[2*ND+i] = j2; }
                }
            }
            kind = cone ? 1 : 3;
            float jd0 = 0.0f, jd1 = 0.0f, jd2 = 0.0f;
            for (int i = 0; i < n1; i++) { float qv = qvel_in[int(bid)*NV + e1 + i]; jd0 += J1[i]*qv; jd1 += J1[ND+i]*qv; jd2 += J1[2*ND+i]*qv; }
            for (int i = 0; i < n2; i++) { float qv = qvel_in[int(bid)*NV + e2 + i]; jd0 += J2[i]*qv; jd1 += J2[ND+i]*qv; jd2 += J2[2*ND+i]*qv; }
            aref0 = -b_val*jd0 - k_val*imp_val*pos;
            float r_n = max(invw_t*(1.0f-imp_val)/imp_val, 1e-12f);
            R0 = r_n;
            if (cone) {
                float s2 = max(fri1, 1e-5f);
                aref1 = -b_val*jd1; aref2 = -b_val*jd2;
                R1 = r_n / IMPRATIO; R2 = R1 * (fri0*fri0)/(s2*s2);
                pr0 = fri0; pr1 = s2;
            }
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
            J1[dof - e1] = 1.0f;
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
            J1[d1 - e1] = 1.0f;
            if (d2 >= 0) J1[d2 - e1] = -dpoly;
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
                J1[dof - e1] = sgn;
                R0 = max(lim_tab[lp+12] * (1.0f - imp_l) / imp_l, 1e-12f);
                aref0 = -b_l * (sgn * qvel_in[int(bid)*NV + dof]) - k_l * imp_l * pos;
                kind = 3;
            }
        }
    }
    if (kind == 0) continue;
    // J M^-1 (側ごと、3行)
    for (int sd = 0; sd < 2; sd++) {
        int tr = sd == 0 ? tr1 : tr2;
        int n = sd == 0 ? n1 : n2;
        if (tr < 0 || n == 0) continue;
        float L[CHS];
        uint cb = s_off + uint(S_CHOL + tr*CHS);
        for (int k = 0; k < n*(n+1)/2; k++) L[k] = SC(cb + uint(k));
        for (int k = 0; k < 3; k++) {
            float y[ND];
            for (int i = 0; i < ND; i++) y[i] = (sd == 0) ? J1[k*ND+i] : J2[k*ND+i];
            chol_solve(L, n, y);
            for (int i = 0; i < ND; i++) { if (sd == 0) M1[k*ND+i] = y[i]; else M2[k*ND+i] = y[i]; }
        }
    }
    // A = J M^-1 J^T + R (3x3 対称)
    float A[9];
    for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) {
        float a = 0.0f;
        for (int i = 0; i < n1; i++) a += J1[k*ND+i]*M1[l*ND+i];
        for (int i = 0; i < n2; i++) a += J2[k*ND+i]*M2[l*ND+i];
        A[k*3+l] = a;
    }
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
    SC(rb + uint(R_T1)) = float(tr1); SC(rb + uint(R_T2)) = float(tr2);
    SC(rb + uint(R_OWN)) = (tr1 >= tr2) ? 0.0f : 1.0f;
    for (int k = 0; k < 3; k++) { SC(rb + uint(R_F + k)) = 0.0f; SC(rb + uint(R_FS + k)) = 0.0f; }
    SC(rb + uint(R_AREF)) = aref0; SC(rb + uint(R_AREF+1)) = aref1; SC(rb + uint(R_AREF+2)) = aref2;
    SC(rb + uint(R_R)) = R0; SC(rb + uint(R_R+1)) = R1; SC(rb + uint(R_R+2)) = R2;
    for (int k = 0; k < 6; k++) SC(rb + uint(R_AI + k)) = ai[k];
    SC(rb + uint(R_P)) = pr0; SC(rb + uint(R_P+1)) = pr1; SC(rb + uint(R_P+2)) = pr2;
    SC(rb + uint(R_D1)) = float(e1); SC(rb + uint(R_D2)) = float(e2); SC(rb + uint(R_N1)) = float(n1); SC(rb + uint(R_N2)) = float(n2);
    for (int k = 0; k < 3; k++) for (int i = 0; i < n1; i++) { SC(rb + uint(R_J + k*ND + i)) = J1[k*ND+i]; SC(rb + uint(R_J + 3*ND + k*ND + i)) = M1[k*ND+i]; }
    for (int k = 0; k < 3; k++) for (int i = 0; i < n2; i++) { SC(rb + uint(R_J + 6*ND + k*ND + i)) = J2[k*ND+i]; SC(rb + uint(R_J + 9*ND + k*ND + i)) = M2[k*ND+i]; }
    SC(rb + uint(R_KIND)) = float(kind);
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
    if (SC(rb + uint(R_KIND)) < 0.5f) continue;
    int tr1 = int(SC(rb + uint(R_T1))), tr2 = int(SC(rb + uint(R_T2)));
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
for (int it = 0; it < NIT; it++) {
    float chg = 0.0f;
    if (tid == 0) s_chg[(it+1)%3] = 0;  // 次の反復の変化量。3つ回して、前の反復の判定読みと衝突しないようにする
    for (int t = tid; t < NT; t += WG) {
        int a = s_start[t], b = s_start[t+1];
        // 相手側が更新した力の差分を取り込む(非持ち主の側)/持ち主の拘束を更新(持ち主の側)を、リスト順の1回の走査で行う
        for (int e = a; e < b; e++) {
            int ent = int(SC(LSTB + uint(e)));
            int u = ent >> 1, sd = ent & 1;
            uint rb = RECB(REC_OF(u));
            int own = int(SC(rb + uint(R_OWN)));
            if (sd != own) {
            vec3 f = vec3(SC(rb+uint(R_F)), SC(rb+uint(R_F+1)), SC(rb+uint(R_F+2)));
            vec3 fs = vec3(SC(rb+uint(R_FS)), SC(rb+uint(R_FS+1)), SC(rb+uint(R_FS+2)));
            vec3 df = f - fs;
            if (df.x != 0.0f || df.y != 0.0f || df.z != 0.0f) {
            SC(rb+uint(R_FS)) = f.x; SC(rb+uint(R_FS+1)) = f.y; SC(rb+uint(R_FS+2)) = f.z;
            int d0 = int(SC(rb + uint(sd == 0 ? R_D1 : R_D2))), n = int(SC(rb + uint(sd == 0 ? R_N1 : R_N2)));
            uint mb = rb + uint(R_J + (sd == 0 ? 3*ND : 9*ND));
            for (int i = 0; i < n; i++) qsh[d0+i] += SC(mb+uint(i))*df.x + SC(mb+uint(ND+i))*df.y + SC(mb+uint(2*ND+i))*df.z;
            }
                continue;
            }
        // 持ち主の拘束を順に更新
            int kind = int(SC(rb + uint(R_KIND)));
            int d1 = int(SC(rb + uint(R_D1))), d2 = int(SC(rb + uint(R_D2))), n1 = int(SC(rb + uint(R_N1))), n2 = int(SC(rb + uint(R_N2)));
            uint jb1 = rb + uint(R_J), jb2 = rb + uint(R_J + 6*ND);
            vec3 jar = -vec3(SC(rb+uint(R_AREF)), SC(rb+uint(R_AREF+1)), SC(rb+uint(R_AREF+2)));
            int nk = (kind == 1) ? 3 : 1;
            for (int k = 0; k < nk; k++) {
                float a1 = 0.0f;
                for (int i = 0; i < n1; i++) a1 += SC(jb1 + uint(k*ND+i)) * qsh[d1+i];
                for (int i = 0; i < n2; i++) a1 += SC(jb2 + uint(k*ND+i)) * qsh[d2+i];
                jar[k] += a1;
            }
            vec3 f = vec3(SC(rb+uint(R_F)), SC(rb+uint(R_F+1)), SC(rb+uint(R_F+2)));
            vec3 fn;
            if (kind == 1) {
                vec3 g = jar + vec3(SC(rb+uint(R_R)), SC(rb+uint(R_R+1)), SC(rb+uint(R_R+2))) * f;
                float a00 = SC(rb+uint(R_AI)), a01 = SC(rb+uint(R_AI+1)), a02 = SC(rb+uint(R_AI+2)), a11 = SC(rb+uint(R_AI+3)), a12 = SC(rb+uint(R_AI+4)), a22 = SC(rb+uint(R_AI+5));
                fn = f - vec3(a00*g.x + a01*g.y + a02*g.z, a01*g.x + a11*g.y + a12*g.z, a02*g.x + a12*g.y + a22*g.z);
                if (fn.x <= 0.0f) fn = vec3(0.0f);
                else {
                    float s1 = SC(rb+uint(R_P)), s2 = SC(rb+uint(R_P+1));
                    float sc = length(vec2(fn.y / s1, fn.z / s2));
                    if (sc > fn.x) { float kk = fn.x / sc; fn.y *= kk; fn.z *= kk; }
                }
            } else {
                float g = jar.x + SC(rb+uint(R_R)) * f.x;
                float v = f.x - SC(rb+uint(R_AI)) * g;
                if (kind == 2) { float fl = SC(rb+uint(R_P+2)); v = clamp(v, -fl, fl); } else if (kind == 3) v = max(v, 0.0f);
                fn = vec3(v, 0.0f, 0.0f);
            }
            if (int(SC(rb+uint(R_T1))) >= 0 && int(SC(rb+uint(R_T2))) >= 0) fn = f + OMEGA * (fn - f);
            vec3 dlt = fn - f;
            chg = max(chg, max(abs(dlt.x), max(abs(dlt.y), abs(dlt.z))));
            SC(rb+uint(R_F)) = fn.x; SC(rb+uint(R_F+1)) = fn.y; SC(rb+uint(R_F+2)) = fn.z;
            if (sd == 0) { uint mb = rb + uint(R_J + 3*ND); for (int i = 0; i < n1; i++) qsh[d1+i] += SC(mb+uint(i))*dlt.x + SC(mb+uint(ND+i))*dlt.y + SC(mb+uint(2*ND+i))*dlt.z; }
            else { uint mb = rb + uint(R_J + 9*ND); for (int i = 0; i < n2; i++) qsh[d2+i] += SC(mb+uint(i))*dlt.x + SC(mb+uint(ND+i))*dlt.y + SC(mb+uint(2*ND+i))*dlt.z; }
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
        uint rb = RECB(REC_OF(u));
        vec3 f = vec3(SC(rb+uint(R_F)), SC(rb+uint(R_F+1)), SC(rb+uint(R_F+2)));
        uint jb = rb + uint(R_J + (sd == 0 ? 0 : 6*ND));
        for (int i = 0; i < n; i++) acc[i] += SC(jb+uint(i))*f.x + SC(jb+uint(ND+i))*f.y + SC(jb+uint(2*ND+i))*f.z;
    }
    for (int i = 0; i < n; i++) {
        qfrc_constraint_out[int(bid)*NV + d0 + i] = acc[i];
        qacc_out[uint(d0+i)*NBATCH + bid] = qsh[d0+i];
    }
}
for (int u = tid; u < ncon; u += WG) {
    uint rb = RECB(u);
    float fn = SC(rb + uint(R_KIND)) > 0.5f ? SC(rb + uint(R_F)) : 0.0f;
    contact_fn_out[bid * uint(MAX_CON) + uint(u)] = fn;
}
if (tid == 0) overflow_out[bid] = 0.0f;
)GLSL";
  std::string body = s.str();
  std::vector<std::string> in_names = {"qM_in", "qfrc_smooth_in", "cdof_in", "subtree_com_in", "qvel_in", "contact_data_in", "contact_count_in", "pair_props", "body_dof_masks_buf", "body_rootid_buf", "qpos_in", "lim_tab", "fric_tab", "eq_tab", "mtab", "isl_tab"};
  return mkx::fast::compute_kernel("mjmlx_island_solver", in_names, {"qfrc_constraint_out", "solver_scratch", "contact_fn_out", "qacc_out", "overflow_out"}, body, header);
}

}  // namespace mjmlx::mkx_kernels
