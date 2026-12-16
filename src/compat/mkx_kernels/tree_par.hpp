#pragma once
// MJMLX_TREE_PAR=1用: 1env=1ワークグループ、1スレッド=1本の木(Mが木ごとのブロック対角で独立のため)。Mは従来どおり密なnv x nv。

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "euler.hpp"
#include "forward.hpp"
#include "rand_flags.hpp"
#include "sleep.hpp"

namespace mjmlx::mkx_kernels {

struct TreeLayout {
  bool ok = false;
  int T = 0, maxB = 1, maxD = 1;
  std::vector<int> b0, b1, d0, d1;         // 木ごとのbody範囲/dof範囲(半開区間)。静的body(dofなし)の木はd0==d1
  std::vector<int> body_dofadr, body_dofnum;
};

// モデル読み込み時に木を静的に決める。bodyの並びが木ごとに連続でない等、前提が崩れていたら ok=false(呼び側が従来経路に戻す)。
inline TreeLayout build_tree_layout(int nb, int nv, const std::vector<int>& bpar, const std::vector<int>& broot, const std::vector<int>& dof_bodyid) {
  TreeLayout L;
  L.body_dofadr.assign(static_cast<size_t>(nb), 0);
  L.body_dofnum.assign(static_cast<size_t>(nb), 0);
  for(int d = 0; d < nv; d++) {
    const int b = dof_bodyid[static_cast<size_t>(d)];
    if(b <= 0 || b >= nb) return L;
    if(L.body_dofnum[static_cast<size_t>(b)] == 0) L.body_dofadr[static_cast<size_t>(b)] = d;
    else if(L.body_dofadr[static_cast<size_t>(b)] + L.body_dofnum[static_cast<size_t>(b)] != d) return L;  // bodyのdofが連続でない
    L.body_dofnum[static_cast<size_t>(b)]++;
  }
  std::vector<int> root(static_cast<size_t>(nb), 0);
  int run = 0;
  for(int b = 1; b < nb; b++) {
    const int p = bpar[static_cast<size_t>(b)];
    if(p < 0 || p >= b) return L;
    if(p == 0) {
      root[static_cast<size_t>(b)] = b;
      L.b0.push_back(b); L.b1.push_back(b + 1);
      L.d0.push_back(run); L.d1.push_back(run);
    } else {
      root[static_cast<size_t>(b)] = root[static_cast<size_t>(p)];
      if(root[static_cast<size_t>(b)] != root[static_cast<size_t>(b - 1)]) return L;  // 木がbody番号で連続でない
      L.b1.back() = b + 1;
    }
    if(broot[static_cast<size_t>(b)] != root[static_cast<size_t>(b)]) return L;
    if(L.body_dofnum[static_cast<size_t>(b)] > 0) {
      if(L.body_dofadr[static_cast<size_t>(b)] != run) return L;  // dofがbody順に並んでいない
      run += L.body_dofnum[static_cast<size_t>(b)];
      L.d1.back() = run;
    }
  }
  if(run != nv) return L;
  L.T = static_cast<int>(L.b0.size());
  for(int t = 0; t < L.T; t++) {
    L.maxB = std::max(L.maxB, L.b1[static_cast<size_t>(t)] - L.b0[static_cast<size_t>(t)]);
    L.maxD = std::max(L.maxD, L.d1[static_cast<size_t>(t)] - L.d0[static_cast<size_t>(t)]);
  }
  L.ok = L.T > 0;
  return L;
}

// forwardカーネルに渡す木の表(float): 木ごとに b0,b1,d0,d1,boff(boff=質量行列を木ごとのブロックで持つときの、そのブロックの先頭要素番号。密なときは使わない)
// slot(眠れる物体の番号、無ければ-1)を渡すと1木6要素(末尾にslot)になる(MJMLX_SLEEP_SKIP用)。
inline std::vector<float> tree_forward_table(const TreeLayout& L, const std::vector<int>* boff = nullptr, const std::vector<int>* slot = nullptr) {
  std::vector<float> v;
  for(int t = 0; t < L.T; t++) {
    for(int x : {L.b0[static_cast<size_t>(t)], L.b1[static_cast<size_t>(t)], L.d0[static_cast<size_t>(t)], L.d1[static_cast<size_t>(t)], boff ? (*boff)[static_cast<size_t>(t)] : 0}) v.push_back(static_cast<float>(x));
    if(slot) v.push_back(static_cast<float>((*slot)[static_cast<size_t>(t)]));
  }
  return v;
}

// forward木カーネルの1ワークグループの形: y方向の木の本数TYと、共有メモリに収まるenvレーンの上限LNMAX(2冪)。
inline int tree_fwd_ty(int T) { return std::min(T, 16); }
inline int tree_fwd_lnmax(int T) { int ln = 32; while(ln > 1 && ln * T * 4 * 4 > 32768) ln /= 2; return ln; }
// Bを割り切る最大の2冪(<=LNMAX)
inline int tree_fwd_ln(int T, int B) { int ln = tree_fwd_lnmax(T); while(ln > 1 && B % ln) ln /= 2; return ln; }

inline int tree_euler_ln(int T, int B) { (void)T; int ln = 32; while(ln > 1 && B % ln) ln /= 2; return ln; }

// tendon/fluid/muscle/site actuator/自由関節の空気抵抗は未対応(呼び側が従来カーネルに戻す)。
// ソース中の `const int|float NAME[N] = int[](...)|float[](...);` を、実行時の読み取り専用バッファftabの中身(tabの末尾へ追記, 先頭=base)に置き換える。
// 動的添字の定数配列はSPIR-VのPrivate変数になり、ドライバがスレッドごとのローカルメモリ(物体250個で約63KB/スレッド=VRAM約2.6GB)を確保するため。
// NAME[expr] は int(ftab[OFF+(expr)]) / ftab[OFF+(expr)] になる。intは float に載せる(2^24未満)。
inline void externalize_const_tables(std::string& src, std::vector<float>& tab, int base) {
  struct T { std::string name; int off; bool isint; };
  std::vector<T> ts;
  for(size_t p = 0; (p = src.find("const ", p)) != std::string::npos;) {
    const bool at_line = (p == 0 || src[p - 1] == '\n');
    const bool isint = src.compare(p, 10, "const int ") == 0, isfl = src.compare(p, 12, "const float ") == 0;
    size_t nb = p + (isint ? 10 : 12), br = src.find('[', nb), eol = src.find('\n', p);
    if(!at_line || !(isint || isfl) || br == std::string::npos || br > eol) { p += 6; continue; }
    size_t lit = src.find("[](", br);
    if(lit == std::string::npos || lit > eol) { p += 6; continue; }
    size_t end = src.find(')', lit);
    T t{src.substr(nb, br - nb), base + (int)tab.size(), isint};
    std::string body = src.substr(lit + 3, end - lit - 3);
    for(size_t a = 0; a < body.size();) { size_t c = body.find(',', a); if(c == std::string::npos) c = body.size(); tab.push_back(std::stof(body.substr(a, c - a))); a = c + 1; }
    src.erase(p, eol + 1 - p);
    ts.push_back(t);
  }
  for(const auto& t : ts) {
    const std::string key = t.name + "[";
    for(size_t q = 0; (q = src.find(key, q)) != std::string::npos;) {
      if(q > 0 && (std::isalnum((unsigned char)src[q - 1]) || src[q - 1] == '_')) { q += key.size(); continue; }
      size_t e = q + key.size(); int d = 1;
      while(d > 0) { d += (src[e] == '[') - (src[e] == ']'); e++; }
      const std::string idx = src.substr(q + key.size(), e - 1 - q - key.size());
      const std::string acc = "ftab[" + std::to_string(t.off) + "+(" + idx + ")]";
      src.replace(q, e - q, t.isint ? "int(" + acc + ")" : acc);
    }
  }
}

inline mkx::fast::Kernel<> make_forward_tree_kernel(const TreeLayout& L, int nb, int nv, int nq, int nu, int njnt, std::array<float, 3> gravity, const std::vector<int>& body_parentid, const std::vector<float>& body_mass, const std::vector<float>& body_inertia,
                                                    const std::vector<int>& dof_bodyid, const std::vector<int>& dof_parentid, const std::vector<float>& dof_damping, const std::vector<float>& dof_armature, const std::vector<float>& dof_stiffness, const std::vector<int>& dof_qposadr,
                                                    const std::vector<float>& qpos_spring, const std::vector<float>& act_gain0, const std::vector<float>& act_bias0, const std::vector<int>& dof_jtype, const std::vector<int>& dof_rotaxis, const std::vector<int>& dof_jid,
                                                    const std::vector<float>& act_gain1, const std::vector<float>& act_gain2, const std::vector<float>& act_bias1, const std::vector<float>& act_bias2,
                                                    const std::vector<float>& act_gear, const std::vector<int>& act_qposadr, const std::vector<int>& act_dofadr, const std::vector<float>& body_gravcomp, int rand, const ActLimits* lim, bool block_m = false, const SleepSkip* sk = nullptr, std::vector<float>* ctab = nullptr, int ctab_base = 0) {
  using namespace detail_forward;
  const bool r_base = rand & DR_BASE, r_damp = rand & DR_DAMPING, r_arm = rand & DR_ARMATURE, r_stiff = rand & DR_STIFFNESS, r_grav = rand & DR_GRAVITY;
  const int T = L.T, MB = L.maxB, MD = L.maxD;
  std::ostringstream ss;

  // 隣接スレッド=隣接envにしてSoAをコアレスさせる(スレッドid=tree*LN+lane)。LNは実行時にワークグループサイズから決まる。
  ss << "const uint TY = " << tree_fwd_ty(T) << "u;\n"
     << "uint ltid = gl_LocalInvocationID.x;\n"
     << "uint LN = gl_WorkGroupSize.x / TY;\n"
     << "uint lane = ltid % LN;\nuint ty = ltid / LN;\n"
     << "uint bid = gl_WorkGroupID.x * LN + lane;\n"
     << "uint NBATCH = gl_NumWorkGroups.x * LN;\n"
     << "const int NB = " << nb << ";\nconst int NV = " << nv << ";\nconst int NQ = " << nq << ";\nconst int NU = " << nu << ";\n"
     << "const int MB = " << MB << ";\nconst int MD = " << MD << ";\n"
     << "uint q_off = bid * uint(NQ);\nuint v_off = bid * uint(NV);\nuint u_off = bid * uint(NU);\n"
     << "const uint FS = " << (sk ? 6 : 5) << "u;\n";
  // 木ごとの先頭(各ループの頭で宣言する)。眠った木: 質量・重心(world側の合計に要る)だけ出して、あとは前stepの出力をそのまま残す
  std::string tree_hdr = "uint tid = uint(tt);\nint B0 = int(ftab[tid*FS]), B1 = int(ftab[tid*FS+1u]), D0 = int(ftab[tid*FS+2u]), D1 = int(ftab[tid*FS+3u]);\n";
  if(sk) tree_hdr += "int SLOT = int(ftab[tid*FS+5u]);\nbool SLP = SLOT >= 0 && " + sk->cond("SLOT", "NBATCH", "bid") + ";\n";
  ss << "\n";

  if(r_base) ss << "#define MSC(b) (mass_scale[uint(b)*NBATCH+bid])\n"
                << "#define GSC(a) (gain_scale[uint(a)*NBATCH+bid])\n"
                << "#define XIP(b,k) (xipos[uint((b)*3+(k))*NBATCH+bid] + xmat[uint((b)*9+(k)*3+0)*NBATCH+bid]*com_delta[uint((b)*3+0)*NBATCH+bid]"
                   " + xmat[uint((b)*9+(k)*3+1)*NBATCH+bid]*com_delta[uint((b)*3+1)*NBATCH+bid] + xmat[uint((b)*9+(k)*3+2)*NBATCH+bid]*com_delta[uint((b)*3+2)*NBATCH+bid])\n";
  else ss << "#define MSC(b) 1.0f\n#define GSC(a) 1.0f\n#define XIP(b,k) xipos[uint((b)*3+(k))*NBATCH+bid]\n";
  ss << (r_damp ? "#define DSC(d) * (dof_damp_scale[uint(d)*NBATCH+bid])\n" : "#define DSC(d)\n")
     << (r_arm ? "#define ASC(d) * (dof_arm_scale[uint(d)*NBATCH+bid])\n" : "#define ASC(d)\n")
     << (r_stiff ? "#define KSC(d) * (dof_stiff_scale[uint(d)*NBATCH+bid])\n" : "#define KSC(d)\n");
  if(r_grav) ss << "#define GRV(k) (gravity_v[uint(k)*NBATCH+bid])\n";

  ss << "const int body_par[" << nb << "] = " << int_array_literal(body_parentid) << ";\n";
  ss << "const float body_mass[" << nb << "] = " << float_array_literal(body_mass) << ";\n";
  ss << "const float body_inert[" << nb * 3 << "] = " << float_array_literal(body_inertia) << ";\n";
  ss << "const int body_dofadr[" << nb << "] = " << int_array_literal(L.body_dofadr) << ";\n";
  ss << "const int body_dofnum[" << nb << "] = " << int_array_literal(L.body_dofnum) << ";\n";
  ss << "const int dof_bodyid[" << nv << "] = " << int_array_literal(dof_bodyid) << ";\n";
  ss << "const int dof_par[" << nv << "] = " << int_array_literal(dof_parentid) << ";\n";
  ss << "const float dof_damp[" << nv << "] = " << float_array_literal(dof_damping) << ";\n";
  ss << "const float dof_arm[" << nv << "] = " << float_array_literal(dof_armature) << ";\n";
  ss << "const float dof_stiff[" << nv << "] = " << float_array_literal(dof_stiffness) << ";\n";
  ss << "const int dof_qa[" << nv << "] = " << int_array_literal(dof_qposadr) << ";\n";
  ss << "const float qpos_spr[" << nq << "] = " << float_array_literal(qpos_spring) << ";\n";
  const bool any_gc = std::any_of(body_gravcomp.begin(), body_gravcomp.end(), [](float x) { return x != 0.0f; });
  if(any_gc) ss << "const float body_gc[" << nb << "] = " << float_array_literal(body_gravcomp) << ";\n";
  if(nu > 0) {
    ss << "const float act_g0[" << nu << "] = " << float_array_literal(act_gain0) << ";\n";
    ss << "const float act_b0[" << nu << "] = " << float_array_literal(act_bias0) << ";\n";
    ss << "const float act_g1[" << nu << "] = " << float_array_literal(act_gain1) << ";\n";
    ss << "const float act_g2[" << nu << "] = " << float_array_literal(act_gain2) << ";\n";
    ss << "const float act_b1[" << nu << "] = " << float_array_literal(act_bias1) << ";\n";
    ss << "const float act_b2[" << nu << "] = " << float_array_literal(act_bias2) << ";\n";
    ss << "const float act_gear[" << nu << "] = " << float_array_literal(act_gear) << ";\n";
    ss << "const int act_qa[" << nu << "] = " << int_array_literal(act_qposadr) << ";\n";
    ss << "const int act_da[" << nu << "] = " << int_array_literal(act_dofadr) << ";\n";
    if(lim && lim->ctrl) {
      ss << "#define MJ_CTRL_LIMITED\n";
      ss << "const float act_clo[" << nu << "] = " << float_array_literal(lim->ctrl_lo) << ";\n";
      ss << "const float act_chi[" << nu << "] = " << float_array_literal(lim->ctrl_hi) << ";\n";
    }
    if(lim && lim->force) {
      ss << "#define MJ_FORCE_LIMITED\n";
      ss << "const float act_flo[" << nu << "] = " << float_array_literal(lim->force_lo) << ";\n";
      ss << "const float act_fhi[" << nu << "] = " << float_array_literal(lim->force_hi) << ";\n";
    }
  }
  ss << "const int dof_jtype[" << nv << "] = " << int_array_literal(dof_jtype) << ";\n";
  ss << "const int dof_rotaxis[" << nv << "] = " << int_array_literal(dof_rotaxis) << ";\n";
  ss << "const int dof_jid[" << nv << "] = " << int_array_literal(dof_jid) << ";\n\n";

  // 木ごとの作業領域(スレッドのローカル配列。添字は木の先頭からの相対)
  const std::string loop_open = "for (int tt = int(ty); tt < " + std::to_string(T) + "; tt += int(TY)) {\n";
  ss << loop_open << tree_hdr << "float sbm[MB]; float sbp[MB*3];\n";

  // ═══ Phase A: subtree COM, cinert, cdof ═══
  ss << "for (int b = B0; b < B1; b++) {\n"
     << "  int l = b - B0; float m = body_mass[b]*MSC(b);\n"
     << "  sbm[l] = m;\n"
     << "  for (int k = 0; k < 3; k++) sbp[l*3+k] = XIP(b,k) * m;\n"
     << "}\n"
     << "for (int b = B1-1; b > B0; b--) {\n"
     << "  int l = b - B0; int p = body_par[b] - B0;\n"
     << "  sbm[p] += sbm[l];\n"
     << "  for (int k = 0; k < 3; k++) sbp[p*3+k] += sbp[l*3+k];\n"
     << "}\n"
     << "fw_m[tid*LN+lane] = sbm[0]; for (int k = 0; k < 3; k++) fw_p[(tid*LN+lane)*3u+uint(k)] = sbp[k];\n"
     << "for (int b = B0; b < B1; b++) {\n"
     << "  int l = b - B0; float sm = max(sbm[l], 1e-8f);\n"
     << (sk ? "  if (!SLP) " : "  ") << "for (int k = 0; k < 3; k++) subtree_com_out[uint(b*3+k)*NBATCH+bid] = sbp[l*3+k] / sm;\n"
     << "}\n"
     << "}\n"
     << "memoryBarrierShared(); barrier();\n"
     // worldのsubtree_com(全木の合計)・cinert・cvelは先頭スレッドが書く(rootの降順に足すので従来と同じ順)
     << "if (ty == 0u) {\n"
     << "  float wm = body_mass[0]*MSC(0); float wp[3];\n"
     << "  for (int k = 0; k < 3; k++) wp[k] = XIP(0,k) * wm;\n"
     << "  for (int t = " << T - 1 << "; t >= 0; t--) { wm += fw_m[uint(t)*LN+lane]; for (int k = 0; k < 3; k++) wp[k] += fw_p[(uint(t)*LN+lane)*3u+uint(k)]; }\n"
     << "  for (int k = 0; k < 3; k++) subtree_com_out[uint(k)*NBATCH+bid] = wp[k] / max(wm, 1e-8f);\n"
     << "  for (int k = 0; k < 10; k++) cinert_out[uint(k)*NBATCH+bid] = 0.0f;\n"
     << "  for (int k = 0; k < 6; k++) cvel_out[uint(k)*NBATCH+bid] = 0.0f;\n"
     << "}\n\n";
  ss << loop_open << tree_hdr << (sk ? "if (SLP) continue;\n" : "")
     << "float crb[MB*10]; float cvl[MB*6]; float cacc[MB*6]; float cfrc[MB*6];\n"
     << "float cdl[MD*6]; float cdd[MD*6]; float bia[MD]; float pas[MD]; float fal[MD]; float fgc[MD];\n\n";

  ss << "for (int b = B0; b < B1; b++) {\n"
     << "  float m = body_mass[b]*MSC(b);\n"
     << "  float off[3];\n"
     << "  for (int k = 0; k < 3; k++) off[k] = XIP(b,k) - subtree_com_out[uint(B0*3+k)*NBATCH+bid];\n"
     << "  float R[9]; for (int k=0;k<9;k++) R[k] = ximat[uint(b*9+k)*NBATCH+bid];\n"
     << "  float Ix = body_inert[b*3]*MSC(b), Iy = body_inert[b*3+1]*MSC(b), Iz = body_inert[b*3+2]*MSC(b);\n"
     << "  float RI[9] = float[](R[0]*Ix,R[1]*Iy,R[2]*Iz, R[3]*Ix,R[4]*Iy,R[5]*Iz, R[6]*Ix,R[7]*Iy,R[8]*Iz);\n"
     << "  float Ig[9];\n"
     << "  for (int r=0;r<3;r++) for (int c=0;c<3;c++) {\n"
     << "    float s=0.0f; for (int k=0;k<3;k++) s += RI[r*3+k]*R[c*3+k];\n"
     << "    Ig[r*3+c] = s;\n"
     << "  }\n"
     << "  float d2 = off[0]*off[0]+off[1]*off[1]+off[2]*off[2];\n"
     << "  Ig[0] += m*(d2 - off[0]*off[0]); Ig[4] += m*(d2 - off[1]*off[1]); Ig[8] += m*(d2 - off[2]*off[2]);\n"
     << "  Ig[1] -= m*off[0]*off[1]; Ig[3] -= m*off[1]*off[0];\n"
     << "  Ig[2] -= m*off[0]*off[2]; Ig[6] -= m*off[2]*off[0];\n"
     << "  Ig[5] -= m*off[1]*off[2]; Ig[7] -= m*off[2]*off[1];\n"
     << "  cinert_out[uint(b*10+0)*NBATCH+bid] = Ig[0];\n"
     << "  cinert_out[uint(b*10+1)*NBATCH+bid] = Ig[4];\n"
     << "  cinert_out[uint(b*10+2)*NBATCH+bid] = Ig[8];\n"
     << "  cinert_out[uint(b*10+3)*NBATCH+bid] = Ig[1];\n"
     << "  cinert_out[uint(b*10+4)*NBATCH+bid] = Ig[2];\n"
     << "  cinert_out[uint(b*10+5)*NBATCH+bid] = Ig[5];\n"
     << "  cinert_out[uint(b*10+6)*NBATCH+bid] = off[0]*m;\n"
     << "  cinert_out[uint(b*10+7)*NBATCH+bid] = off[1]*m;\n"
     << "  cinert_out[uint(b*10+8)*NBATCH+bid] = off[2]*m;\n"
     << "  cinert_out[uint(b*10+9)*NBATCH+bid] = m;\n"
     << "}\n\n";

  ss << "for (int di = D0; di < D1; di++) {\n"
     << "  int bdi = dof_bodyid[di];\n"
     << "  int jt = dof_jtype[di];\n"
     << "  int ji = dof_jid[di];\n"
     << "  int ra = dof_rotaxis[di];\n"
     << "  float rc[3]; for (int k=0;k<3;k++) rc[k] = subtree_com_out[uint(B0*3+k)*NBATCH+bid];\n"
     << "  float c6[6] = float[](0.0f,0.0f,0.0f,0.0f,0.0f,0.0f);\n"
     << "  if (jt == 3) {\n"
     << "    float ax[3] = float[](xaxis[uint(ji*3)*NBATCH+bid], xaxis[uint(ji*3+1)*NBATCH+bid], xaxis[uint(ji*3+2)*NBATCH+bid]);\n"
     << "    float anc[3] = float[](xanchor[uint(ji*3)*NBATCH+bid], xanchor[uint(ji*3+1)*NBATCH+bid], xanchor[uint(ji*3+2)*NBATCH+bid]);\n"
     << "    float d[3]; for (int k=0;k<3;k++) d[k] = rc[k] - anc[k];\n"
     << "    c6[0]=ax[0]; c6[1]=ax[1]; c6[2]=ax[2];\n"
     << "    c6[3]=ax[1]*d[2]-ax[2]*d[1]; c6[4]=ax[2]*d[0]-ax[0]*d[2]; c6[5]=ax[0]*d[1]-ax[1]*d[0];\n"
     << "  } else if (jt == 0 && ra < 0) {\n"
     << "    int sub = -1 - ra;\n"
     << "    c6[3+sub] = 1.0f;\n"
     << "  } else if (jt == 0 && ra >= 0) {\n"
     << "    float rm[9]; for (int k=0;k<9;k++) rm[k] = xmat[uint(bdi*9+k)*NBATCH+bid];\n"
     << "    float col[3] = float[](rm[ra], rm[3+ra], rm[6+ra]);\n"
     << "    float anc[3] = float[](xanchor[uint(ji*3)*NBATCH+bid], xanchor[uint(ji*3+1)*NBATCH+bid], xanchor[uint(ji*3+2)*NBATCH+bid]);\n"
     << "    float d[3]; for (int k=0;k<3;k++) d[k] = rc[k] - anc[k];\n"
     << "    c6[0]=col[0]; c6[1]=col[1]; c6[2]=col[2];\n"
     << "    c6[3]=col[1]*d[2]-col[2]*d[1]; c6[4]=col[2]*d[0]-col[0]*d[2]; c6[5]=col[0]*d[1]-col[1]*d[0];\n"
     << "  } else if (jt == 2) {\n"
     << "    float ax[3] = float[](xaxis[uint(ji*3)*NBATCH+bid], xaxis[uint(ji*3+1)*NBATCH+bid], xaxis[uint(ji*3+2)*NBATCH+bid]);\n"
     << "    c6[3]=ax[0]; c6[4]=ax[1]; c6[5]=ax[2];\n"
     << "  } else if (jt == 1) {\n"
     << "    float rm[9]; for (int k=0;k<9;k++) rm[k] = xmat[uint(bdi*9+k)*NBATCH+bid];\n"
     << "    float col[3] = float[](rm[ra], rm[3+ra], rm[6+ra]);\n"
     << "    float anc[3] = float[](xanchor[uint(ji*3)*NBATCH+bid], xanchor[uint(ji*3+1)*NBATCH+bid], xanchor[uint(ji*3+2)*NBATCH+bid]);\n"
     << "    float d[3]; for (int k=0;k<3;k++) d[k] = rc[k] - anc[k];\n"
     << "    c6[0]=col[0]; c6[1]=col[1]; c6[2]=col[2];\n"
     << "    c6[3]=col[1]*d[2]-col[2]*d[1]; c6[4]=col[2]*d[0]-col[0]*d[2]; c6[5]=col[0]*d[1]-col[1]*d[0];\n"
     << "  }\n"
     << "  for (int k=0;k<6;k++) cdl[(di-D0)*6+k] = c6[k];\n"
     << "}\n\n";

  // ═══ Phase B: CRB → mass matrix(密なnv x nv。自分の行を全列0にしてからブロックを書く) ═══
  ss << "for (int b=B0;b<B1;b++) for (int k=0;k<10;k++) crb[(b-B0)*10+k] = cinert_out[uint(b*10+k)*NBATCH+bid];\n"
     << "for (int b=B1-1;b>B0;b--) {\n"
     << "  int p = body_par[b] - B0;\n"
     << "  for (int k=0;k<10;k++) crb[p*10+k] += crb[(b-B0)*10+k];\n"
     << "}\n"
     << (block_m ? "int BO = int(ftab[tid*FS+4u]);\n"
                   "#define QMB(i,j) qM_out[uint(BO + ((i)-D0)*((i)-D0+1)/2 + ((j)-D0))*NBATCH+bid]\n"
                   "for (int e=0;e<(D1-D0)*(D1-D0+1)/2;e++) qM_out[uint(BO+e)*NBATCH+bid] = 0.0f;\n"
               : "for (int i=D0;i<D1;i++) for (int j=0;j<NV;j++) qM_out[uint(i*NV+j)*NBATCH+bid] = 0.0f;\n")
     << "for (int i=D0;i<D1;i++) {\n"
     << "  int bi = dof_bodyid[i] - B0;\n"
     << "  float I00=crb[bi*10], I11=crb[bi*10+1], I22=crb[bi*10+2];\n"
     << "  float I01=crb[bi*10+3], I02=crb[bi*10+4], I12=crb[bi*10+5];\n"
     << "  float px=crb[bi*10+6], py=crb[bi*10+7], pz=crb[bi*10+8];\n"
     << "  float mass=crb[bi*10+9];\n"
     << "  float w0=cdl[(i-D0)*6], w1=cdl[(i-D0)*6+1], w2=cdl[(i-D0)*6+2];\n"
     << "  float l0=cdl[(i-D0)*6+3], l1=cdl[(i-D0)*6+4], l2=cdl[(i-D0)*6+5];\n"
     << "  float cc0 = I00*w0+I01*w1+I02*w2 + (py*l2-pz*l1);\n"
     << "  float cc1 = I01*w0+I11*w1+I12*w2 + (pz*l0-px*l2);\n"
     << "  float cc2 = I02*w0+I12*w1+I22*w2 + (px*l1-py*l0);\n"
     << "  float cc3 = mass*l0 - (py*w2-pz*w1);\n"
     << "  float cc4 = mass*l1 - (pz*w0-px*w2);\n"
     << "  float cc5 = mass*l2 - (px*w1-py*w0);\n"
     << "  int j = i;\n"
     << "  while (j >= 0) {\n"
     << "    float dot = 0.0f;\n"
     << "    for (int k=0;k<6;k++) {\n"
     << "      float ck = (k==0?cc0:k==1?cc1:k==2?cc2:k==3?cc3:k==4?cc4:cc5);\n"
     << "      dot += ck * cdl[(j-D0)*6+k];\n"
     << "    }\n"
     << (block_m ? "    QMB(i,j) = dot;\n" : "    qM_out[uint(i*NV+j)*NBATCH+bid] = dot;\n    qM_out[uint(j*NV+i)*NBATCH+bid] = dot;\n")
     << "    j = dof_par[j];\n"
     << "  }\n"
     << "}\n"
     << (block_m ? "for (int i=D0;i<D1;i++) QMB(i,i) += dof_arm[i] ASC(i);\n\n" : "for (int i=D0;i<D1;i++) qM_out[uint(i*NV+i)*NBATCH+bid] += dof_arm[i] ASC(i);\n\n");

  // ═══ Phase C: COM velocity(bodyごとにdofを種別でまとめて処理。freeは並進3→回転3、ballは回転3を同じcvelで) ═══
  ss << "for (int i=0;i<MD*6;i++) cdd[i]=0.0f;\n"
     << "#define CDOFD(di) { int dl=(di)-D0;"
     << " float ua[3] = float[](cv[0],cv[1],cv[2]); float ul[3] = float[](cv[3],cv[4],cv[5]);"
     << " float va[3] = float[](cdl[dl*6],cdl[dl*6+1],cdl[dl*6+2]); float vl[3] = float[](cdl[dl*6+3],cdl[dl*6+4],cdl[dl*6+5]);"
     << " cdd[dl*6+0]=ua[1]*va[2]-ua[2]*va[1]; cdd[dl*6+1]=ua[2]*va[0]-ua[0]*va[2]; cdd[dl*6+2]=ua[0]*va[1]-ua[1]*va[0];"
     << " cdd[dl*6+3]=ul[1]*va[2]-ul[2]*va[1]+ua[1]*vl[2]-ua[2]*vl[1]; cdd[dl*6+4]=ul[2]*va[0]-ul[0]*va[2]+ua[2]*vl[0]-ua[0]*vl[2]; cdd[dl*6+5]=ul[0]*va[1]-ul[1]*va[0]+ua[0]*vl[1]-ua[1]*vl[0]; }\n"
     << "#define ADDVEL(di) { float qv = qvel[v_off+uint(di)]; for (int k=0;k<6;k++) cv[k] += cdl[((di)-D0)*6+k] * qv; }\n"
     << "for (int b=B0;b<B1;b++) {\n"
     << "  int l = b - B0;\n"
     << "  float cv[6]; for (int k=0;k<6;k++) cv[k] = (b==B0) ? 0.0f : cvl[(body_par[b]-B0)*6+k];\n"
     << "  int da = body_dofadr[b], dn = body_dofnum[b];\n"
     << "  int kk = 0;\n"
     << "  while (kk < dn) {\n"
     << "    int jt0 = dof_jtype[da+kk];\n"
     << "    if (jt0 == 0 && kk+6 <= dn) {\n"
     << "      ADDVEL(da+kk) ADDVEL(da+kk+1) ADDVEL(da+kk+2)\n"
     << "      CDOFD(da+kk+3) CDOFD(da+kk+4) CDOFD(da+kk+5)\n"
     << "      ADDVEL(da+kk+3) ADDVEL(da+kk+4) ADDVEL(da+kk+5)\n"
     << "      kk += 6;\n"
     << "    } else if (jt0 == 1 && kk+3 <= dn) {\n"
     << "      CDOFD(da+kk) CDOFD(da+kk+1) CDOFD(da+kk+2)\n"
     << "      ADDVEL(da+kk) ADDVEL(da+kk+1) ADDVEL(da+kk+2)\n"
     << "      kk += 3;\n"
     << "    } else {\n"
     << "      CDOFD(da+kk) ADDVEL(da+kk)\n"
     << "      kk += 1;\n"
     << "    }\n"
     << "  }\n"
     << "  for (int k2=0;k2<6;k2++) { cvl[l*6+k2] = cv[k2]; cvel_out[uint(b*6+k2)*NBATCH+bid] = cv[k2]; }\n"
     << "}\n\n";

  // ═══ Phase D: RNE ═══
  ss << "float grav6[6] = float[](0.0f, 0.0f, 0.0f, " << (r_grav ? std::string("-GRV(0)") : fmt_float(-gravity[0]) + "f") << ", " << (r_grav ? std::string("-GRV(1)") : fmt_float(-gravity[1]) + "f") << ", " << (r_grav ? std::string("-GRV(2)") : fmt_float(-gravity[2]) + "f") << ");\n"
     << "for (int b=B0;b<B1;b++) {\n"
     << "  int l = b - B0;\n"
     << "  float ac[6]; for (int k=0;k<6;k++) ac[k] = (b==B0) ? grav6[k] : cacc[(body_par[b]-B0)*6+k];\n"
     << "  int da = body_dofadr[b], dn = body_dofnum[b];\n"
     << "  for (int q=0;q<dn;q++) { int di = da+q; float qv=qvel[v_off+uint(di)]; for (int k=0;k<6;k++) ac[k]+=cdd[(di-D0)*6+k]*qv; }\n"
     << "  for (int k=0;k<6;k++) cacc[l*6+k]=ac[k];\n"
     << "  float I00=cinert_out[uint(b*10)*NBATCH+bid], I11=cinert_out[uint(b*10+1)*NBATCH+bid], I22=cinert_out[uint(b*10+2)*NBATCH+bid];\n"
     << "  float I01=cinert_out[uint(b*10+3)*NBATCH+bid], I02=cinert_out[uint(b*10+4)*NBATCH+bid], I12=cinert_out[uint(b*10+5)*NBATCH+bid];\n"
     << "  float px=cinert_out[uint(b*10+6)*NBATCH+bid], py=cinert_out[uint(b*10+7)*NBATCH+bid], pz=cinert_out[uint(b*10+8)*NBATCH+bid], mass=cinert_out[uint(b*10+9)*NBATCH+bid];\n"
     << "  float aw0=ac[0], aw1=ac[1], aw2=ac[2];\n"
     << "  float al0=ac[3], al1=ac[4], al2=ac[5];\n"
     << "  float Ia0=I00*aw0+I01*aw1+I02*aw2+(py*al2-pz*al1);\n"
     << "  float Ia1=I01*aw0+I11*aw1+I12*aw2+(pz*al0-px*al2);\n"
     << "  float Ia2=I02*aw0+I12*aw1+I22*aw2+(px*al1-py*al0);\n"
     << "  float Ia3=mass*al0-(py*aw2-pz*aw1);\n"
     << "  float Ia4=mass*al1-(pz*aw0-px*aw2);\n"
     << "  float Ia5=mass*al2-(px*aw1-py*aw0);\n"
     << "  float vw0=cvl[l*6], vw1=cvl[l*6+1], vw2=cvl[l*6+2];\n"
     << "  float vl0=cvl[l*6+3], vl1=cvl[l*6+4], vl2=cvl[l*6+5];\n"
     << "  float Iv0=I00*vw0+I01*vw1+I02*vw2+(py*vl2-pz*vl1);\n"
     << "  float Iv1=I01*vw0+I11*vw1+I12*vw2+(pz*vl0-px*vl2);\n"
     << "  float Iv2=I02*vw0+I12*vw1+I22*vw2+(px*vl1-py*vl0);\n"
     << "  float Iv3=mass*vl0-(py*vw2-pz*vw1);\n"
     << "  float Iv4=mass*vl1-(pz*vw0-px*vw2);\n"
     << "  float Iv5=mass*vl2-(px*vw1-py*vw0);\n"
     << "  float mcf0=vw1*Iv2-vw2*Iv1+vl1*Iv5-vl2*Iv4;\n"
     << "  float mcf1=vw2*Iv0-vw0*Iv2+vl2*Iv3-vl0*Iv5;\n"
     << "  float mcf2=vw0*Iv1-vw1*Iv0+vl0*Iv4-vl1*Iv3;\n"
     << "  float mcf3=vw1*Iv5-vw2*Iv4;\n"
     << "  float mcf4=vw2*Iv3-vw0*Iv5;\n"
     << "  float mcf5=vw0*Iv4-vw1*Iv3;\n"
     << "  cfrc[l*6+0]=Ia0+mcf0; cfrc[l*6+1]=Ia1+mcf1; cfrc[l*6+2]=Ia2+mcf2;\n"
     << "  cfrc[l*6+3]=Ia3+mcf3; cfrc[l*6+4]=Ia4+mcf4; cfrc[l*6+5]=Ia5+mcf5;\n"
     << "}\n"
     << "for (int b=B1-1;b>B0;b--) {\n"
     << "  int p = body_par[b] - B0;\n"
     << "  for (int k=0;k<6;k++) cfrc[p*6+k] += cfrc[(b-B0)*6+k];\n"
     << "}\n"
     << "for (int di=D0;di<D1;di++) {\n"
     << "  int b=dof_bodyid[di]-B0; float dot=0.0f;\n"
     << "  for (int k=0;k<6;k++) dot+=cdl[(di-D0)*6+k]*cfrc[b*6+k];\n"
     << "  bia[di-D0]=dot;\n"
     << "}\n\n";

  // ═══ Phase E: passive, actuation, gravcomp, qfrc_smooth ═══
  const bool any_stiff = std::any_of(dof_stiffness.begin(), dof_stiffness.end(), [](float x) { return x != 0.0f; });
  const bool any_damp = std::any_of(dof_damping.begin(), dof_damping.end(), [](float x) { return x != 0.0f; });
  ss << "for (int di=D0;di<D1;di++) {\n"
     << "  float f = 0.0f;\n";
  if(any_stiff) ss << "  if (dof_stiff[di] != 0.0f) f -= dof_stiff[di] KSC(di) * (qpos[q_off+uint(dof_qa[di])] - qpos_spr[dof_qa[di]]);\n";
  if(any_damp) ss << "  if (dof_damp[di] != 0.0f) f -= dof_damp[di] DSC(di) * qvel[v_off+uint(di)];\n";
  ss << "  pas[di-D0] = f;\n"
     << "}\n";
  if(nu > 0) {
    ss << "for (int di=D0;di<D1;di++) {\n"
       << "  float fa = 0.0f;\n"
       << "  for (int ai=0;ai<NU;ai++) {\n"
       << "    float mom = act_moment[ai*NV+di];\n"
       << "    if (mom != 0.0f) {\n"
       << "      float len = qpos[q_off+uint(act_qa[ai])] * act_gear[ai];\n"
       << "      float vel = qvel[v_off+uint(act_da[ai])] * act_gear[ai];\n"
       << "      float gain = act_g0[ai] + act_g1[ai]*len + act_g2[ai]*vel;\n"
       << "      float bias = act_b0[ai] + act_b1[ai]*len + act_b2[ai]" << ((rand & DR_ACT_DAMPING) ? " * act_damp_scale[uint(ai)*NBATCH+bid]" : "") << "*vel;\n"
       << "      float u = ctrl[u_off+uint(ai)];\n"
       << "#ifdef MJ_CTRL_LIMITED\n"
       << "      u = clamp(u, act_clo[ai], act_chi[ai]);\n"
       << "#endif\n"
       << "      float force = (gain * u + bias) * GSC(ai);\n"
       << "#ifdef MJ_FORCE_LIMITED\n"
       << "      force = clamp(force, act_flo[ai], act_fhi[ai]);\n"
       << "#endif\n"
       << "      fa += mom * force;\n"
       << "    }\n"
       << "  }\n"
       << "  fal[di-D0] = fa;\n"
       << "}\n";
    if(lim) for(const auto& c : lim->dof_frc)
      ss << "if (" << c.dof << " >= D0 && " << c.dof << " < D1) fal[" << c.dof << "-D0] = clamp(fal[" << c.dof << "-D0], " << fmt_float(c.lo) << "f, " << fmt_float(c.hi) << "f);\n";
  } else {
    ss << "for (int di=D0;di<D1;di++) fal[di-D0] = 0.0f;\n";
  }
  ss << "for (int di=D0;di<D1;di++) fgc[di-D0] = 0.0f;\n";
  if(any_gc) {
    ss << "for (int b=B0;b<B1;b++) {\n"
       << "  float gcb = body_gc[b]; if (gcb == 0.0f) continue;\n"
       << "  float m = body_mass[b] * gcb;\n"
       << "  float f[3] = float[](" << (r_grav ? "-m*GRV(0)" : "-m*" + fmt_float(gravity[0]) + "f") << ", " << (r_grav ? "-m*GRV(1)" : "-m*" + fmt_float(gravity[1]) + "f") << ", " << (r_grav ? "-m*GRV(2)" : "-m*" + fmt_float(gravity[2]) + "f") << ");\n"
       << "  for (int k=0;k<3;k++) f[k] *= MSC(b);\n"
       << "  float o[3]; for (int k=0;k<3;k++) o[k] = XIP(b,k) - subtree_com_out[uint(B0*3+k)*NBATCH+bid];\n"
       << "  float w[6] = float[](o[1]*f[2]-o[2]*f[1], o[2]*f[0]-o[0]*f[2], o[0]*f[1]-o[1]*f[0], f[0], f[1], f[2]);\n"
       << "  for (int a=b; a>0; a=body_par[a]) {\n"
       << "    for (int q=0;q<body_dofnum[a];q++) { int di = body_dofadr[a]+q; float dt=0.0f; for (int k=0;k<6;k++) dt += cdl[(di-D0)*6+k]*w[k]; fgc[di-D0] += dt; }\n"
       << "  }\n"
       << "}\n";
  }
  ss << "for (int di=D0;di<D1;di++) {\n"
     << "  uint o = uint(di)*NBATCH+bid;\n"
     << "  qfrc_actuator_out[o] = fal[di-D0];\n"
     << "  qfrc_smooth_out[o] = pas[di-D0] - bia[di-D0] + fal[di-D0] + fgc[di-D0];\n"
     << "  for (int k=0;k<6;k++) cdof_out[uint(di*6+k)*NBATCH+bid] = cdl[(di-D0)*6+k];\n"
     << "}\n";

  ss << "}\n";

  std::vector<std::string> in_names = {"xipos", "ximat", "xanchor", "xaxis", "xmat", "qpos", "qvel", "ctrl", "act_moment"};
  std::vector<std::string> out_names = {"qM_out", "qfrc_smooth_out", "subtree_com_out", "cinert_out", "cvel_out", "qfrc_actuator_out", "scratch", "cdof_out"};
  if(r_base) for(const char* n : {"mass_scale", "com_delta", "gain_scale"}) in_names.push_back(n);
  if(r_damp) in_names.push_back("dof_damp_scale");
  if(r_arm) in_names.push_back("dof_arm_scale");
  if(r_stiff) in_names.push_back("dof_stiff_scale");
  if(r_grav) in_names.push_back("gravity_v");
  if(rand & DR_ACT_DAMPING) in_names.push_back("act_damp_scale");
  in_names.push_back("ftab");
  if(sk) in_names.push_back("sleep_in");
  // worldのsubtree_comを求めるため、各木のrootの部分木質量/質量加重位置をワークグループ内で共有する
  const int lnmax = tree_fwd_lnmax(T);
  std::string header = "shared float fw_m[" + std::to_string(T * lnmax) + "];\nshared float fw_p[" + std::to_string(T * 3 * lnmax) + "];\n";
  std::string body = ss.str();
  if(ctab) externalize_const_tables(body, *ctab, ctab_base);
  return mkx::fast::compute_kernel("mjmlx_forward_tree", in_names, out_names, body, header);
}

struct EulerTree {
  TreeLayout dof;  // d0/d1だけ使う(木はdof_parentidから)
  int T = 0, maxD = 1;
  std::vector<float> table;  // [5T: d0,d1,j0,j1,boff][3J: type,qa,da][2nv: dampTotal,dampJoint]。boffは質量行列をブロックで持つときの先頭要素番号(密なときは0で未使用)
  bool ok = false;
};

inline EulerTree build_euler_tree(int nv, const std::vector<int>& dof_parentid, const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints, const std::vector<float>& damp_total, const std::vector<float>* damp_joint) {
  EulerTree E;
  std::vector<int> root(static_cast<size_t>(nv), 0);
  std::vector<int> d0, d1;
  for(int i = 0; i < nv; i++) {
    const int p = dof_parentid[static_cast<size_t>(i)];
    root[static_cast<size_t>(i)] = p < 0 ? i : root[static_cast<size_t>(p)];
    if(p >= 0 && p >= i) return E;
    if(root[static_cast<size_t>(i)] == i) { d0.push_back(i); d1.push_back(i + 1); }
    else if(root[static_cast<size_t>(i)] == root[static_cast<size_t>(i - 1)]) d1.back() = i + 1;
    else return E;  // 木がdof番号で連続でない
  }
  struct Rec { int type, qa, da; };
  std::vector<Rec> recs;
  for(size_t i = 0; i < simple_qa.size(); i++) recs.push_back({0, simple_qa[i], simple_da[i]});
  for(auto& [qa, da] : free_joints) recs.push_back({1, qa, da});
  for(auto& [qa, da] : ball_joints) recs.push_back({2, qa, da});
  std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) { return a.da < b.da; });
  E.T = static_cast<int>(d0.size());
  size_t jr = 0;
  std::vector<float> head;
  for(int t = 0; t < E.T; t++) {
    const size_t j0 = jr;
    while(jr < recs.size() && recs[jr].da < d1[static_cast<size_t>(t)]) {
      if(recs[jr].da < d0[static_cast<size_t>(t)]) return E;
      jr++;
    }
    for(float x : {static_cast<float>(d0[static_cast<size_t>(t)]), static_cast<float>(d1[static_cast<size_t>(t)]), static_cast<float>(j0), static_cast<float>(jr), 0.0f}) head.push_back(x);
    E.maxD = std::max(E.maxD, d1[static_cast<size_t>(t)] - d0[static_cast<size_t>(t)]);
  }
  if(jr != recs.size()) return E;
  E.table = head;
  for(auto& r : recs) for(int x : {r.type, r.qa, r.da}) E.table.push_back(static_cast<float>(x));
  for(int i = 0; i < nv; i++) { E.table.push_back(damp_total[static_cast<size_t>(i)]); E.table.push_back(damp_joint ? (*damp_joint)[static_cast<size_t>(i)] : 0.0f); }
  E.ok = E.T > 0;
  return E;
}

inline mkx::fast::Kernel<> make_euler_tree_kernel(const EulerTree& E, int nv, int nq, float dt, const std::vector<int>& simple_qa, const std::vector<int>& simple_da, const std::vector<std::pair<int, int>>& free_joints, const std::vector<std::pair<int, int>>& ball_joints, const std::vector<float>* damp_joint, const ImplicitDense* dd, bool block_m = false, const SleepSkip* sk = nullptr) {
  const int T = E.T, MD = E.maxD;
  size_t nj = simple_qa.size() + free_joints.size() + ball_joints.size();
  const std::string dt_str = euler_fmt_float(dt) + "f";
  std::ostringstream ss;
  ss << "const uint TY = " << tree_fwd_ty(T) << "u;\nuint ltid = gl_LocalInvocationID.x;\nuint LN = gl_WorkGroupSize.x / TY;\nuint lane = ltid % LN; uint ty = ltid / LN;\n"
     << "uint env = gl_WorkGroupID.x * LN + lane;\nuint NBATCH = gl_NumWorkGroups.x * LN;\n"
     << "const int n = " << nv << ";\nconst int MD = " << MD << ";\n"
     << "uint voff = env * uint(n);\nuint qoff = env * " << nq << "u;\n"
     << "for (int tt = int(ty); tt < " << T << "; tt += int(TY)) {\n"
     << "uint tid = uint(tt);\n"
     << "int D0 = int(etab[tid*5u]), D1 = int(etab[tid*5u+1u]), J0 = int(etab[tid*5u+2u]), J1 = int(etab[tid*5u+3u]);\n"
     << "const uint JB = " << 5 * T << "u; const uint DB = " << 5 * T + 3 * nj << "u;\n"
     << "uint BO = uint(etab[tid*5u+4u]);\n"
     << "int sz = D1 - D0;\n";
  // どの関節にも属さないqposはそのまま写す(先頭スレッドだけ)
  std::set<int> touched;
  for(int qa : simple_qa) touched.insert(qa);
  for(auto& [qa, da] : free_joints) { (void)da; for(int i = 0; i < 7; i++) touched.insert(qa + i); }
  for(auto& [qa, da] : ball_joints) { (void)da; for(int i = 0; i < 4; i++) touched.insert(qa + i); }
  bool any_untouched = false;
  std::ostringstream cp;
  for(int i = 0; i < nq; i++) if(touched.find(i) == touched.end()) { any_untouched = true; cp << "  qpos_out[qoff+" << i << "u] = qpos_in[qoff+" << i << "u];\n"; }
  if(sk) {
    // 眠っていて起こされなかった木は積分しない(出力は書かない。sleepカーネルが元のqposに戻してqvel=0にする)。起こされた木は、飛ばしたkin/forwardの前stepの出力が今のqposで正しいので、そのまま積分する。木0が眠っていても写しは先頭スレッドが済ませてから抜ける。
    if(any_untouched) ss << "if (tid == 0u) {\n" << cp.str() << "}\n";
    ss << "{ int slot_ = int(etab[" << 5 * T + 3 * nj + 2 * nv << "u+tid]); if (slot_ >= 0 && " << sk->cond("slot_", "NBATCH", "env") << " && sleep_wake[uint(slot_)*NBATCH+env] < 0.5) continue; }\n";
  }
  ss
     << "float A[MD*MD];\n"
     << (block_m ? "for (int i = 0; i < sz; i++) for (int k = 0; k <= i; k++) A[i*MD+k] = qM[(BO+uint(i*(i+1)/2+k))*NBATCH+env];\n"
                 : "for (int i = 0; i < sz; i++) for (int k = 0; k <= i; k++) A[i*MD+k] = qM[uint((D0+i)*n+D0+k)*NBATCH+env];\n");
  if(damp_joint) {
    ss << "for (int i = 0; i < sz; i++) {\n"
       << "  float dT = etab[DB+uint(D0+i)*2u], dJ = etab[DB+uint(D0+i)*2u+1u];\n"
       << "  A[i*MD+i] += " << dt_str << " * dJ * damp_scale[uint(D0+i)*NBATCH+env];\n"
       << "  A[i*MD+i] += " << dt_str << " * (dT - dJ);\n"
       << "}\n";
  } else {
    ss << "for (int i = 0; i < sz; i++) A[i*MD+i] += " << dt_str << " * etab[DB+uint(D0+i)*2u];\n";
  }
  if(dd && !dd->empty()) {
    const std::string h = dt_str;
    auto ctrl = [&](int ai) {
      std::string u = "ctrl_in[env*" + std::to_string(dd->nu) + "u+" + std::to_string(ai) + "u]";
      if(dd->ctrl_limited[static_cast<size_t>(ai)]) u = "clamp(" + u + ", " + euler_fmt_float(dd->ctrl_lo[static_cast<size_t>(ai)]) + "f, " + euler_fmt_float(dd->ctrl_hi[static_cast<size_t>(ai)]) + "f)";
      return u;
    };
    for(auto& d : dd->diags) {
      std::string c = "0.0f";
      for(auto& [ai, k] : d.ck) c += " + " + euler_fmt_float(k) + "f*" + ctrl(ai);
      ss << "if (" << d.dof << " >= D0 && " << d.dof << " < D1) A[(" << d.dof << "-D0)*(MD+1)] += " << h << " * (" << c << ");\n";
    }
  }
  ss << "for (int i = 0; i < sz; i++) A[i*MD+i] += 1e-6f;\n"
     << "float rhs[MD]; float y[MD]; float qacc[MD]; float nqv[MD];\n"
     << "for (int i = 0; i < sz; i++) rhs[i] = qfrc_smooth[uint(D0+i)*NBATCH+env] + qfrc_constraint[voff+uint(D0+i)];\n"
     << "for (int j = 0; j < sz; j++) {\n"
     << "  float s = 0.0f;\n"
     << "  for (int k = 0; k < j; k++) { float v = A[j*MD+k]; s += v*v; }\n"
     << "  float diagv = A[j*MD+j] - s;\n"
     << "  diagv = sqrt(max(diagv, 1e-6f));\n"
     << "  A[j*MD+j] = diagv;\n"
     << "  for (int i = j+1; i < sz; i++) {\n"
     << "    float s2 = 0.0f;\n"
     << "    for (int k = 0; k < j; k++) s2 += A[i*MD+k] * A[j*MD+k];\n"
     << "    A[i*MD+j] = (A[i*MD+j] - s2) / diagv;\n"
     << "  }\n"
     << "}\n"
     << "for (int i = 0; i < sz; i++) {\n"
     << "  float s = 0.0f;\n"
     << "  for (int k = 0; k < i; k++) s += A[i*MD+k] * y[k];\n"
     << "  y[i] = (rhs[i] - s) / A[i*MD+i];\n"
     << "}\n"
     << "for (int i = sz-1; i >= 0; i--) {\n"
     << "  float s = 0.0f;\n"
     << "  for (int k = i+1; k < sz; k++) s += A[k*MD+i] * qacc[k];\n"
     << "  qacc[i] = (y[i] - s) / A[i*MD+i];\n"
     << "}\n"
     << "for (int i = 0; i < sz; i++) {\n"
     << "  float v = qvel_in[voff+uint(D0+i)] + qacc[i] * " << dt_str << ";\n"
     << "  nqv[i] = clamp(v, -1e4f, 1e4f);\n"
     << "  qvel_out[voff+uint(D0+i)] = nqv[i];\n"
     << "  qacc_out[voff+uint(D0+i)] = qacc[i];\n"
     << "}\n"
     // 関節ごとにqposを進める(0=hinge/slide、1=free、2=ball)
     << "for (int jj = J0; jj < J1; jj++) {\n"
     << "  int ty = int(etab[JB+uint(jj)*3u]), qa = int(etab[JB+uint(jj)*3u+1u]), da = int(etab[JB+uint(jj)*3u+2u]) - D0;\n"
     << "  if (ty == 0) {\n"
     << "    qpos_out[qoff+uint(qa)] = qpos_in[qoff+uint(qa)] + " << dt_str << " * nqv[da];\n"
     << "  } else {\n"
     << "    int pq = qa; int wv = da;\n"
     << "    if (ty == 1) {\n"
     << "      for (int k = 0; k < 3; k++) qpos_out[qoff+uint(qa+k)] = qpos_in[qoff+uint(qa+k)] + " << dt_str << " * nqv[da+k];\n"
     << "      pq = qa + 3; wv = da + 3;\n"
     << "    }\n"
     << "    float w0 = nqv[wv], w1 = nqv[wv+1], w2 = nqv[wv+2];\n"
     << "    float wnorm = sqrt(w0*w0+w1*w1+w2*w2);\n"
     << "    float angle = " << dt_str << " * wnorm;\n"
     << "    float ha = angle * 0.5f;\n"
     << "    float sinha = (wnorm > 1e-12f) ? sin(ha)/wnorm : 0.5f*" << dt_str << ";\n"
     << "    float cosha = cos(ha);\n"
     << "    float dq0=cosha, dq1=sinha*w0, dq2=sinha*w1, dq3=sinha*w2;\n"
     << "    float q0=qpos_in[qoff+uint(pq)], q1=qpos_in[qoff+uint(pq+1)], q2=qpos_in[qoff+uint(pq+2)], q3=qpos_in[qoff+uint(pq+3)];\n"
     << "    float nq0=q0*dq0-q1*dq1-q2*dq2-q3*dq3;\n"
     << "    float nq1=q0*dq1+q1*dq0+q2*dq3-q3*dq2;\n"
     << "    float nq2=q0*dq2-q1*dq3+q2*dq0+q3*dq1;\n"
     << "    float nq3=q0*dq3+q1*dq2-q2*dq1+q3*dq0;\n"
     << "    float qn=sqrt(nq0*nq0+nq1*nq1+nq2*nq2+nq3*nq3);\n"
     << "    float inv_qn=(qn>1e-12f)?1.0f/qn:1.0f;\n"
     << "    qpos_out[qoff+uint(pq)]=nq0*inv_qn; qpos_out[qoff+uint(pq+1)]=nq1*inv_qn; qpos_out[qoff+uint(pq+2)]=nq2*inv_qn; qpos_out[qoff+uint(pq+3)]=nq3*inv_qn;\n"
     << "  }\n"
     << "}\n";
  if(any_untouched && !sk) ss << "if (tid == 0u) {\n" << cp.str() << "}\n";
  ss << "}\n";

  std::vector<std::string> in_names = {"qM", "qfrc_smooth", "qfrc_constraint", "qvel_in", "qpos_in"};
  if(damp_joint) in_names.push_back("damp_scale");
  if(dd && dd->uses_ten()) in_names.push_back("ten_in");
  if(dd && dd->uses_ctrl()) in_names.push_back("ctrl_in");
  in_names.push_back("etab");
  if(sk) { in_names.push_back("sleep_in"); in_names.push_back("sleep_wake"); }
  return mkx::fast::compute_kernel("mjmlx_euler_tree", in_names, {"qpos_out", "qvel_out", "qacc_out"}, ss.str(), "");
}

// 質量行列を木ごとのブロック(下三角パック、n(n+1)/2個)で持つ配置。forward木とeuler木のdof範囲が一致するときだけ成立する(一致しなければ密のまま)。
// 要素(i,j)(木内の相対番号、i>=j)は env を最内にして [(boff + i(i+1)/2 + j) * B + env]。
struct BlockMPlan {
  bool ok = false;
  int mbs = 0;                    // 1envあたりの要素数
  std::vector<int> fwd_off, eul_off;  // forward木・euler木ごとの先頭要素
  std::vector<float> dof_tab;     // dofごと [木のd0, d1, boff](ソルバ用)
};
inline BlockMPlan plan_block_m(const TreeLayout& L, const EulerTree& E, int nv) {
  BlockMPlan P;
  std::vector<std::pair<int, int>> fr;
  for(int t = 0; t < L.T; t++) if(L.d1[static_cast<size_t>(t)] > L.d0[static_cast<size_t>(t)]) fr.push_back({L.d0[static_cast<size_t>(t)], L.d1[static_cast<size_t>(t)]});
  if(static_cast<int>(fr.size()) != E.T) return P;
  for(int t = 0; t < E.T; t++) if(fr[static_cast<size_t>(t)].first != static_cast<int>(E.table[static_cast<size_t>(t) * 5]) || fr[static_cast<size_t>(t)].second != static_cast<int>(E.table[static_cast<size_t>(t) * 5 + 1])) return P;
  P.eul_off.assign(static_cast<size_t>(E.T), 0);
  P.fwd_off.assign(static_cast<size_t>(L.T), 0);
  P.dof_tab.assign(static_cast<size_t>(nv) * 3, 0.0f);
  int run = 0, k = 0;
  for(int t = 0; t < L.T; t++) {
    const int d0 = L.d0[static_cast<size_t>(t)], d1 = L.d1[static_cast<size_t>(t)], n = d1 - d0;
    if(n <= 0) continue;
    P.fwd_off[static_cast<size_t>(t)] = run;
    P.eul_off[static_cast<size_t>(k++)] = run;
    for(int d = d0; d < d1; d++) { P.dof_tab[static_cast<size_t>(d) * 3] = static_cast<float>(d0); P.dof_tab[static_cast<size_t>(d) * 3 + 1] = static_cast<float>(d1); P.dof_tab[static_cast<size_t>(d) * 3 + 2] = static_cast<float>(run); }
    run += n * (n + 1) / 2;
  }
  P.mbs = std::max(run, 1);
  P.ok = true;
  return P;
}

} // namespace mjmlx::mkx_kernels
