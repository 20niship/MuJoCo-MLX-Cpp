#pragma once
// Vendored from 20niship/mlx-cross-platform tests/mujoco/solver.hpp at commit 3202339e12231f3a68f9ee67e0b6085a33c52286.

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "flex.hpp"
#include "rand_flags.hpp"

// MuJoCo-MLX-Cpp
// make_solver_source逐語GLSL移植。MetalのthreadgroupメモリはGLSLのshared変数、threadgroup_barrier(mem_device[|mem_threadgroup])はbarrier()+memoryBarrierBuffer()[+memoryBarrierShared()]に対応させ、use_pyramidal/refsafeはモデル設定で生成テキスト自体が変わるため元のC++条件分岐構造をそのまま踏襲した。

namespace mjmlx::mkx_kernels {

namespace detail_solver {
inline std::string solver_fmt_float(float x) {
  std::ostringstream ss;
  ss << x;
  std::string s = ss.str();
  if(s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
  return s;
}
} // namespace detail_solver

// 等式拘束 connect / weld の1本分の静的な構造(モデル読込後に変わらない値)。GLSLにはbody id・dofリスト・行番号をリテラルとして埋め込み、実行時の分岐を持たない。
// 数値(アンカー・相対姿勢・solref/solimp・invweight)は cw_tab(1本24float)から読む。
struct EqCwSpec {
  bool weld = false;       // false=connect(3行), true=weld(6行)
  int b1 = 0, b2 = 0;      // body id(0=world)
  int rid1 = 0, rid2 = 0;  // 各bodyのbody_rootid
  std::vector<int> dofs1, dofs2;  // 各bodyのヤコビアンに寄与するdof(祖先の関節のdof)
  std::vector<int> kind1, kind2, end1, end2;  // dofs*と同じ並び。kind: 0=hinge/slide 1=ball/free回転 2=free並進、end: 同じbodyの最後のdofのリスト内位置(Jdot*v用)
  int eq_id = 0;           // mjModelでの等式番号(eq_active入力のindex。eq_toggle有効時のみ使う)
  int rows() const { return weld ? 6 : 3; }
};
constexpr int EQ_CW_STRIDE = 24;

namespace detail_solver {
// connect/weld の拘束行を作るGLSL。rowbase行目から連続して並べ、constraint k は tid == k % nv のスレッドが担当する。
// MuJoCo mj_instantiateEquality と同じ: 位置誤差 cp=p1-p2、weld回転誤差 cr=(conj(q2)*q1*relq).xyz*torquescale、
// ヤコビアンは並進が jacp(p1,b1)-jacp(p2,b2)、回転が torquescale*0.5*(q0*I - [qv]x)*R2^T*(jacr1-jacr2)。
// solimpの重み(imp)は6行(weld)または3行(connect)全体のノルムで共通に決まる。
inline std::string gen_cw_block(const std::vector<EqCwSpec>& cw, int nv, int rowbase, bool eq_toggle) {
  std::ostringstream o;
  auto pos_expr = [](int b) { return b == 0 ? std::string("vec3(0.0f)") : "vec3(BXP(" + std::to_string(b) + ",0),BXP(" + std::to_string(b) + ",1),BXP(" + std::to_string(b) + ",2))"; };
  auto mat_expr = [](int b) {
    if(b == 0) return std::string("mat3(1.0f)");
    std::string s = "mat3(", n = std::to_string(b);
    const int idx[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};  // GLSLのmat3は列優先。xmatは行優先なので転置して並べる
    for(int i = 0; i < 9; i++) s += std::string(i ? "," : "") + "BXM(" + n + "," + std::to_string(idx[i]) + ")";
    return s + ")";
  };
  auto quat_expr = [](int b) { return b == 0 ? std::string("vec4(1.0f,0.0f,0.0f,0.0f)") : "vec4(BXQ(" + std::to_string(b) + ",0),BXQ(" + std::to_string(b) + ",1),BXQ(" + std::to_string(b) + ",2),BXQ(" + std::to_string(b) + ",3))"; };
  o << "#define BXP(b,c) bxpos_in[uint((b)*3+(c))*NBATCH+bid]\n"
    << "#define BXM(b,i) bxmat_in[uint((b)*9+(i))*NBATCH+bid]\n"
    << "#define BXQ(b,i) bxquat_in[uint((b)*4+(i))*NBATCH+bid]\n";
  int row = rowbase;
  for(size_t k = 0; k < cw.size(); k++) {
    const EqCwSpec& e = cw[k];
    const int nr = e.rows();
    const std::string R0 = std::to_string(row);
    o << "if (int(tid) == " << (int)(k % nv) << ") {\n"
      << "  const int cw_tp = " << (int)k * EQ_CW_STRIDE << ";\n"
      << "  vec3 cw_p1 = " << pos_expr(e.b1) << " + " << mat_expr(e.b1) << " * vec3(cw_tab[cw_tp+0],cw_tab[cw_tp+1],cw_tab[cw_tp+2]);\n"
      << "  vec3 cw_p2 = " << pos_expr(e.b2) << " + " << mat_expr(e.b2) << " * vec3(cw_tab[cw_tp+3],cw_tab[cw_tp+4],cw_tab[cw_tp+5]);\n"
      << "  vec3 cw_cp = cw_p1 - cw_p2;\n"
      << "  float cw_pn = length(cw_cp);\n";
    if(e.weld) {
      o << "  float cw_ts = cw_tab[cw_tp+10];\n"
        << "  vec4 cw_q2 = " << quat_expr(e.b2) << ";\n"
        << "  vec4 cw_qe = cw_qmul(vec4(cw_q2.x,-cw_q2.yzw), cw_qmul(" << quat_expr(e.b1) << ", vec4(cw_tab[cw_tp+6],cw_tab[cw_tp+7],cw_tab[cw_tp+8],cw_tab[cw_tp+9])));\n"
        << "  vec3 cw_cr = cw_qe.yzw * cw_ts;\n"
        << "  cw_pn = sqrt(dot(cw_cp,cw_cp) + dot(cw_cr,cw_cr));\n";
    }
    o << "  for (int di = 0; di < NV; di++) {";
    for(int r = 0; r < nr; r++) o << " J(" << R0 << "+" << r << ",di) = 0.0f;";
    o << " }\n";
    for(int side = 0; side < 2; side++) {
      const std::vector<int>& dl = side == 0 ? e.dofs1 : e.dofs2;
      if(dl.empty()) continue;  // world、または可動dofを持たないbody
      const int rid = side == 0 ? e.rid1 : e.rid2;
      const char* sg = side == 0 ? "+=" : "-=";
      o << "  { const int cw_dl[" << dl.size() << "] = int[" << dl.size() << "](";
      for(size_t i = 0; i < dl.size(); i++) o << (i ? "," : "") << dl[i];
      o << ");\n"
        << "    vec3 cw_o = " << (side == 0 ? "cw_p1" : "cw_p2") << " - vec3(SCOM(" << rid * 3 << "),SCOM(" << rid * 3 + 1 << "),SCOM(" << rid * 3 + 2 << "));\n"
        << "    for (int ii = 0; ii < " << dl.size() << "; ii++) {\n"
        << "      int di = cw_dl[ii];\n"
        << "      vec3 cw_ax = vec3(CDOF(di*6),CDOF(di*6+1),CDOF(di*6+2));\n"
        << "      vec3 cw_jl = vec3(CDOF(di*6+3),CDOF(di*6+4),CDOF(di*6+5)) + cross(cw_ax, cw_o);\n"
        << "      J(" << R0 << "+0,di) " << sg << " cw_jl.x; J(" << R0 << "+1,di) " << sg << " cw_jl.y; J(" << R0 << "+2,di) " << sg << " cw_jl.z;\n";
      if(e.weld) o << "      J(" << R0 << "+3,di) " << sg << " cw_ax.x; J(" << R0 << "+4,di) " << sg << " cw_ax.y; J(" << R0 << "+5,di) " << sg << " cw_ax.z;\n";
      o << "    }\n  }\n";
    }
    if(e.weld) {
      o << "  for (int di = 0; di < NV; di++) {\n"
        << "    vec3 cw_w = vec3(J(" << R0 << "+3,di),J(" << R0 << "+4,di),J(" << R0 << "+5,di));\n";
      if(e.b2 != 0) o << "    cw_w = cw_w * " << mat_expr(e.b2) << ";\n";  // R2^T * w
      o << "    vec3 cw_jr = (0.5f*cw_ts) * (cw_qe.x*cw_w - cross(cw_qe.yzw, cw_w));\n"
        << "    J(" << R0 << "+3,di) = cw_jr.x; J(" << R0 << "+4,di) = cw_jr.y; J(" << R0 << "+5,di) = cw_jr.z;\n  }\n";
    }
    o << "  float cw_k, cw_b, cw_i;\n"
      << "  efc_kbi(cw_tab[cw_tp+11], cw_tab[cw_tp+12], cw_tab[cw_tp+13], cw_tab[cw_tp+14], cw_tab[cw_tp+15], cw_tab[cw_tp+16], cw_tab[cw_tp+17], cw_pn, cw_k, cw_b, cw_i);\n";
    for(int r = 0; r < nr; r++) {
      const std::string rr = R0 + "+" + std::to_string(r);
      const std::string pos = r < 3 ? "cw_cp[" + std::to_string(r) + "]" : "cw_cr[" + std::to_string(r - 3) + "]";
      o << "  { float cw_v = 0.0f; for (int di = 0; di < NV; di++) cw_v += J(" << rr << ",di) * qvel_in[qv_off + di];\n"
        << "    efc_D(" << rr << ") = 1.0f / max(cw_tab[cw_tp+" << (r < 3 ? 18 : 19) << "] * (1.0f - cw_i) / cw_i, MJMINVAL_CV)" << (eq_toggle ? " * EQ_ACT(" + std::to_string(e.eq_id) + ")" : "") << ";\n"
        << "    efc_aref(" << rr << ") = -cw_b * cw_v - cw_k * cw_i * " << pos << ";\n"
        << "    efc_floss(" << rr << ") = -1.0f; }\n";
    }
    // MuJoCo 4.0 mj_Jdotv: aref -= Jdot*v(connect/weldの行)。点p(body固定)の加速度のqacc=0分。cdof_dotはmj_comVelと同じく親からの累積cvelとのcrossMotion(ball/free回転はmj_jacDot同様にbodyの最終cvel)で作る。
    o << "  vec3 cw_jdv[2], cw_jrdv[2], cw_om[2];\n  cw_jdv[0] = cw_jdv[1] = cw_jrdv[0] = cw_jrdv[1] = cw_om[0] = cw_om[1] = vec3(0.0f);\n";
    for(int side = 0; side < 2; side++) {
      const std::vector<int>& dl = side == 0 ? e.dofs1 : e.dofs2;
      if(dl.empty()) continue;
      const std::vector<int>& kd = side == 0 ? e.kind1 : e.kind2;
      const std::vector<int>& en = side == 0 ? e.end1 : e.end2;
      const std::string n = std::to_string(dl.size()), sd = std::to_string(side);
      auto arr = [&](const std::vector<int>& v) { std::string a; for(size_t i = 0; i < v.size(); i++) a += (i ? "," : "") + std::to_string(v[i]); return a; };
      o << "  { const int jd_dl[" << n << "] = int[" << n << "](" << arr(dl) << ");\n"
        << "    const int jd_kd[" << n << "] = int[" << n << "](" << arr(kd) << ");\n"
        << "    const int jd_en[" << n << "] = int[" << n << "](" << arr(en) << ");\n"
        << "    vec3 jd_pa[" << dl.size() + 1 << "], jd_pl[" << dl.size() + 1 << "];\n"
        << "    jd_pa[0] = vec3(0.0f); jd_pl[0] = vec3(0.0f);\n"
        << "    for (int k = 0; k < " << n << "; k++) { int di = jd_dl[k]; float qv = qvel_in[qv_off + di];\n"
        << "      jd_pa[k+1] = jd_pa[k] + qv * vec3(CDOF(di*6),CDOF(di*6+1),CDOF(di*6+2));\n"
        << "      jd_pl[k+1] = jd_pl[k] + qv * vec3(CDOF(di*6+3),CDOF(di*6+4),CDOF(di*6+5)); }\n"
        << "    vec3 jd_om = jd_pa[" << n << "];\n"
        << "    vec3 jd_off = cw_p" << side + 1 << " - vec3(SCOM(" << (side == 0 ? e.rid1 : e.rid2) * 3 << "),SCOM(" << (side == 0 ? e.rid1 : e.rid2) * 3 + 1 << "),SCOM(" << (side == 0 ? e.rid1 : e.rid2) * 3 + 2 << "));\n"
        << "    vec3 jd_pv = jd_pl[" << n << "] + cross(jd_om, jd_off);\n"
        << "    vec3 jd_a = vec3(0.0f), jd_r = vec3(0.0f);\n"
        << "    for (int k = 0; k < " << n << "; k++) { int di = jd_dl[k]; float qv = qvel_in[qv_off + di];\n"
        << "      vec3 ax = vec3(CDOF(di*6),CDOF(di*6+1),CDOF(di*6+2)), lv = vec3(CDOF(di*6+3),CDOF(di*6+4),CDOF(di*6+5));\n"
        << "      vec3 cda = vec3(0.0f), cdl = vec3(0.0f);\n"
        << "      if (jd_kd[k] != 2) { int pe = (jd_kd[k] == 1) ? jd_en[k] + 1 : k; cda = cross(jd_pa[pe], ax); cdl = cross(jd_pa[pe], lv) + cross(jd_pl[pe], ax); }\n"
        << "      jd_a += qv * (cdl + cross(cda, jd_off) + cross(ax, jd_pv)); jd_r += qv * cda; }\n"
        << "    cw_jdv[" << sd << "] = jd_a; cw_jrdv[" << sd << "] = jd_r; cw_om[" << sd << "] = jd_om; }\n";
    }
    o << "  { vec3 cw_dj = cw_jdv[0] - cw_jdv[1];\n"
      << "    efc_aref(" << R0 << "+0) -= cw_dj.x; efc_aref(" << R0 << "+1) -= cw_dj.y; efc_aref(" << R0 << "+2) -= cw_dj.z; }\n";
    if(e.weld) {
      o << "  { vec4 cw_q1 = " << quat_expr(e.b1) << ";\n"
        << "    vec4 cw_rel = vec4(cw_tab[cw_tp+6],cw_tab[cw_tp+7],cw_tab[cw_tp+8],cw_tab[cw_tp+9]);\n"
        << "    vec4 cw_q0r = cw_qmul(cw_q1, cw_rel);\n"
        << "    vec4 cw_nq1 = vec4(cw_q2.x, -cw_q2.yzw);\n"
        << "    vec3 cw_dom = cw_om[0] - cw_om[1];\n"
        << "    vec4 cw_qd0 = 0.5f * cw_qmul(vec4(0.0f, cw_om[0]), cw_q1);\n"
        << "    vec4 cw_qd0r = cw_qmul(cw_qd0, cw_rel);\n"
        << "    vec4 cw_qd1 = 0.5f * cw_qmul(vec4(0.0f, cw_om[1]), cw_q2);\n"
        << "    vec4 cw_nqd1 = vec4(cw_qd1.x, -cw_qd1.yzw);\n"
        << "    vec4 cw_t1 = cw_qmul(cw_qmul(cw_nqd1, vec4(0.0f, cw_dom)), cw_q0r);\n"
        << "    vec4 cw_t2 = cw_qmul(cw_qmul(cw_nq1, vec4(0.0f, cw_jrdv[0] - cw_jrdv[1])), cw_q0r);\n"
        << "    vec4 cw_t3 = cw_qmul(cw_qmul(cw_nq1, vec4(0.0f, cw_dom)), cw_qd0r);\n"
        << "    vec3 cw_rj = 0.5f * (cw_t1.yzw + cw_t2.yzw + cw_t3.yzw) * cw_ts;\n"
        << "    efc_aref(" << R0 << "+3) -= cw_rj.x; efc_aref(" << R0 << "+4) -= cw_rj.y; efc_aref(" << R0 << "+5) -= cw_rj.z; }\n";
    }
    o << "}\n";
    row += nr;
  }
  o << "barrier();\n";
  return o.str();
}
} // namespace detail_solver

// ホスト側のscratch確保量(batched.cppのsolver_scratch_per_env)と一致させる責務を持つ、カーネルが1envあたり使うfloat数。
// 小さいモデル(nv<=32)は拘束行列などをworkgroup共有メモリに置く。globalメモリのレイテンシ(数百cycle)が直列部分を支配するため。
// 共有メモリに載せるため拘束行数の上限を下げる(超過分の接触は落ちる)。MJMLX_SOLVER_SHARED=0で無効。
inline bool solver_use_shared(int nv) { static const bool on = !getenv("MJMLX_SOLVER_SHARED") || atoi(getenv("MJMLX_SOLVER_SHARED")) != 0; return on && nv <= 32; }
// 拘束行が溢れたとき、接触を貫入の深い順に残す(既定on)。MJMLX_OVERFLOW_PRIORITY=0で従来(接触の並び順で打ち切り)。溢れない場合はどちらも同じ。
inline bool solver_overflow_priority() { static const bool on = !getenv("MJMLX_OVERFLOW_PRIORITY") || atoi(getenv("MJMLX_OVERFLOW_PRIORITY")) != 0; return on; }
// 1envあたりの接触数・拘束行数の上限(超過分の接触は落ちる)。小さいほどscratchが小さくキャッシュに載りやすい。
// 指定値(config)>0ならそれ、無ければfree joint数から決める(10個以下は従来の128/256のまま)。
// cg_iters: Newton 1反復あたりのCG回数。物体が多いとnvが大きく、30回ではimpratioが大きいモデルが収束せず発散する(50物体+impratio=10で確認)ので100にする。
// fast: 物体が多いシーン(free jointが11個以上)向けの並列化版solver(globalメモリ版のみ)。10個以下は従来と同じカーネルを使う。
inline bool solver_fast_default(int nfree) { return nfree > 10; }
struct SolverLimits { int max_con, max_efc, cg_iters; bool fast = false; float cg_tol = 0.0f; };  // cg_tol>0: fast版のCG打ち切りを上書き(flexは1e-3だとCPUとの差が増える)
inline SolverLimits solver_limits(int nv, int nfree, int req_con = 0, int req_efc = 0, int req_cg = 0) {
  auto pick = [](int req, int def) { return req > 0 ? req : def; };
  const int con = std::max(1, pick(req_con, std::max(128, 8 * nfree)));
  const int efc = std::max(16, pick(req_efc, std::max(256, 24 * nfree)));
  const int cg = pick(req_cg, nfree > 10 ? 100 : 30);
  return {con, solver_use_shared(nv) ? std::min(efc, 72) : efc, cg, solver_fast_default(nfree) && !solver_use_shared(nv)};
}

// H領域はCGの作業ベクトル(r,p,Ap)3本=3*nvも兼ねるため、nv<3でもあふれないようmax(nv*nv, 3*nv)とる。
inline int solver_h_floats(int nv) { return std::max(nv * nv, 3 * nv); }
// elliptic=true(楕円錐)は錐のHessian(3*max_efc)と錐パラメータ(3*max_efc)の領域を末尾に足す。
// fast版: 拘束行ごとの非零列リスト(最大SP_KR本)と、dofごとの非零行リスト(最大SP_KC本)、Jacobi前処理の対角を末尾に足す(物体が多いとJは疎なので密行列の積を避ける)。
constexpr int SP_KR = 24, SP_KC = 48;
// sparse(MJMLX_SOLVER_SPARSE=1): ヤコビアンを密(max_efc x nv)で持たず、行ごとの(列番号,値)リストと列ごとの(行番号,値)リストだけで持つ。列のリスト長はSP_KC_Sまで(超えた列は行を走査して引く)。
constexpr int SP_KC_S = 64;
inline int solver_fast_floats(int nv, int max_efc, bool sparse = false) { return sparse ? max_efc * (2 * SP_KR + 1) + nv * (2 * SP_KC_S + 2) : max_efc * (SP_KR + 1) + nv * (SP_KC + 2); }
// compact(質量行列をブロックで持つとき=MJMLX_BLOCK_M=1)の非共有メモリ版は、nv*nvの領域を持たない: Hはcg_r/p/Apの3*nvだけ(密なコレスキーは共有メモリ版のみ)、接触ヤコビアンの作業領域jacp_tmpはfast版ならスレッドのlocal配列。
inline int solver_h_scratch(int nv, bool compact) { return (compact && !solver_use_shared(nv)) ? 3 * nv : solver_h_floats(nv); }
inline int solver_jacp_floats(int nv, bool fast, bool compact) { return (compact && fast) ? 0 : 3 * nv * nv; }
inline int solver_scratch_floats(int nv, int max_efc, bool elliptic = false, bool fast = false, bool compact = false, bool sparse = false) { return solver_h_scratch(nv, compact) + (sparse ? 0 : max_efc * nv) + 7 * max_efc + 5 * nv + solver_jacp_floats(nv, fast, compact) + (elliptic ? 6 * max_efc : 0) + (fast ? solver_fast_floats(nv, max_efc, sparse) : 0); }
// sparse用: 接触ペアごとの関与dofリスト(pair_dofs: 1ペア SP_KR+1 float = [個数, dof昇順...])。sparse可能かの判定のため、ペアあたりの最大dof数も返す。
constexpr int SP_PD = SP_KR + 1;

inline mkx::fast::Kernel<> make_solver_kernel(int nb, int nv, int nq, float timestep, bool use_pyramidal, bool refsafe, float impratio, int solver_iters, int cg_iters, int nlim, int nfl, int ntlim = 0, int ntfl = 0, int neq = 0, int nteq = 0, bool export_qacc = false, int rand = 0, int nblim = 0, std::vector<EqCwSpec> cw = {}, bool cfrc_wrench = false, bool elliptic = false, bool eq_toggle = false, bool no_contact = false, bool warmstart = false, SolverLimits limits = {128, 256, 30}, bool block_m = false, bool sparse = false, int flex_nrigid = -1, int flex_edge_rows = 0) {
  using namespace detail_solver;
  if(warmstart && !solver_use_shared(nv)) warmstart = false;  // 共有メモリ版のみ対応(非共有版は従来どおり0始点)
  if(warmstart) export_qacc = true;  // 次stepの初期値にするため、拘束が無いenvでもqaccを必ず書く
  // fast版は前処理付きCGの打ち切りを緩める(1e-6だと反復上限まで回り、1e-3でも物体の挙動(高さ・速度)は変わらず約1.6倍速い)。
  const float cg_tol = getenv("MJMLX_CGTOL") ? (float)atof(getenv("MJMLX_CGTOL")) : (limits.cg_tol > 0.0f ? limits.cg_tol : (limits.fast && !solver_use_shared(nv) ? 1e-3f : 1e-6f));
  const float gtol_rel = getenv("MJMLX_GTOL") ? (float)atof(getenv("MJMLX_GTOL")) : (warmstart ? 1e-8f : 1e-10f);  // Newton反復の打ち切り閾値(勾配ノルム2乗の初期値比)。0で無効。warmstartは1e-8まで緩める(1e-6だとGo2のCPU差が緩やかな動きで数倍に増える。1e-10との速度差は物理stepで約1.5%)
  const float newton_tol = getenv("MJMLX_NTOL") ? (float)atof(getenv("MJMLX_NTOL")) : 1e-4f;  // Newton減少量(g.s)がtrace(M)のこの倍未満なら収束とみなす(CPUとの差は1e-4でも変わらない)。0で無効
  // tendonの拘束行があるモデルは、スレッドごとに判定する早期打ち切り(Newtonのbreakと同じ理由)を出さない。CIのlavapipeで一部のスレッドだけ抜けてbarrierがずれ、qvelが発散した。
  const float ls_tol = (ntlim + ntfl + nteq > 0) ? 0.0f : (getenv("MJMLX_LSTOL") ? (float)atof(getenv("MJMLX_LSTOL")) : 1e-3f);  // 直線探索の二分法を、導関数が初期勾配のこの割合未満で打ち切る。0で無効
  const int max_efc              = limits.max_efc;
  const bool use_shared          = solver_use_shared(nv);
  const bool fast                = limits.fast && !use_shared;
  if(sparse && !(fast && block_m && ntlim + ntfl + nteq == 0 && cw.empty() && nblim == 0 && !warmstart)) throw std::logic_error("mjmlx solver: sparseはfast+block_m・tendon/connect/weld/ball limit無し・warmstart無しが前提");
  const int sp_kc                = sparse ? SP_KC_S : SP_KC;
  const int contact_stride       = 8;
  const int max_contacts_per_env = limits.max_con;

  int S_H             = 0;
  int S_J             = S_H + solver_h_scratch(nv, block_m);
  int S_D             = S_J + (sparse ? 0 : max_efc * nv);
  int S_AREF          = S_D + max_efc;
  int S_FORCE         = S_AREF + max_efc;
  int S_GRAD          = S_FORCE + max_efc;
  int S_SEARCH        = S_GRAD + nv;
  int S_QACC          = S_SEARCH + nv;
  int S_MA            = S_QACC + nv;
  int S_JAREF         = S_MA + nv;
  int S_ACTIVE        = S_JAREF + max_efc;
  int S_MV            = S_ACTIVE + max_efc;
  int S_JV            = S_MV + nv;
  int S_JACP          = S_JV + max_efc;
  int S_FLOSS         = S_JACP + solver_jacp_floats(nv, fast, block_m);  // 接触を並列に組むためスレッド(dof)ごとに3*nvを持つ
  int S_CH            = S_FLOSS + max_efc;  // 楕円錐: 接触ごとの3x3 Hessian(行r,列k -> S_CH + 3r+k)
  int S_CP            = S_CH + (elliptic ? 3 * max_efc : 0);  // 楕円錐: 先頭行に (D0, 摩擦1, 摩擦2)
  int S_RIDX          = S_CP + (elliptic ? 3 * max_efc : 0);
  int S_RVAL          = S_RIDX + (fast ? max_efc * SP_KR : 0);  // sparseのみ: 行リストの値
  int S_RNNZ          = S_RVAL + (sparse ? max_efc * SP_KR : 0);
  int S_CIDX          = S_RNNZ + (fast ? max_efc : 0);
  int S_CVAL          = S_CIDX + (fast ? nv * sp_kc : 0);  // sparseのみ: 列リストの値
  int S_CNNZ          = S_CVAL + (sparse ? nv * sp_kc : 0);
  int S_PREC          = S_CNNZ + (fast ? nv : 0);
  int SCRATCH_PER_ENV = S_PREC + (fast ? nv : 0);
  if(SCRATCH_PER_ENV != solver_scratch_floats(nv, max_efc, elliptic, fast, block_m, sparse)) throw std::logic_error("mjmlx solver: scratchレイアウトとsolver_scratch_floatsが不一致");

  std::string header = "#define MAX_CON_P1 " + std::to_string(max_contacts_per_env + 1) + "\n";
  header += R"GLSL(
vec3 msl_cross(vec3 a, vec3 b) { return cross(a, b); }
float msl_dot(vec3 a, vec3 b) { return dot(a, b); }
float msl_len(vec3 a) { return length(a); }
vec3 msl_norm(vec3 a) {
    float l = msl_len(a);
    return l > 1e-12 ? a / l : vec3(0.0, 0.0, 1.0);
}
// 拘束1行のコスト。frictionloss行(fl>0)は二次域(|D*x|<fl)と線形域(飽和)の折れ線、それ以外は片側(x<0のみ)の二次。
float efc_cost(float D, float x, float fl) {
    if (fl < 0.0f) return 0.5f * D * x * x;  // 等式拘束行(fl<0)は常に有効な両側二次
    if (fl > 0.0f) {
        if (abs(D * x) < fl) return 0.5f * D * x * x;
        return fl * abs(x) - 0.5f * fl * fl / D;
    }
    return (x < 0.0f) ? 0.5f * D * x * x : 0.0f;
}
shared int tg_nefc;
shared int tg_ncp;
shared int tg_crow0[MAX_CON_P1];  // 接触ciの拘束行は [tg_crow0[ci], tg_crow0[ci+1])
shared float tg_ba;
shared float tg_g0;
shared float tg_ntol;
shared float tg_rr0;
shared int tg_done;  // 1ならこのenvは収束したのでNewton反復を打ち切る(ワークグループ内で一様)
shared float tg_rr;
shared float tg_pAp;
)GLSL";
  if(block_m) header += R"GLSL(
float qm_blk(int r, int c, uint bid, uint NB) {
    int d0 = int(mtab[r*3]), d1 = int(mtab[r*3+1]);
    if (c < d0 || c >= d1) return 0.0f;
    int i = r - d0, j = c - d0;
    int e = (i >= j) ? i*(i+1)/2 + j : j*(j+1)/2 + i;
    return qM_in[uint(int(mtab[r*3+2]) + e)*NB + bid];
}
float qm_rowt(int bo, int i, int j, uint bid, uint NB) {
    int e = (i >= j) ? i*(i+1)/2 + j : j*(j+1)/2 + i;
    return qM_in[uint(bo + e)*NB + bid];
}
)GLSL";
  header += use_shared ? "#define BARB() barrier()\n" : "#define BARB() { barrier(); memoryBarrierBuffer(); }\n";
  if(fast) header += "shared float sh_red[6*" + std::to_string(nv) + "];\n";

  if(elliptic) {
    // 楕円錐(condim=3: 法線+接線2)1接触分のコスト・力・Hessian(MuJoCo engine_solver.cのPrimalUpdateConstraint/HessianConeと同じ3領域)。
    // P=(D0, 摩擦1, 摩擦2): mu=摩擦1/sqrt(impratio)、D1=impratio*D0、D2=D1*(摩擦2/摩擦1)^2。x=(jar0,jar1,jar2)=J*qacc-aref。
    std::ostringstream cf;
    cf << "void cone_fh(vec3 P, vec3 x, out float cost, out vec3 f, out mat3 H) {\n"
       << "    float s1 = P.y, s2 = P.z;\n"
       << "    float mu = s1 * " << solver_fmt_float(1.0f / std::sqrt(std::max(impratio, 1e-12f))) << "f;\n"
       << "    vec3 D = vec3(P.x, P.x * " << solver_fmt_float(impratio) << "f, P.x * " << solver_fmt_float(impratio) << "f * (s2*s2)/(s1*s1));\n"
       << R"GLSL(    float N = x.x*mu, u1 = x.y*s1, u2 = x.z*s2;
    float T = sqrt(u1*u1 + u2*u2);
    cost = 0.0f; f = vec3(0.0f); H = mat3(0.0f);
    if (N >= mu*T) return;  // 頂点側(力0)
    if (mu*N + T <= 0.0f) {  // 底面側(各行の通常の二次)
        cost = 0.5f*dot(D, x*x); f = -D*x;
        H[0][0] = D.x; H[1][1] = D.y; H[2][2] = D.z;
        return;
    }
    float Dm = D.x / (mu*mu*(1.0f + mu*mu));  // 側面(錐面)
    float NmT = N - mu*T;
    cost = 0.5f*Dm*NmT*NmT;
    float f0 = -Dm*NmT*mu, iT = 1.0f/T;
    f = vec3(f0, -f0*iT*u1*s1, -f0*iT*u2*s2);
    float c1 = Dm*mu*mu*iT*iT, c2 = Dm*mu*NmT*iT*iT*iT, c3 = Dm*mu*NmT*iT;
    vec3 S = vec3(mu, s1, s2);
    float uu[3] = float[](0.0f, u1, u2);
    H[0][0] = Dm*S.x*S.x;
    H[0][1] = H[1][0] = -Dm*mu*u1*iT*S.x*S.y;
    H[0][2] = H[2][0] = -Dm*mu*u2*iT*S.x*S.z;
    for (int a = 1; a < 3; a++) for (int b = 1; b < 3; b++) H[a][b] = (c1*uu[a]*uu[b] + c2*uu[a]*uu[b] - ((a == b) ? c3 : 0.0f)) * S[a]*S[b];
}
)GLSL";
    header += cf.str();
  }

  if(use_shared) {
    std::ostringstream sh;
    // sh_Hは構築中(cdof/subtree_com)・直線探索中(sh_red)の作業領域も兼ねる。占有メモリが減るとワークグループの同時実行数が増え、レイテンシ律速のsolverがほぼ比例して速くなる。
    sh << "shared float sh_H[" << std::max({solver_h_floats(nv), 6 * nv + 3 * nb, 12 * nv}) << "];\n"
       << "shared float sh_J[" << max_efc * nv << "];\n"
       << "shared float sh_D[" << max_efc << "];\n"
       << "shared float sh_force[" << max_efc << "];\n"
       << "shared float sh_Jaref[" << max_efc << "];\n"
       << "shared float sh_act[" << max_efc << "];\n"
       << "shared float sh_floss[" << max_efc << "];\n"
       << "shared float sh_Jv[" << max_efc << "];\n"
       << "shared float sh_grad[" << nv << "];\n"
       << "shared float sh_search[" << nv << "];\n"
       << "shared float sh_qacc[" << nv << "];\n"
       << "shared float sh_Ma[" << nv << "];\n"
       << "shared float sh_Mv[" << nv << "];\n"
       << "shared float sh_bc[" << 2 * nv << "];\n"
       << "shared float sh_ld[" << nv << "];\n"
       << "shared float sh_qM[" << nv * nv << "];\n"
       << "shared float sh_qfs[" << nv << "];\n";
    if(elliptic) sh << "shared float sh_ch[" << 3 * max_efc << "];\n"
                    << "shared float sh_cp[" << 3 * max_efc << "];\n";
    header += sh.str();
  }
  {
    std::ostringstream hk;
    hk << "void efc_kbi(float solref0, float solref1, float si0, float si1, float si2, float si3, float si4, float pos, out float k_val, out float b_val, out float imp_val) {\n"
       << "    float tc = solref0;\n";
    if(!refsafe) hk << "    tc = max(tc, 2.0f * " << solver_fmt_float(timestep) << "f);\n";
    hk << "    float dmin = clamp(si0, 0.0001f, 0.9999f);\n"
       << "    float dmax_v = clamp(si1, 0.0001f, 0.9999f);\n"
       << "    float width_v = max(si2, 1e-12f);\n"
       << "    float mid_v = clamp(si3, 0.0001f, 0.9999f);\n"
       << "    float power_v = max(si4, 1.0f);\n"
       << "    k_val = (tc > 0.0) ? 1.0f/(dmax_v*dmax_v*tc*tc*solref1*solref1) : -tc/(dmax_v*dmax_v);\n"
       << "    b_val = (solref1 > 0.0) ? 2.0f/(dmax_v*tc) : -solref1/dmax_v;\n"
       << "    float x = abs(pos) / width_v;\n"
       << "    float y;\n"
       << "    if (x < mid_v) y = pow(x, power_v) / pow(mid_v, power_v - 1.0f);\n"
       << "    else y = 1.0f - pow(1.0f - x, power_v) / pow(1.0f - mid_v, power_v - 1.0f);\n"
       << "    imp_val = clamp(dmin + y * (dmax_v - dmin), dmin, dmax_v);\n"
       << "    if (x > 1.0f) imp_val = dmax_v;\n"
       << "}\n";
    header += hk.str();
  }

  std::ostringstream ss;

  ss << "uint bid = gl_WorkGroupID.x;\n"
     << "uint NBATCH = gl_NumWorkGroups.x;\n"
     << ((rand & DR_BASE) ? "#define FSC (fric_scale[bid])\n" : "#define FSC 1.0f\n")  // env別の摩擦スケール(rand=true時のみバッファを読む)
     << "uint tid = gl_LocalInvocationID.x;\n"
     << ((block_m && !use_shared) ? "int m_d0 = int(mtab[tid*3u]), m_d1 = int(mtab[tid*3u+1u]), m_bo = int(mtab[tid*3u+2u]);\n" : "")
     << "const int NV = " << nv << ";\n"
     << "const int NB = " << nb << ";\n"
     << "const int NQ = " << nq << ";\n"
     << "const int NLIM = " << nlim << ";\n"
     << "const int NFL = " << nfl << ";\n"
     << "const bool USE_PYR = " << (use_pyramidal ? "true" : "false") << ";\n"
     << "const bool PYR_FULL = " << (use_shared && use_pyramidal ? "true" : "false") << ";  // 共有メモリ版はcondim 4/6(ねじり・転がり摩擦)も 2*(condim-1) 本の摩擦行として扱う(CPUのスカラー実装と同じ)\n"
     << "const int MAX_EFC_N = " << max_efc << ";\n"
     << "const int NSOLVE = " << solver_iters << ";\n"
     << "const int CON_STRIDE = " << contact_stride << ";\n"
     << "const int MAX_CON = " << max_contacts_per_env << ";\n"
     << "const float TIMESTEP = " << solver_fmt_float(timestep) << "f;\n"
     << "const float GTOL_REL = " << solver_fmt_float(gtol_rel) << "f;\n"
     << "const float LS_TOL = " << solver_fmt_float(ls_tol) << "f;\n"
     << "const bool EXPORT_QACC = " << (export_qacc ? "true" : "false") << ";\n"
     << "const bool WARMSTART = " << (warmstart ? "true" : "false") << ";\n"
     << "const float NEWTON_TOL = " << solver_fmt_float(newton_tol) << "f;\n"
     << "const float MJMINVAL_CV = 1e-5f;\n"  // 4.0はhinge等のみの体のbody_invweight0(並進)が0になりRが床値まで落ち、float32では1e-12だと拘束が発散するため
     << "const float MJMINVAL_SV = 1e-14f;\n"
     << "const float MJMINIMP = 0.0001f;\n"
     << "const float MJMAXIMP = 0.9999f;\n\n";
  // tendonのlimit/frictionの行はforwardが出力したtendon値(ten_in: SoA、1tendonあたり[length, velocity, J(NV)])から作る。
  if(ntlim + ntfl + nteq > 0) ss << "const int TEN_ROW = " << nv + 2 << ";\nconst int NTLIM = " << ntlim << ";\nconst int NTFL = " << ntfl << ";\n"
                          << "#define TEN(i) ten_in[uint(i)*NBATCH+bid]\n\n";

  if(nblim > 0) ss << "const int NBLIM = " << nblim << ";\n";  // ball limitを持つモデルだけ定義する(無ければ生成GLSLは従来と同一)

  ss << "uint s_off = bid * " << SCRATCH_PER_ENV << ";\n";
  if(use_shared) {
    ss << "#define QMV(i)       sh_qM[(i)]\n";
    ss << "#define QFS(i)       sh_qfs[(i)]\n";
    ss << "#define CDOF(i)      sh_H[(i)]\n";
    ss << "#define SCOM(i)      sh_H[6*NV+(i)]\n";
    ss << "#define sh_red       sh_H\n";
    ss << "#define H(i)         sh_H[(i)]\n"
       << "#define J(r,c)       sh_J[(r)*NV+(c)]\n"
       << "#define efc_D(i)     sh_D[(i)]\n"
       << "#define efc_aref(i)  sh_Jv[(i)]\n"
       << "#define efc_force(i) sh_force[(i)]\n"
       << "#define grad(i)      sh_grad[(i)]\n"
       << "#define search_d(i)  sh_search[(i)]\n"
       << "#define qacc(i)      sh_qacc[(i)]\n"
       << "#define Ma(i)        sh_Ma[(i)]\n"
       << "#define Jaref(i)     sh_Jaref[(i)]\n"
       << "#define act(i)       sh_act[(i)]\n"
       << "#define efc_floss(i) sh_floss[(i)]\n"
       << "#define Mv_arr(i)    sh_Mv[(i)]\n"
       << "#define Jv_arr(i)    sh_Jv[(i)]\n";
    if(elliptic) ss << "#define CH(r,k)      sh_ch[(r)*3+(k)]\n#define CP(r,k)      sh_cp[(r)*3+(k)]\n";
  } else {
    ss << "#define QMV(i)       qM_in[uint(i)*NBATCH+bid]\n";
    ss << "#define QFS(i)       qfrc_smooth_in[uint(i)*NBATCH+bid]\n";
    ss << "#define CDOF(i)      cdof_in[uint(i)*NBATCH+bid]\n";
    ss << "#define SCOM(i)      subtree_com_in[uint(i)*NBATCH+bid]\n";
    ss << "#define H(i)         solver_scratch[s_off + " << S_H << " + (i)]\n"
       << (sparse ? "" : "#define J(r,c)       solver_scratch[s_off + " + std::to_string(S_J) + " + (r)*NV+(c)]\n")
       << "#define efc_D(i)     solver_scratch[s_off + " << S_D << " + (i)]\n"
       << "#define efc_aref(i)  solver_scratch[s_off + " << S_AREF << " + (i)]\n"
       << "#define efc_force(i) solver_scratch[s_off + " << S_FORCE << " + (i)]\n"
       << "#define grad(i)      solver_scratch[s_off + " << S_GRAD << " + (i)]\n"
       << "#define search_d(i)  solver_scratch[s_off + " << S_SEARCH << " + (i)]\n"
       << "#define qacc(i)      solver_scratch[s_off + " << S_QACC << " + (i)]\n"
       << "#define Ma(i)        solver_scratch[s_off + " << S_MA << " + (i)]\n"
       << "#define Jaref(i)     solver_scratch[s_off + " << S_JAREF << " + (i)]\n"
       << "#define act(i)       solver_scratch[s_off + " << S_ACTIVE << " + (i)]\n"
       << "#define efc_floss(i) solver_scratch[s_off + " << S_FLOSS << " + (i)]\n"
       << "#define Mv_arr(i)    solver_scratch[s_off + " << S_MV << " + (i)]\n"
       << "#define Jv_arr(i)    solver_scratch[s_off + " << S_JV << " + (i)]\n";
    if(elliptic) ss << "#define CH(r,k)      solver_scratch[s_off + " << S_CH << " + (r)*3+(k)]\n#define CP(r,k)      solver_scratch[s_off + " << S_CP << " + (r)*3+(k)]\n";
  }
  // 質量行列の読み方。block_m(木ごとのブロックをパックした形式、mtabはdofごとの[木のd0,d1,boff])のときだけ、グローバルのqM_inをブロックから引く。共有メモリ版は読み込み時に密へ展開するので従来と同じ。
  // QM(r,c)=任意の要素。QMT(c)=自分(tid)の行でcは自分の木の中(ホットループ用に木の情報は最初に1回だけ読む)。
  if(block_m && !use_shared) ss << "#define QM(r,c) qm_blk(int(r), int(c), bid, NBATCH)\n#define QMT(c) qm_rowt(m_bo, int(tid)-m_d0, (c)-m_d0, bid, NBATCH)\n";
  else ss << "#define QM(r,c) QMV((r)*NV+(c))\n#define QMT(c) QMV(int(tid)*NV+(c))\n";
  if(use_shared) ss << "#define JACR_DECL float jr_l[NV*3];\n#define JACR_ADD(di,x,y,z) { jr_l[(di)*3] += (x); jr_l[(di)*3+1] += (y); jr_l[(di)*3+2] += (z); }\n#define JACR_SUB(di,x,y,z) { jr_l[(di)*3] -= (x); jr_l[(di)*3+1] -= (y); jr_l[(di)*3+2] -= (z); }\n#define JACR_ZERO for (int di_ = 0; di_ < NV*3; di_++) jr_l[di_] = 0.0f;\n#define JACR(i) jr_l[(i)]\n";
  else ss << "#define JACR_DECL\n#define JACR_ADD(di,x,y,z)\n#define JACR_SUB(di,x,y,z)\n#define JACR_ZERO\n#define JACR(i) 0.0f\n";
  if(use_shared || (block_m && fast)) ss << "#define JACP_DECL float jp_l[NV*3];\n#define jacp_tmp(i)  jp_l[(i)]\n\n";  // スレッド専用なのでlocal配列(globalのscratchは散らばって遅い)
  else ss << "#define JACP_DECL\n#define jacp_tmp(i)  solver_scratch[s_off + " << S_JACP << " + int(tid)*NV*3 + (i)]\n\n";

  ss << "uint qp_off = bid * NQ;\n"
     << "uint qm_off = bid * NV * NV;\n"
     << "uint qfs_off = bid * NV;\n"
     << "uint cd_off = bid * NV * 6;\n"
     << "uint sc_off = bid * NB * 3;\n"
     << "uint qv_off = bid * NV;\n"
     << "uint con_off = bid * MAX_CON * CON_STRIDE;\n"
     << "uint qfc_off = bid * NV;\n\n";

  // J^T f: 依存したFMAの鎖が行数だけ続くと遅いので、4本の独立した累積に分ける(fast版は非零行リストで足す)
  if(fast) {
    int p2 = 1; while(p2 * 2 < nv) p2 *= 2;
    ss << "#define RIDX(r,k) solver_scratch[s_off + " << S_RIDX << " + (r)*" << SP_KR << " + (k)]\n"
       << "#define RNNZ(r) int(solver_scratch[s_off + " << S_RNNZ << " + (r)])\n"
       << "#define CIDX(d,k) solver_scratch[s_off + " << S_CIDX << " + (d)*" << sp_kc << " + (k)]\n"
       << "#define CNNZ(d) int(solver_scratch[s_off + " << S_CNNZ << " + (d)])\n"
       << "#define PREC(d) solver_scratch[s_off + " << S_PREC << " + (d)]\n"
       << "const int SP_KR = " << SP_KR << ";\nconst int SP_KC = " << sp_kc << ";\n"
       << (sparse ? "#define RVAL(r,k) solver_scratch[s_off + " + std::to_string(S_RVAL) + " + (r)*" + std::to_string(SP_KR) + " + (k)]\n"
                    "#define CVAL(d,k) solver_scratch[s_off + " + std::to_string(S_CVAL) + " + (d)*" + std::to_string(sp_kc) + " + (k)]\n"
                    "#define RNNZ_SET(r,n) solver_scratch[s_off + " + std::to_string(S_RNNZ) + " + (r)] = float(n)\n"
                    "const int SP_PD = " + std::to_string(SP_PD) + ";\n"
                    // 列dの(行r)の値をrの行リストから引く(列リストに載り切らなかった列用の遅い経路)
                    "#define JFIND(R,C,OUT) { OUT = 0.0f; int n_ = RNNZ(R); for (int k_ = 0; k_ < n_; k_++) if (int(RIDX(R,k_)) == (C)) OUT = RVAL(R,k_); }\n" : "")
       // ワークグループ内の総和(木構造、全スレッドが同じ結果を得る)。共有配列だけなのでbarrier()で足りる。
       << "#define BLOCKSUM2(v, w, out, out2) { sh_red[int(tid)] = (v); sh_red[NV+int(tid)] = (w); barrier(); for (int s_ = " << p2 << "; s_ > 0; s_ >>= 1) { if (int(tid) + s_ < NV && int(tid) < s_) { sh_red[int(tid)] += sh_red[int(tid)+s_]; sh_red[NV+int(tid)] += sh_red[NV+int(tid)+s_]; } barrier(); } out = sh_red[0]; out2 = sh_red[NV]; barrier(); }\n"
       << (sparse ? "#define JTF(S) { float a_ = 0.0f; int cn_ = CNNZ(int(tid)); if (cn_ >= 0) { for (int k_ = 0; k_ < cn_; k_++) { a_ += CVAL(int(tid),k_)*efc_force(int(CIDX(int(tid),k_))); } } else { for (int q_ = 0; q_ < nefc; q_++) { float jv_; JFIND(q_,int(tid),jv_); a_ += jv_*efc_force(q_); } } S = a_; }\n"
                    : "#define JTF(S) { float a_ = 0.0f; int cn_ = CNNZ(int(tid)); if (cn_ >= 0) { for (int k_ = 0; k_ < cn_; k_++) { int r_ = int(CIDX(int(tid),k_)); a_ += J(r_,int(tid))*efc_force(r_); } } else { for (int q_ = 0; q_ < nefc; q_++) a_ += J(q_,int(tid))*efc_force(q_); } S = a_; }\n");
  } else {
    ss << "#define JTF(S) { float a0_ = 0.0f, a1_ = 0.0f, a2_ = 0.0f, a3_ = 0.0f; int q_ = 0; "
       << "for (; q_ + 3 < nefc; q_ += 4) { a0_ += J(q_,int(tid))*efc_force(q_); a1_ += J(q_+1,int(tid))*efc_force(q_+1); a2_ += J(q_+2,int(tid))*efc_force(q_+2); a3_ += J(q_+3,int(tid))*efc_force(q_+3); } "
       << "for (; q_ < nefc; q_++) a0_ += J(q_,int(tid))*efc_force(q_); S = (a0_ + a1_) + (a2_ + a3_); }\n";
  }
  ss << (elliptic ? "#define EFC_REFRESH_G(r) { float fl_ = efc_floss(r); float jr_ = Jaref(r); " : "#define EFC_REFRESH(r) { float fl_ = efc_floss(r); float jr_ = Jaref(r); ")
     << "if (fl_ < 0.0f) { act(r) = 1.0f; efc_force(r) = efc_D(r) * (-jr_); } else if (fl_ > 0.0f) { float fd_ = efc_D(r) * jr_; if (abs(fd_) < fl_) { act(r) = 1.0f; efc_force(r) = -fd_; } else { act(r) = 0.0f; efc_force(r) = (jr_ > 0.0f) ? -fl_ : fl_; } } "
     << "else { act(r) = (jr_ < 0.0f) ? 1.0f : 0.0f; efc_force(r) = efc_D(r) * (-jr_) * act(r); } }\n";
  if(elliptic) {
    // 楕円錐の行は efc_floss=-2(接触の先頭=法線行)/-3(接線行)、efc_D=0(通常行のD*act項に寄与しない)。錐の力・Hessianは3行まとめて先頭行のスレッドが更新する(呼ぶ前にJarefが全行更新済みであること)。
    ss << "#define CONE_X(r0) vec3(Jaref(r0), Jaref((r0)+1), Jaref((r0)+2))\n"
       << "#define CONE_V(r0) vec3(Jv_arr(r0), Jv_arr((r0)+1), Jv_arr((r0)+2))\n"
       << "#define CONE_P3(r0) vec3(CP(r0,0), CP(r0,1), CP(r0,2))\n"
       << "#define CONE_HV(r0,v) vec3(CH(r0,0)*(v).x + CH(r0,1)*(v).y + CH(r0,2)*(v).z, CH((r0)+1,0)*(v).x + CH((r0)+1,1)*(v).y + CH((r0)+1,2)*(v).z, CH((r0)+2,0)*(v).x + CH((r0)+2,1)*(v).y + CH((r0)+2,2)*(v).z)\n"
       << "#define CONE_REFRESH(r0) { float c_; vec3 f_; mat3 H_; cone_fh(CONE_P3(r0), CONE_X(r0), c_, f_, H_); "
       << "for (int a_ = 0; a_ < 3; a_++) { act((r0)+a_) = 0.0f; efc_force((r0)+a_) = f_[a_]; for (int b_ = 0; b_ < 3; b_++) CH((r0)+a_, b_) = H_[a_][b_]; } }\n"
       << "#define EFC_REFRESH(r) { if (efc_floss(r) < -1.5f) { if (efc_floss(r) > -2.5f) CONE_REFRESH(r); } else EFC_REFRESH_G(r); }\n";
  }

  ss << "#define cg_r(i)   H(i)\n"
     << "#define cg_p(i)   H(NV + (i))\n"
     << "#define cg_Ap(i)  H(2*NV + (i))\n";

  ss << "const int CG_ITERS = " << cg_iters << ";\n"
     << "const float CG_TOL = " << solver_fmt_float(cg_tol) << "f;\n\n";

  if(!use_shared) {
    // sparse: 行・列リスト(S_RIDX以降)は使う分を必ず書いてから読むので、ゼロ埋めしない(密Jの領域が無いぶん小さい)
    ss << "for (int ii = int(tid); ii < " << (sparse ? S_RIDX : SCRATCH_PER_ENV) << "; ii += NV) solver_scratch[s_off + ii] = 0.0f;\n"
       << "barrier(); memoryBarrierBuffer();\n\n";
  } else {
    // 共有メモリ版は全域のゼロ埋めをしない: 拘束行(J/D/aref/floss)は作る時に全要素を書き、qacc等は読む前に必ず書く。
    // グローバルの読み込みを先にまとめて発行してからsharedへ書く(ループ内で1つずつ待つとレイテンシが直列に積み上がる)
    ss << "{ float tq[NV*NV/NV]; for (int k = 0; k < NV; k++) tq[k] = " << (block_m ? "qm_blk(k, int(tid), bid, NBATCH)" : "qM_in[uint(int(tid) + k*NV)*NBATCH+bid]") << ";\n"
       << "  float tc[6]; for (int k = 0; k < 6; k++) tc[k] = cdof_in[uint(int(tid) + k*NV)*NBATCH+bid];\n"
       << "  float tf = qfrc_smooth_in[uint(int(tid))*NBATCH+bid];\n"
       << "  for (int k = 0; k < NV; k++) sh_qM[int(tid) + k*NV] = tq[k];\n"
       << "  for (int k = 0; k < 6; k++) sh_H[int(tid) + k*NV] = tc[k];\n"
       << "  sh_qfs[tid] = tf; }\n"
       << "for (int ii = int(tid); ii < NB*3; ii += NV) sh_H[6*NV+ii] = subtree_com_in[uint(ii)*NBATCH+bid];\n"
       << "sh_qacc[tid] = 0.0f;\nbarrier();\n\n";
  }

  ss << "SABL0\n";
  // 等式拘束(joint型)の行は最優先で先頭に並べる(efc_floss=-1が「常に有効な等式」の印)。行ごとに独立なので全スレッドで並列に作る。
  const int neq_eff = std::min(neq, max_efc - 4);
  // connect/weld行はjoint/tendon行の直後に並べる。行数上限を超える分は落とす(接触と同じ扱い)。
  int cw_rows = 0;
  for(size_t k = 0; k < cw.size(); k++) {
    if(neq_eff + cw_rows + cw[k].rows() > max_efc - 4) {
      fprintf(stderr, "[mjmlx WARNING] 拘束行数の上限(%d)を超えるため、connect/weld %zu本目以降を無視します\n", max_efc, k);
      cw.resize(k);
      break;
    }
    cw_rows += cw[k].rows();
  }
  const int fe_eff = std::min(flex_edge_rows, std::max(0, max_efc - 4 - neq_eff - cw_rows));  // flexのedge equality行(connect/weldの直後)
  if(fe_eff < flex_edge_rows) fprintf(stderr, "[mjmlx WARNING] 拘束行数の上限(%d)を超えるため、flexのedge equality %d本を無視します\n", max_efc, flex_edge_rows - fe_eff);
  const int neq_all = neq_eff + cw_rows + fe_eff;
  ss << "const int NEQ_ROWS = " << neq_all << ";\n";
  // eq_toggle: 等式のenv別on/off。実行時に変わる値なので分岐ではなく拘束行のDへの乗算(0で行の寄与が消える)。無効時はマクロ自体を出さず従来と同一のGLSL。
  if(eq_toggle) ss << "#define MJMLX_EQ_TOGGLE\n#define EQ_ACT(k) eq_act_in[uint(k)*NBATCH+bid]\n";
  if(neq_eff > 0) {
    ss << "const int NEQ_EFF = " << neq_eff << ";\n";
    // tendon型の等式はforwardが出したtendon値(ten_in)を使う。ten_inを持たない構成(nteq==0)ではマクロを空にする。
    if(nteq > 0) ss << "#define TENLEN_(t) TEN((t)*TEN_ROW)\n#define TENVEL_(t) TEN((t)*TEN_ROW+1)\n#define TENJ_(t,d) TEN((t)*TEN_ROW+2+(d))\n";
    else ss << "#define TENLEN_(t) 0.0f\n#define TENVEL_(t) 0.0f\n#define TENJ_(t,d) 0.0f\n";
    ss << R"GLSL(
for (int ei = int(tid); ei < NEQ_EFF; ei += NV) {
    int ep = ei * 21;
    int d1 = int(eq_tab[ep+0]);
    int d2 = int(eq_tab[ep+1]);
    bool is_ten = eq_tab[ep+19] > 0.5f;
    float poly = eq_tab[ep+6];
    float dpoly = 0.0f;
    if (d2 >= 0) {
        float x = (is_ten ? TENLEN_(d2) : qpos_in[qp_off + int(eq_tab[ep+3])]) - eq_tab[ep+5];
        poly = eq_tab[ep+6] + x*(eq_tab[ep+7] + x*(eq_tab[ep+8] + x*(eq_tab[ep+9] + x*eq_tab[ep+10])));
        dpoly = eq_tab[ep+7] + x*(2.0f*eq_tab[ep+8] + x*(3.0f*eq_tab[ep+9] + x*4.0f*eq_tab[ep+10]));
    }
    float pos = (is_ten ? TENLEN_(d1) : qpos_in[qp_off + int(eq_tab[ep+2])]) - eq_tab[ep+4] - poly;
    float vel = is_ten ? (TENVEL_(d1) - ((d2 >= 0) ? dpoly * TENVEL_(d2) : 0.0f))
                       : (qvel_in[qv_off + d1] - ((d2 >= 0) ? dpoly * qvel_in[qv_off + d2] : 0.0f));
    float k_e, b_e, imp_e;
    efc_kbi(eq_tab[ep+11], eq_tab[ep+12], eq_tab[ep+13], eq_tab[ep+14], eq_tab[ep+15], eq_tab[ep+16], eq_tab[ep+17], pos, k_e, b_e, imp_e);
    float r_e = max(eq_tab[ep+18] * (1.0f - imp_e) / imp_e, MJMINVAL_CV);
EQ_J_ROW
    efc_D(ei) = 1.0f / r_e;
#ifdef MJMLX_EQ_TOGGLE
    efc_D(ei) *= EQ_ACT(int(eq_tab[ep+20]));
#endif
    efc_aref(ei) = -b_e * vel - k_e * imp_e * pos;
    efc_floss(ei) = -1.0f;
}
barrier();
)GLSL";
  }
  if(!cw.empty()) {
    header += "vec4 cw_qmul(vec4 a, vec4 b) { return vec4(a.x*b.x - dot(a.yzw, b.yzw), a.x*b.yzw + b.x*a.yzw + cross(a.yzw, b.yzw)); }\n";  // 関数はmainの外に置く
    ss << gen_cw_block(cw, nv, neq_eff, eq_toggle);
  }
  if(fe_eff > 0) ss << gen_flex_edge_block(neq_eff + cw_rows, fe_eff);
  const int nfl_eff = std::min(nfl, max_efc - 4 - neq_all);
  if(nfl_eff > 0) {
    // frictionloss行は常に先頭に並び、行ごとに独立なので全スレッドで並列に作る。
    ss << "const int NFL_EFF = " << nfl_eff << ";\n";
    ss << R"GLSL(
for (int fi = int(tid); fi < NFL_EFF; fi += NV) {
    int fp = fi * 10;
    int dof = int(fric_tab[fp+0]);
    float fl = fric_tab[fp+1];
    float k_f, b_f, imp_f;
    efc_kbi(fric_tab[fp+2], fric_tab[fp+3], fric_tab[fp+4], fric_tab[fp+5], fric_tab[fp+6], fric_tab[fp+7], fric_tab[fp+8], 0.0f, k_f, b_f, imp_f);
    float r_f = max(fric_tab[fp+9] * (1.0f - imp_f) / imp_f, MJMINVAL_CV);
    int row = NEQ_ROWS + fi;
FL_J_ROW
    efc_D(row) = 1.0f / r_f;
    efc_aref(row) = -b_f * qvel_in[qv_off + dof];
    efc_floss(row) = fl;
}
barrier();
)GLSL";
  }
  const int ntfl_eff = std::max(0, std::min(ntfl, max_efc - 4 - neq_all - nfl_eff));
  if(ntfl_eff > 0) {
    // tendonのfrictionloss行はDOF摩擦行の後ろに並べる。
    ss << "const int NTFL_EFF = " << ntfl_eff << ";\nconst int FRIC_ROW0 = " << neq_all + nfl_eff << ";\n";
    ss << R"GLSL(
for (int fi = int(tid); fi < NTFL_EFF; fi += NV) {
    int fp = fi * 10;
    int tn = int(tfric_tab[fp+0]);
    float fl = tfric_tab[fp+1];
    float k_f, b_f, imp_f;
    efc_kbi(tfric_tab[fp+2], tfric_tab[fp+3], tfric_tab[fp+4], tfric_tab[fp+5], tfric_tab[fp+6], tfric_tab[fp+7], tfric_tab[fp+8], 0.0f, k_f, b_f, imp_f);
    float r_f = max(tfric_tab[fp+9] * (1.0f - imp_f) / imp_f, MJMINVAL_CV);
    int row = FRIC_ROW0 + fi;
    for (int di = 0; di < NV; di++) J(row, di) = TEN(tn*TEN_ROW + 2 + di);
    efc_D(row) = 1.0f / r_f;
    efc_aref(row) = -b_f * TEN(tn*TEN_ROW + 1);
    efc_floss(row) = fl;
}
barrier();
)GLSL";
  }
  ss << "if (tid == 0u) {\n"
     << (no_contact ? "const int ncon = 0;  // contact無効: 接触行は作らない(コンパイラが接触のループを畳む)\n" : "int ncon = int(contact_count_in[bid]);\n")
     << "int nefc = " << neq_all + nfl_eff + ntfl_eff << ";\n\n";

  // DR_JOINT_LIMIT: limit行のsolref/solimpをenv別バッファ(jl_sr[(env*(NLIM+NBLIM)+行)*7+k])から読む。無効ならGLSLは従来と同じ。
  const auto jl = [&](std::string t) {
    if(!(rand & DR_JOINT_LIMIT)) return t;
    std::string v;
    for(int k = 0; k < 7; k++) v += std::string(k ? ", " : "") + "jl_sr[(bid*uint(NLIM+" + (nblim > 0 ? "NBLIM" : "0") + ")+uint(lp/13))*7u+" + std::to_string(k) + "u]";
    for(size_t i = t.find("lim_tab[lp+5], lim_tab[lp+6]"); i != std::string::npos; i = t.find("lim_tab[lp+5], lim_tab[lp+6]")) t.replace(i, strlen("lim_tab[lp+5], lim_tab[lp+6], lim_tab[lp+7], lim_tab[lp+8], lim_tab[lp+9], lim_tab[lp+10], lim_tab[lp+11]"), v);
    return t;
  };
  if(nlim > 0) {
    ss << jl(R"GLSL(
for (int li = 0; li < NLIM; li++) {
    if (nefc >= MAX_EFC_N - 4) break;
    int lp = li * 13;
    int dof = int(lim_tab[lp+0]);
    int qa = int(lim_tab[lp+1]);
    float qv_j = qpos_in[qp_off + qa];
    float dist_lo = qv_j - lim_tab[lp+2];
    float dist_hi = lim_tab[lp+3] - qv_j;
    float pos = min(dist_lo, dist_hi) - lim_tab[lp+4];
    if (pos < 0.0f) {
        float sgn = (dist_lo < dist_hi) ? 1.0f : -1.0f;
        float k_l, b_l, imp_l;
        efc_kbi(lim_tab[lp+5], lim_tab[lp+6], lim_tab[lp+7], lim_tab[lp+8], lim_tab[lp+9], lim_tab[lp+10], lim_tab[lp+11], pos, k_l, b_l, imp_l);
        float r_l = max(lim_tab[lp+12] * (1.0f - imp_l) / imp_l, MJMINVAL_CV);
        efc_floss(nefc) = 0.0f;
        LIM_J_ROW
        efc_D(nefc) = 1.0f / r_l;
        efc_aref(nefc) = -b_l * (sgn * qvel_in[qv_off + dof]) - k_l * imp_l * pos;
        nefc++;
    }
}
)GLSL");
  }

  if(nblim > 0) {
    // ballのcone limit(mj_instantiateLimit): quat0(単位)からの回転ベクトルの大きさ angle について dist = range[1]-angle。J = -axis(関節ローカルの3dof)。
    // 行は lim_tab の hinge/slide 行(NLIM本)の直後に同じ13float形式で並ぶ(dofは先頭dof、loは未使用)。NBLIM>0のモデルにだけ生成する。
    ss << jl(R"GLSL(
for (int bi = 0; bi < NBLIM; bi++) {
    if (nefc >= MAX_EFC_N - 4) break;
    int lp = (NLIM + bi) * 13;
    int dof = int(lim_tab[lp+0]);
    int qa = int(lim_tab[lp+1]);
    vec4 bq = vec4(qpos_in[qp_off + qa], qpos_in[qp_off + qa + 1], qpos_in[qp_off + qa + 2], qpos_in[qp_off + qa + 3]);
    bq /= max(length(bq), 1e-12f);
    if (bq.x < 0.0f) bq = -bq;
    float sh_ = length(bq.yzw);
    float angle = 2.0f * atan(sh_, bq.x);
    float dist = lim_tab[lp+3] - angle;
    float pos = dist - lim_tab[lp+4];
    if (pos < 0.0f && sh_ > 1e-12f) {
        vec3 ax = bq.yzw / sh_;
        float k_l, b_l, imp_l;
        efc_kbi(lim_tab[lp+5], lim_tab[lp+6], lim_tab[lp+7], lim_tab[lp+8], lim_tab[lp+9], lim_tab[lp+10], lim_tab[lp+11], pos, k_l, b_l, imp_l);
        float r_l = max(lim_tab[lp+12] * (1.0f - imp_l) / imp_l, MJMINVAL_CV);
        for (int di = 0; di < NV; di++) J(nefc, di) = 0.0f;
        efc_floss(nefc) = 0.0f;
        J(nefc, dof) = -ax.x; J(nefc, dof+1) = -ax.y; J(nefc, dof+2) = -ax.z;
        float vel = -(ax.x * qvel_in[qv_off + dof] + ax.y * qvel_in[qv_off + dof+1] + ax.z * qvel_in[qv_off + dof+2]);
        efc_D(nefc) = 1.0f / r_l;
        efc_aref(nefc) = -b_l * vel - k_l * imp_l * pos;
        nefc++;
    }
}
)GLSL");
  }

  if(ntlim > 0) {
    ss << R"GLSL(
for (int li = 0; li < NTLIM; li++) {
    if (nefc >= MAX_EFC_N - 4) break;
    int lp = li * 13;
    int tn = int(tlim_tab[lp+0]);
    float len = TEN(tn*TEN_ROW);
    float dist_lo = len - tlim_tab[lp+2];
    float dist_hi = tlim_tab[lp+3] - len;
    float pos = min(dist_lo, dist_hi) - tlim_tab[lp+4];
    if (pos < 0.0f) {
        float sgn = (dist_lo < dist_hi) ? 1.0f : -1.0f;
        float k_l, b_l, imp_l;
        efc_kbi(tlim_tab[lp+5], tlim_tab[lp+6], tlim_tab[lp+7], tlim_tab[lp+8], tlim_tab[lp+9], tlim_tab[lp+10], tlim_tab[lp+11], pos, k_l, b_l, imp_l);
        float r_l = max(tlim_tab[lp+12] * (1.0f - imp_l) / imp_l, MJMINVAL_CV);
        for (int di = 0; di < NV; di++) J(nefc, di) = sgn * TEN(tn*TEN_ROW + 2 + di);
        efc_floss(nefc) = 0.0f;
        efc_D(nefc) = 1.0f / r_l;
        efc_aref(nefc) = -b_l * (sgn * TEN(tn*TEN_ROW + 1)) - k_l * imp_l * pos;
        nefc++;
    }
}
)GLSL";
  }

  // 接触ciが使う拘束行数nr_(ピラミッド錐でcondim>=3なら4行、他は1行、非アクティブは0)。行オフセット決定と超過時の選別で共有する。
  const std::string rows_block = R"GLSL(
        int ci_o = int(con_off) + ci * CON_STRIDE;
        int pp_ = int(contact_data_in[ci_o+7]) * 18;
        bool act_ = contact_data_in[ci_o+6] < pair_props[pp_+3];
        int cd_ = int(pair_props[pp_+2]);
        int nr_ = act_ ? (PYR_FULL ? (cd_ >= 2 ? 2*(cd_-1) : 1) : ELL_NROW) : 0;
)GLSL";
  ss << "int ncp = 0;\nint dropped_ = 0;\n{\n    int r_run = nefc;\n    for (int ci = 0; ci < ncon && r_run < MAX_EFC_N - 10; ci++) {\n"
     << rows_block << "        tg_crow0[ci] = r_run; ncp = ci + 1;\n        r_run += nr_;\n    }\n    tg_crow0[ncp] = r_run;\n";
  // 行が溢れたとき(ncp<ncon)だけ動く。通常は従来と同じ経路。拘束行の優先順位は、等式 > frictionloss > limit > 接触(行番号の前から確保済み)。接触は貫入が深い(dist小)ものから、残りの行に収まる分だけ採用する。
  if(solver_overflow_priority()) {
    ss << "    if (ncp < ncon) {\n"
       << "        for (int ci = 0; ci < ncon; ci++) tg_crow0[ci] = 0;\n"  // 0=未採用 1=採用(後で行オフセットに置換)
       << "        r_run = nefc;\n"
       << "        while (r_run < MAX_EFC_N - 10) {\n"
       << "            int best_ = -1; float bd_ = 1e30f;\n"
       << "            for (int ci = 0; ci < ncon; ci++) {\n                if (tg_crow0[ci] != 0) continue;\n" << rows_block
       << "                if (nr_ == 0) continue;\n"
       << "                float d_ = contact_data_in[ci_o+6];\n                if (d_ < bd_) { bd_ = d_; best_ = ci; }\n            }\n"
       << "            if (best_ < 0) break;\n"
       << "            tg_crow0[best_] = 1;\n"
       << "            { int ci = best_;\n" << rows_block << "            r_run += nr_; }\n"
       << "        }\n"
       << "        int rr_ = nefc;\n"
       << "        for (int ci = 0; ci < ncon; ci++) {\n            bool keep_ = tg_crow0[ci] != 0;\n" << rows_block
       << "            tg_crow0[ci] = rr_;\n            if (keep_) rr_ += nr_; else if (nr_ > 0) dropped_++;\n        }\n"
       << "        tg_crow0[ncon] = rr_; ncp = ncon; r_run = rr_;\n"
       << "    }\n";
  } else {
    ss << "    for (int ci = ncp; ci < ncon; ci++) {\n" << rows_block << "        if (nr_ > 0) dropped_++;\n    }\n";
  }
  ss << "    tg_ncp = ncp; tg_nefc = r_run;\n}\n"
     << "overflow_out[bid] = float(dropped_);\n"
     << "} // end if (tid == 0)\n";
  ss << R"GLSL(
barrier(); memoryBarrierBuffer(); memoryBarrierShared();
// 接触ごとの拘束行を並列(スレッド=接触)に組む。jacp_tmpはスレッド専用領域。
for (int ci = int(tid); ci < tg_ncp; ci += NV) {
    int row = tg_crow0[ci];
    if (tg_crow0[ci+1] == row) continue;
    for (int rr = row; rr < tg_crow0[ci+1]; rr++) efc_floss(rr) = 0.0f;
    int ci_off = int(con_off) + ci * CON_STRIDE;
    float c_pos_x = contact_data_in[ci_off+0];
    float c_pos_y = contact_data_in[ci_off+1];
    float c_pos_z = contact_data_in[ci_off+2];
    float c_norm_x = contact_data_in[ci_off+3];
    float c_norm_y = contact_data_in[ci_off+4];
    float c_norm_z = contact_data_in[ci_off+5];
    float c_dist = contact_data_in[ci_off+6];
    int pair_idx = int(contact_data_in[ci_off+7]);

    int pp = pair_idx * 18;
    int body1 = int(pair_props[pp+0]);
    int body2 = int(pair_props[pp+1]);
    int condim = int(pair_props[pp+2]);
    float pair_margin_v = pair_props[pp+3];
    float fri0 = pair_props[pp+4]*FSC;
    float fri1 = pair_props[pp+5]*FSC;
    float solref0 = pair_props[pp+9];
    float solref1_v = pair_props[pp+10];
    float si0 = pair_props[pp+11], si1 = pair_props[pp+12];
    float si2 = pair_props[pp+13], si3 = pair_props[pp+14], si4 = pair_props[pp+15];
    float invw_t = pair_props[pp+16];
)GLSL";
  // env別の接触solref/solimp(全pair共通の上書き。con_sr[env*7+k]=solref(2),solimp(5))とinvweightの質量スケール近似(body_invweight0 ∝ 1/mass_scale)。無効な項目はGLSLに現れない。
  if(rand & DR_CONTACT) ss << "    solref0 = con_sr[bid*7u+0u]; solref1_v = con_sr[bid*7u+1u];\n"
                          << "    si0 = con_sr[bid*7u+2u]; si1 = con_sr[bid*7u+3u]; si2 = con_sr[bid*7u+4u]; si3 = con_sr[bid*7u+5u]; si4 = con_sr[bid*7u+6u];\n";
  if(rand & DR_INVWEIGHT) ss << "    invw_t = body_iw[body1]/mass_scale[uint(body1)*NBATCH+bid] + body_iw[body2]/mass_scale[uint(body2)*NBATCH+bid];\n";
  ss << R"GLSL(

    bool contact_active = (c_dist < pair_margin_v);
    float pos = c_dist - pair_margin_v;  // pair_props[3]=includemargin(margin-gap)

    float tc = solref0;
)GLSL";
  if(!refsafe) ss << "    tc = max(tc, 2.0f * TIMESTEP);\n";
  ss << R"GLSL(
    float dmin = clamp(si0, MJMINIMP, MJMAXIMP);
    float dmax_v = clamp(si1, MJMINIMP, MJMAXIMP);
    float width_v = max(si2, MJMINVAL_CV);
    float mid_v = clamp(si3, MJMINIMP, MJMAXIMP);
    float power_v = max(si4, 1.0f);

    float k_val = (tc > 0.0) ? 1.0f/(dmax_v*dmax_v*tc*tc*solref1_v*solref1_v) : -tc/(dmax_v*dmax_v);
    float b_val = (solref1_v > 0.0) ? 2.0f/(dmax_v*tc) : -solref1_v/dmax_v;

    float imp_x_val = abs(pos) / width_v;
    float imp_y_val;
    if (imp_x_val < mid_v) {
        imp_y_val = pow(imp_x_val, power_v) / pow(mid_v, power_v - 1.0f);
    } else {
        imp_y_val = 1.0f - pow(1.0f - imp_x_val, power_v) / pow(1.0f - mid_v, power_v - 1.0f);
    }
    float imp_val = clamp(dmin + imp_y_val * (dmax_v - dmin), dmin, dmax_v);
    if (imp_x_val > 1.0f) imp_val = dmax_v;

    //SPC_BEGIN
    JACP_DECL
    JACR_DECL
    for (int di = 0; di < NV*3; di++) jacp_tmp(di) = 0.0f;
    JACR_ZERO

    {
        int rid = int(body_rootid_buf[body2]);
        float ox = c_pos_x - SCOM(rid*3);
        float oy = c_pos_y - SCOM(rid*3+1);
        float oz = c_pos_z - SCOM(rid*3+2);
        for (int di = 0; di < NV; di++) {
            if (body_dof_masks_buf[body2*NV+di] < 0.5f) continue;
            float ax=CDOF(di*6),ay=CDOF(di*6+1),az=CDOF(di*6+2);
            float lx=CDOF(di*6+3),ly=CDOF(di*6+4),lz=CDOF(di*6+5);
            jacp_tmp(di*3+0) += lx + (ay*oz - az*oy);
            jacp_tmp(di*3+1) += ly + (az*ox - ax*oz);
            jacp_tmp(di*3+2) += lz + (ax*oy - ay*ox);
            JACR_ADD(di, ax, ay, az)
        }
    }
    {
        int rid = int(body_rootid_buf[body1]);
        float ox = c_pos_x - SCOM(rid*3);
        float oy = c_pos_y - SCOM(rid*3+1);
        float oz = c_pos_z - SCOM(rid*3+2);
        for (int di = 0; di < NV; di++) {
            if (body_dof_masks_buf[body1*NV+di] < 0.5f) continue;
            float ax=CDOF(di*6),ay=CDOF(di*6+1),az=CDOF(di*6+2);
            float lx=CDOF(di*6+3),ly=CDOF(di*6+4),lz=CDOF(di*6+5);
            jacp_tmp(di*3+0) -= lx + (ay*oz - az*oy);
            jacp_tmp(di*3+1) -= ly + (az*ox - ax*oz);
            jacp_tmp(di*3+2) -= lz + (ax*oy - ay*ox);
            JACR_SUB(di, ax, ay, az)
        }
    }
)GLSL";

  ss << "    float j_normal_arr[" << nv << "];\n"
     << "    for (int di = 0; di < NV; di++)\n"
     << "        j_normal_arr[di] = c_norm_x*jacp_tmp(di*3) + c_norm_y*jacp_tmp(di*3+1) + c_norm_z*jacp_tmp(di*3+2);\n";

  if(use_pyramidal) {
    ss << R"GLSL(
    vec3 nn = vec3(c_norm_x, c_norm_y, c_norm_z);
    vec3 tt1, tt2;
    if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));
    else tt1 = msl_cross(nn, vec3(0,1,0));
    tt1 = msl_norm(tt1); tt2 = msl_cross(nn, tt1);

    if (PYR_FULL ? (condim >= 2 && contact_active) : (condim >= 3 && contact_active)) {
        float mu0 = fri0, mu0_sq = mu0*mu0;
        float invw_py = invw_t + mu0_sq*invw_t;
        float r_first = max(invw_py*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
)GLSL";
    ss << "        float r_py = max(2.0f*mu0_sq/" << solver_fmt_float(impratio) << "f*r_first, MJMINVAL_CV);\n";
    ss << R"GLSL(
        float D_py = 1.0f/r_py;
        if (PYR_FULL) {
            // 全方向: 0,1=接線(並進)、2=ねじり(法線まわり)、3,4=転がり(接線1,2まわり)。各方向でJ_normal ± mu_k*J_k の2行。
            int ndir = condim - 1;
            for (int tk = 0; tk < ndir; tk++) {
                float mu_k = pair_props[pp+4+tk]*FSC;
                vec3 dir = (tk == 0 || tk == 3) ? tt1 : ((tk == 1 || tk == 4) ? tt2 : nn);
                for (int sg_i = 0; sg_i < 2; sg_i++) {
                    float sg = (sg_i == 0) ? 1.0f : -1.0f;
                    float jdot = 0.0f;
                    for (int di = 0; di < NV; di++) {
                        float jt = (tk < 2) ? dir.x*jacp_tmp(di*3)+dir.y*jacp_tmp(di*3+1)+dir.z*jacp_tmp(di*3+2)
                                            : dir.x*JACR(di*3)+dir.y*JACR(di*3+1)+dir.z*JACR(di*3+2);
                        float jv = j_normal_arr[di] + sg*mu_k*jt;
                        J(row,di) = jv;
                        jdot += jv*qvel_in[qv_off+di];
                    }
                    efc_D(row) = D_py;
                    efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
                    row++;
                }
            }
        } else {
        float mu_vals[2] = float[](fri0, fri1);
        for (int tk = 0; tk < 2; tk++) {
            float mu_k = mu_vals[tk];
            vec3 tang = (tk==0) ? tt1 : tt2;
            for (int di = 0; di < NV; di++) {
                float jt = tang.x*jacp_tmp(di*3)+tang.y*jacp_tmp(di*3+1)+tang.z*jacp_tmp(di*3+2);
                J(row,di) = j_normal_arr[di] + mu_k*jt;
            }
            float jdot = 0.0f;
            for (int di = 0; di < NV; di++) jdot += J(row,di)*qvel_in[qv_off+di];
            efc_D(row) = D_py;
            efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
            row++;
            for (int di = 0; di < NV; di++) {
                float jt = tang.x*jacp_tmp(di*3)+tang.y*jacp_tmp(di*3+1)+tang.z*jacp_tmp(di*3+2);
                J(row,di) = j_normal_arr[di] - mu_k*jt;
            }
            jdot = 0.0f;
            for (int di = 0; di < NV; di++) jdot += J(row,di)*qvel_in[qv_off+di];
            efc_D(row) = D_py;
            efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
            row++;
        }
        }
    } else if (contact_active) {
)GLSL";
  } else if(elliptic) {
    // 楕円錐(condim>=3, 摩擦>0): 法線・接線1・接線2の3行を1つの錐として扱う(摩擦はcondim 3まで。それ以外は呼び出し側でピラミッド錐にフォールバック済み)。
    ss << R"GLSL(
    vec3 nn = vec3(c_norm_x, c_norm_y, c_norm_z);
    vec3 tt1, tt2;
    if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));
    else tt1 = msl_cross(nn, vec3(0,1,0));
    tt1 = msl_norm(tt1); tt2 = msl_cross(nn, tt1);

    if (contact_active && condim >= 3 && fri0 > 1e-5f) {
        float r_n = max(invw_t*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
        for (int k_ = 0; k_ < 3; k_++) { efc_D(row+k_) = 0.0f; efc_floss(row+k_) = (k_ == 0) ? -2.0f : -3.0f; }
        float jd0 = 0.0f, jd1 = 0.0f, jd2 = 0.0f;
        for (int di = 0; di < NV; di++) {
            float j0 = j_normal_arr[di];
            float j1 = tt1.x*jacp_tmp(di*3)+tt1.y*jacp_tmp(di*3+1)+tt1.z*jacp_tmp(di*3+2);
            float j2 = tt2.x*jacp_tmp(di*3)+tt2.y*jacp_tmp(di*3+1)+tt2.z*jacp_tmp(di*3+2);
            J(row,di) = j0; J(row+1,di) = j1; J(row+2,di) = j2;
            float qv_ = qvel_in[qv_off+di];
            jd0 += j0*qv_; jd1 += j1*qv_; jd2 += j2*qv_;
        }
        efc_aref(row) = -b_val*jd0 - k_val*imp_val*pos;
        efc_aref(row+1) = -b_val*jd1;
        efc_aref(row+2) = -b_val*jd2;
        CP(row,0) = 1.0f/r_n; CP(row,1) = fri0; CP(row,2) = max(fri1, 1e-5f);
        row += 3;
    } else if (contact_active) {
)GLSL";
  } else {
    ss << "    if (contact_active) {\n";
  }

  ss << R"GLSL(
        for (int di = 0; di < NV; di++) J(row,di) = j_normal_arr[di];
        float r = max(invw_t*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
        efc_D(row) = 1.0f/r;
        float jdot = 0.0f;
        for (int di = 0; di < NV; di++) jdot += j_normal_arr[di]*qvel_in[qv_off+di];
        efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
        row++;
    }
    //SPC_END
}
barrier(); memoryBarrierBuffer(); memoryBarrierShared();
int nefc = tg_nefc;
SABL1

qacc(int(tid)) = 0.0f;
barrier(); memoryBarrierBuffer();

if (nefc == 0 && !EXPORT_QACC) {
    qfrc_constraint_out[qfc_off + int(tid)] = 0.0f;
    if (tid == 0u) for (int ci = 0; ci < MAX_CON; ci++) contact_fn_out[bid * uint(MAX_CON) + uint(ci)] = 0.0f;
    return;
}

SP_BUILD
WS_INIT
// qacc=0から始めるので M*qacc=0、J*qacc=0(Jaref=-aref)。行ごとに独立なので全スレッドで並列に更新する。
Ma(int(tid)) = 0.0f;
ELL_JINIT
barrier(); memoryBarrierBuffer();
WS_END

{ float s; JTF(s);
  grad(int(tid)) = Ma(int(tid)) - QFS(int(tid)) - s; }
barrier(); memoryBarrierBuffer();

SABL2
if (tid == 0u) { float gn = 0.0f; for (int i = 0; i < NV; i++) gn += grad(i)*grad(i);
  // warmstartでは初期勾配が小さく、相対GTOL_RELが厳しくなって反復が減らない。0始点の勾配規模(|qfrc_smooth|^2)を下限にして閾値を揃える。
  if (WARMSTART) { float qs = 0.0f; for (int i = 0; i < NV; i++) qs += QFS(i)*QFS(i); gn = max(gn, qs); }
  tg_g0 = gn; tg_done = 0;
  float tr = 0.0f; for (int i = 0; i < NV; i++) tr += QM(i,i); tg_ntol = NEWTON_TOL * tr; }
barrier(); memoryBarrierBuffer(); memoryBarrierShared();
for (int iter = 0; iter < NSOLVE; iter++) {
CG_BEGIN
    search_d(int(tid)) = 0.0f;
    cg_r(int(tid)) = -grad(int(tid));
    cg_p(int(tid)) = -grad(int(tid));
    barrier(); memoryBarrierBuffer();

    if (tid == 0u) { float s = 0.0f; for (int i = 0; i < NV; i++) { float v = cg_r(i); s += v*v; } tg_rr = s; tg_rr0 = s; }
    barrier(); memoryBarrierBuffer(); memoryBarrierShared();

    for (int cg_it = 0; cg_it < CG_ITERS; cg_it++) {
        if (tg_rr < 1e-20f || tg_rr < CG_TOL * tg_rr0) break;  // 残差2乗が初期値の相対CG_TOL未満なら不正確なNewton方向で十分

        float mp = MJMINVAL_SV * cg_p(int(tid));
        for (int j = 0; j < NV; j++) mp += QM(int(tid), j) * cg_p(j);

        for (int r2 = int(tid); r2 < nefc; r2 += NV) {
            float s = 0.0f; for (int j = 0; j < NV; j++) s += J(r2,j)*cg_p(j);
            ELL_CGJV
        }
        barrier(); memoryBarrierBuffer();
        ELL_CG2

        float jt = 0.0f; for (int r2 = 0; r2 < nefc; r2++) jt += J(r2,int(tid))*Jv_arr(r2);
        cg_Ap(int(tid)) = mp + jt;
        barrier(); memoryBarrierBuffer();

        if (tid == 0u) { float s = 0.0f; for (int i = 0; i < NV; i++) s += cg_p(i)*cg_Ap(i); tg_pAp = s; }
        barrier(); memoryBarrierBuffer(); memoryBarrierShared();

        float alpha_cg = tg_rr / max(tg_pAp, 1e-30f);
        search_d(int(tid)) += alpha_cg * cg_p(int(tid));
        cg_r(int(tid)) -= alpha_cg * cg_Ap(int(tid));
        barrier(); memoryBarrierBuffer();

        float old_rr = tg_rr;
        if (tid == 0u) { float s = 0.0f; for (int i = 0; i < NV; i++) { float v = cg_r(i); s += v*v; } tg_rr = s; }
        barrier(); memoryBarrierBuffer(); memoryBarrierShared();

        float beta_cg = tg_rr / max(old_rr, 1e-30f);
        cg_p(int(tid)) = cg_r(int(tid)) + beta_cg * cg_p(int(tid));
        barrier(); memoryBarrierBuffer();
    }
CG_END
    SABL3
    MV_SEARCH
    barrier(); memoryBarrierBuffer();

LS_BEGIN
    if (tid == 0u) {
        for (int r2 = 0; r2 < nefc; r2++) {
            float s = 0.0f; for (int j = 0; j < NV; j++) s += J(r2,j)*search_d(j);
            Jv_arr(r2) = s;
        }
        float qg=0.0f,lg=0.0f,qc=0.0f,lc=0.0f;
        for (int i = 0; i < NV; i++) { qg += 0.5f*search_d(i)*Mv_arr(i); lg += search_d(i)*(Ma(i)-QFS(i)); }
        for (int r2 = 0; r2 < nefc; r2++) { qc += 0.5f*efc_D(r2)*Jv_arr(r2)*Jv_arr(r2)*act(r2); lc += -efc_force(r2)*Jv_arr(r2); }
        ELL_S_QC
        float dnom = 2.0f*(qg+qc);
        float an = clamp(-(lg+lc)/max(dnom, MJMINVAL_SV), -2.0f, 2.0f);
        // コストの導関数に対する二分法で厳密な1次元最小化を行う(区分二次の拘束で固定刻みの候補では1反復の進みが小さいため)。
        float abis = 0.0f;
        {
            float lo_a = 0.0f, hi_a = 2.0f;
            for (int bi = 0; bi < 10; bi++) {
                float mid = 0.5f*(lo_a+hi_a);
                float dd = lg + mid*2.0f*qg;
                for (int r2 = 0; r2 < nefc; r2++) {
                    float x = Jaref(r2) + mid*Jv_arr(r2);
                    float fl = efc_floss(r2); float Dd = efc_D(r2);
                    float dc = 0.0f;
                    if (fl < 0.0f) { dc = Dd*x; } else if (fl > 0.0f) { dc = (abs(Dd*x) < fl) ? Dd*x : ((x > 0.0f) ? fl : -fl); }
                    else if (x < 0.0f) { dc = Dd*x; }
                    dd += dc*Jv_arr(r2);
                }
                ELL_S_DD
                if (dd > 0.0f) hi_a = mid; else lo_a = mid;
            }
            abis = 0.5f*(lo_a+hi_a);
        }
        float als[5] = float[](abis, an, 0.5f*an, 0.1f*an, 0.01f);
        float bc = 1e30f, ba_local = 0.0f;
        float cc2=0.0f; for (int r2 = 0; r2 < nefc; r2++) cc2 += efc_cost(efc_D(r2), Jaref(r2), efc_floss(r2));
        ELL_S_C0
        float cg=0.0f; for (int i = 0; i < NV; i++) cg += 0.5f*(Ma(i)-QFS(i))*qacc(i);
        bc = cc2+cg;
        for (int ai = 0; ai < 5; ai++) {
            float a = als[ai]; float tc2=0.0f;
            for (int r2 = 0; r2 < nefc; r2++) { float x = Jaref(r2)+a*Jv_arr(r2); tc2 += efc_cost(efc_D(r2), x, efc_floss(r2)); }
            ELL_S_CA
            float tg2 = cg + a*lg + 0.5f*a*a*(2.0f*qg); float tt = tc2+tg2;
            if (tt < bc) { bc=tt; ba_local=a; }
        }
        tg_ba = ba_local;
        // 1反復のコスト改善が相対1e-6未満(または改善なし)なら収束とみなす。静止付近のenvは1〜2反復で収束し、残りのNSOLVE回を丸ごと省ける。
        tg_done = (ba_local == 0.0f) ? 1 : 0;
        for (int r2 = 0; r2 < nefc; r2++) Jaref(r2) += ba_local*Jv_arr(r2);
        for (int r2 = 0; r2 < nefc; r2++) EFC_REFRESH(r2);
    }
LS_END
    SABL4
    barrier(); memoryBarrierBuffer(); memoryBarrierShared();
    float ba = tg_ba;

    qacc(int(tid)) += ba * search_d(int(tid));
    Ma(int(tid)) += ba * Mv_arr(int(tid));
    barrier(); memoryBarrierBuffer();

    { float s; JTF(s);
      grad(int(tid)) = Ma(int(tid)) - QFS(int(tid)) - s; }
    barrier(); memoryBarrierBuffer();
    // 勾配ノルムが初期値の相対GTOL_REL(2乗比)未満なら収束とみなして打ち切る。静止付近のenvは少ない反復で収束し、残りのNSOLVE回を省ける。
    if (tid == 0u) { float gn = 0.0f; for (int i = 0; i < NV; i++) gn += grad(i)*grad(i); if (gn < GTOL_REL*tg_g0) tg_done = 1; }
    barrier(); memoryBarrierBuffer(); memoryBarrierShared();
    TG_BREAK
}

qacc_out[uint(int(tid))*NBATCH+bid] = qacc(int(tid));
{ float s; JTF(s);
  qfrc_constraint_out[qfc_off + int(tid)] = s; }
barrier(); memoryBarrierBuffer();
// 接触ごとの法線方向の力(ピラミッド錐は全ファセットの力の和)。cfrc_ext算出用。
if (tid == 0u) {
    int nc_out = int(contact_count_in[bid]);
    for (int ci = 0; ci < nc_out && ci < MAX_CON; ci++) {  // cfrcはcontact_count個しか読まないので128個全部は書かない
        float fn = 0.0f;
        if (ci < tg_ncp) ELL_FN
        contact_fn_out[bid * uint(MAX_CON) + uint(ci)] = fn;
    }
}
)GLSL";

  // Newton方向 (M + J^T diag(D*act) J) s = -grad を共有メモリ上のコレスキーで直接解く。CG(最大30反復x約7回のbarrier)より命令数が数分の1で、方向も厳密になる。
  // 1スレッド=1行(dof)。Hの行を作って(非アクティブ行は飛ばす)、列ごとに1回のbarrierで分解し、前進/後退代入も列方向に並列化する。
  const std::string kDirectSolve = R"GLSL(
    {
        // Hは対称なので、レーンtが担当するのは組(t, (t+d)%NV) d=0..NV/2 だけ(NV/2+1個。全NV個を計算する従来の約半分の命令数)
        const int NH = NV/2 + 1;
        int cj[NH];
        float ah[NH];
        for (int d = 0; d < NH; d++) { cj[d] = (int(tid) + d) % NV; ah[d] = QM(int(tid), cj[d]) + ((d == 0) ? MJMINVAL_SV : 0.0f); }
        for (int r2 = 0; r2 < nefc; r2++) {
            float jt = J(r2, int(tid)) * (efc_D(r2) * act(r2));
            for (int d = 0; d < NH; d++) ah[d] += jt * J(r2, cj[d]);
        }
        ELL_HB
        for (int d = 0; d < NH; d++) { H(int(tid)*NV + cj[d]) = ah[d]; H(cj[d]*NV + int(tid)) = ah[d]; }
    }
    barrier();
    for (int j = 0; j < NV; j++) {
        float dj = H(j*NV + j);
        for (int k = 0; k < j; k++) { float l = H(j*NV + k); dj -= l*l; }
        dj = sqrt(max(dj, 1e-6f));
        if (int(tid) > j) {
            float sj = H(int(tid)*NV + j);
            for (int k = 0; k < j; k++) sj -= H(int(tid)*NV + k) * H(j*NV + k);
            H(int(tid)*NV + j) = sj / dj;
        }
        if (int(tid) == j) sh_ld[j] = dj;
        barrier();
    }
    {
        float bt = -grad(int(tid));
        for (int i = 0; i < NV; i++) {
            if (int(tid) == i) sh_bc[i] = bt / sh_ld[i];
            barrier();
            if (int(tid) > i) bt -= H(int(tid)*NV + i) * sh_bc[i];
        }
        float yt = sh_bc[int(tid)];
        for (int i = NV - 1; i >= 0; i--) {
            if (int(tid) == i) sh_bc[NV + i] = yt / sh_ld[i];
            barrier();
            if (int(tid) < i) yt -= H(i*NV + int(tid)) * sh_bc[NV + i];
        }
        search_d(int(tid)) = sh_bc[NV + int(tid)];
    }
    barrier();
)GLSL";

  // fast版(物体が多いシーン): 行・列の非零リストでJ積を疎にし、Mは木ごとのブロック対角なので非零範囲だけ掛ける。CGのdotは木構造の並列総和、前処理はJacobi(M+J^T D Jの対角)。
  const std::string kSpBuild = R"GLSL(
    int mlo = NV, mhi = -1;
    MLOHI_SCAN
    if (mhi < 0) { mlo = int(tid); mhi = int(tid); }
    for (int r2 = int(tid); r2 < nefc; r2 += NV) {
        int c = 0;
        for (int j = 0; j < NV; j++) { if (J(r2,j) != 0.0f) { if (c < SP_KR) RIDX(r2,c) = float(j); c++; } }
        solver_scratch[s_off + RNNZ_OFF + r2] = float(c <= SP_KR ? c : -1);
    }
    {
        int c = 0;
        for (int r2 = 0; r2 < nefc; r2++) { if (J(r2,int(tid)) != 0.0f) { if (c < SP_KC) CIDX(int(tid),c) = float(r2); c++; } }
        solver_scratch[s_off + CNNZ_OFF + int(tid)] = float(c <= SP_KC ? c : -1);
    }
    barrier(); memoryBarrierBuffer();
)GLSL";
  // sparse: 行リストは構築時に書き済み(RNNZも)。列リスト(CIDX/CVAL/CNNZ)を、行リストを走査して作る(スレッド=dof、行番号昇順なので密と同じ加算順)。
  const std::string kSpBuildSparse = R"GLSL(
    int mlo = NV, mhi = -1;
    MLOHI_SCAN
    if (mhi < 0) { mlo = int(tid); mhi = int(tid); }
    {
        int c = 0;
        const int me_ = int(tid);
        for (int r2 = 0; r2 < nefc; r2++) {
            int n_ = RNNZ(r2);
            if (n_ <= 0 || int(RIDX(r2,0)) > me_ || int(RIDX(r2,n_-1)) < me_) continue;
            for (int k = 0; k < n_; k++) {
                if (int(RIDX(r2,k)) == me_) { if (c < SP_KC) { CIDX(me_,c) = float(r2); CVAL(me_,c) = RVAL(r2,k); } c++; break; }
            }
        }
        solver_scratch[s_off + CNNZ_OFF + int(tid)] = float(c <= SP_KC ? c : -1);
    }
    barrier(); memoryBarrierBuffer();
)GLSL";
  const std::string kPrec = R"GLSL(
    {   // Jacobi前処理: M+J^T(D act)Jの対角(楕円錐の行はそのHessianの対角)
        float dg = QMT(int(tid));
        int cn_ = CNNZ(int(tid));
        int nn_ = cn_ >= 0 ? cn_ : nefc;
        for (int k_ = 0; k_ < nn_; k_++) {
            int r_ = cn_ >= 0 ? int(CIDX(int(tid),k_)) : k_;
            float jr_ = JCOL_AT;
            float w_ = efc_D(r_)*act(r_);
            PREC_CONE
            dg += w_*jr_*jr_;
        }
        PREC(int(tid)) = 1.0f / max(dg, 1e-8f);
    }
    BARB();
)GLSL";
  const std::string kCgFast = R"GLSL(
    search_d(int(tid)) = 0.0f;
    cg_r(int(tid)) = -grad(int(tid));
)GLSL" + kPrec + R"GLSL(
    float rr, rz;
    {
        float z0_ = cg_r(int(tid))*PREC(int(tid));
        cg_p(int(tid)) = z0_;
        BLOCKSUM2(cg_r(int(tid))*cg_r(int(tid)), cg_r(int(tid))*z0_, rr, rz)
    }
    const float rr0 = rr;
    BARB();
    for (int cg_it = 0; cg_it < CG_ITERS; cg_it++) {
        if (rr < 1e-20f || rr < CG_TOL * rr0) break;
        float mp = MJMINVAL_SV * cg_p(int(tid));
        for (int j = mlo; j <= mhi; j++) mp += QMT(j) * cg_p(j);
        for (int r2 = int(tid); r2 < nefc; r2 += NV) {
            float s = 0.0f;
            int rn = RNNZ(r2);
            CG_ROWDOT
            ELL_CGJV
        }
        BARB();
        ELL_CG2
        float jt = 0.0f;
        { int cn = CNNZ(int(tid));
          CG_COLDOT }
        cg_Ap(int(tid)) = mp + jt;
        float pAp_, unused_;
        BLOCKSUM2(cg_p(int(tid))*cg_Ap(int(tid)), 0.0f, pAp_, unused_)
        float alpha_cg = rz / max(pAp_, 1e-30f);
        search_d(int(tid)) += alpha_cg * cg_p(int(tid));
        cg_r(int(tid)) -= alpha_cg * cg_Ap(int(tid));
        float z_ = cg_r(int(tid))*PREC(int(tid));
        float rzn;
        BLOCKSUM2(cg_r(int(tid))*cg_r(int(tid)), cg_r(int(tid))*z_, rr, rzn)
        float beta_cg = rzn / max(rz, 1e-30f);
        rz = rzn;
        cg_p(int(tid)) = z_ + beta_cg * cg_p(int(tid));
        BARB();
    }
)GLSL";
  const std::string kLineSearchParallel = R"GLSL(
    // 直線探索を全スレッドで並列に行う(共有メモリ版)。行(拘束)はスレッドに割り当て、合計は共有配列に書いてbarrier後に全スレッドが同じ順で足すので結果は全スレッドで一致する。
    for (int r2 = int(tid); r2 < nefc; r2 += NV) { float s = 0.0f; for (int j = 0; j < NV; j++) s += J(r2,j)*search_d(j); Jv_arr(r2) = s; }
    ELL_P_BAR
    {
        float sd_ = search_d(int(tid));
        sh_red[int(tid)] = sd_*(Ma(int(tid)) - QFS(int(tid)));
        sh_red[NV+int(tid)] = 0.5f*sd_*Mv_arr(int(tid));
        sh_red[2*NV+int(tid)] = 0.5f*(Ma(int(tid)) - QFS(int(tid)))*qacc(int(tid));
        float qc_p = 0.0f, lc_p = 0.0f;
        for (int r2 = int(tid); r2 < nefc; r2 += NV) { qc_p += 0.5f*efc_D(r2)*Jv_arr(r2)*Jv_arr(r2)*act(r2); lc_p += -efc_force(r2)*Jv_arr(r2); }
        ELL_P_QC
        sh_red[3*NV+int(tid)] = qc_p; sh_red[4*NV+int(tid)] = lc_p;
    }
    barrier();
    float lg = 0.0f, qg = 0.0f, cg = 0.0f, qc = 0.0f, lc = 0.0f;
    for (int i = 0; i < NV; i++) { lg += sh_red[i]; qg += sh_red[NV+i]; cg += sh_red[2*NV+i]; qc += sh_red[3*NV+i]; lc += sh_red[4*NV+i]; }
    barrier();
    float dnom = 2.0f*(qg+qc);
    float an = clamp(-(lg+lc)/max(dnom, MJMINVAL_SV), -2.0f, 2.0f);
    // コストの導関数に対する二分法で厳密な1次元最小化を行う。
    float lo_a = 0.0f, hi_a = 2.0f;
    for (int bi = 0; bi < 10; bi++) {
        float mid = 0.5f*(lo_a+hi_a);
        float dd_p = 0.0f;
        for (int r2 = int(tid); r2 < nefc; r2 += NV) {
            float x = Jaref(r2) + mid*Jv_arr(r2);
            float fl = efc_floss(r2); float Dd = efc_D(r2);
            float dc = 0.0f;
            if (fl < 0.0f) { dc = Dd*x; } else if (fl > 0.0f) { dc = (abs(Dd*x) < fl) ? Dd*x : ((x > 0.0f) ? fl : -fl); }
            else if (x < 0.0f) { dc = Dd*x; }
            dd_p += dc*Jv_arr(r2);
        }
        ELL_P_DD
        sh_red[int(tid)] = dd_p;
        barrier();
        float dd = lg + mid*2.0f*qg;
        for (int i = 0; i < NV; i++) dd += sh_red[i];
        barrier();
        if (abs(dd) < LS_TOL*abs(lg+lc)) { lo_a = mid; hi_a = mid; break; }  // 導関数がほぼ0なら打ち切る(厳密なNewton方向ではalpha=1で1回目に終わる)。全スレッドで同じ値なのでbarrierは揃う
        if (dd > 0.0f) hi_a = mid; else lo_a = mid;
    }
    float abis = 0.5f*(lo_a+hi_a);
    float als[5] = float[](abis, an, 0.5f*an, 0.1f*an, 0.01f);
    {
        float cc_p = 0.0f; float tc_p0 = 0.0f, tc_p1 = 0.0f, tc_p2 = 0.0f, tc_p3 = 0.0f, tc_p4 = 0.0f;
        for (int r2 = int(tid); r2 < nefc; r2 += NV) {
            float Dd = efc_D(r2), fl = efc_floss(r2), jr = Jaref(r2), jv = Jv_arr(r2);
            cc_p += efc_cost(Dd, jr, fl);
            tc_p0 += efc_cost(Dd, jr + als[0]*jv, fl); tc_p1 += efc_cost(Dd, jr + als[1]*jv, fl); tc_p2 += efc_cost(Dd, jr + als[2]*jv, fl);
            tc_p3 += efc_cost(Dd, jr + als[3]*jv, fl); tc_p4 += efc_cost(Dd, jr + als[4]*jv, fl);
        }
        ELL_P_C
        sh_red[int(tid)] = cc_p; sh_red[NV+int(tid)] = tc_p0; sh_red[2*NV+int(tid)] = tc_p1; sh_red[3*NV+int(tid)] = tc_p2; sh_red[4*NV+int(tid)] = tc_p3; sh_red[5*NV+int(tid)] = tc_p4;
    }
    barrier();
    float cc2 = 0.0f; float tcs[5] = float[](0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < NV; i++) { cc2 += sh_red[i]; for (int ai = 0; ai < 5; ai++) tcs[ai] += sh_red[(1+ai)*NV+i]; }
    float bc = cc2 + cg, ba_local = 0.0f;
    for (int ai = 0; ai < 5; ai++) {
        float a = als[ai];
        float tt = tcs[ai] + cg + a*lg + 0.5f*a*a*(2.0f*qg);
        if (tt < bc) { bc = tt; ba_local = a; }
    }
    ELL_P_UPD
    if (tid == 0u) {
        tg_ba = ba_local;
        // 1反復のコスト改善が無ければ収束とみなす。
        tg_done = (ba_local == 0.0f || -(lg+lc) < tg_ntol) ? 1 : 0;
    }
    barrier();
)GLSL";
  {
    static const int sabl = getenv("MJMLX_SABL") ? atoi(getenv("MJMLX_SABL")) : 0;  // 計測用: 1=拘束構築直後、2=初期勾配直後でqfrc_constraint=0を書いて終了
    std::string body = ss.str();
    if(flex_nrigid >= 0) {  // flex接触(pair番号>=flex_nrigid): flex側の並進ヤコビアンは重心座標で配分した頂点(world直下のslide x/y/z)の単位行列。flexが無いモデルではこの置換は走らない。
      if(sparse) throw std::logic_error("mjmlx solver: flex接触はsparseと併用できない");
      const std::string k2 = "    {\n        int rid = int(body_rootid_buf[body2]);", k1 = "    {\n        int rid = int(body_rootid_buf[body1]);";
      const size_t q2 = body.find(k2), q1 = body.find(k1, q2);
      if(q2 == std::string::npos || q1 == std::string::npos) throw std::logic_error("mjmlx solver: flex接触の置換位置が見つからない");
      const std::string flex_blk = "    if (pair_idx >= " + std::to_string(flex_nrigid) + ") {\n"
        "        int xo_ = (int(bid) * MAX_CON + ci) * 12;\n"
        "        for (int k_ = 0; k_ < 4; k_++) { int da_ = int(fcon_in[xo_+k_]); float w_ = fcon_in[xo_+4+k_];\n"
        "            if (da_ >= 0) { jacp_tmp(da_*3) += w_; jacp_tmp((da_+1)*3+1) += w_; jacp_tmp((da_+2)*3+2) += w_; } }\n"
        "        invw_t += fcon_in[xo_+8];\n"
        "    } else\n";
      body.insert(q2, flex_blk);
      // 接線方向をmju_makeFrameと同じにする(ピラミッド錐は接線の向きで結果が変わる): y基準は|n.y|<0.5なら(0,1,0)、さもなくば(0,0,1)
      const std::string tk = "if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));\n    else tt1 = msl_cross(nn, vec3(0,1,0));\n    tt1 = msl_norm(tt1);";
      const std::string tk2 = "if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));\n            else tt1 = msl_cross(nn, vec3(0,1,0));\n            tt1 = msl_norm(tt1);";
      const std::string mk = "{ vec3 yr_ = abs(nn.y) < 0.5f ? vec3(0,1,0) : vec3(0,0,1); tt1 = msl_norm(yr_ - nn * dot(nn, yr_)); }";
      for(const std::string* kk : {&tk, &tk2})
        for(size_t q = body.find(*kk); q != std::string::npos; q = body.find(*kk, q + mk.size())) body.replace(q, kk->size(), mk);
      // else節は直後の1ブロックだけ。body2ブロックの終端(= body1ブロックの直前)まで { } で囲む必要はない(`else {...}`の1文)。
    }
    {  // J行の書き込み(等式・frictionloss・limit・接触)。密(従来)は元のテキスト、sparse(MJMLX_SOLVER_SPARSE)は(列番号,値)のリストを書く。
      auto rall = [&](const std::string& key, const std::string& with) { for(size_t q = body.find(key); q != std::string::npos; q = body.find(key, q + with.size())) body.replace(q, key.size(), with); };
      if(!sparse) {
        rall("EQ_J_ROW", R"GLSL(    for (int di = 0; di < NV; di++) {
        float jv_ = 0.0f;
        if (is_ten) { jv_ = TENJ_(d1, di) - ((d2 >= 0) ? dpoly * TENJ_(d2, di) : 0.0f); }
        else { jv_ = (di == d1 ? 1.0f : 0.0f) - ((d2 >= 0 && di == d2) ? dpoly : 0.0f); }
        J(ei, di) = jv_;
    }
)GLSL");
        rall("FL_J_ROW", "    for (int di = 0; di < NV; di++) J(row, di) = 0.0f;\n    J(row, dof) = 1.0f;\n");
        rall("LIM_J_ROW", "for (int di = 0; di < NV; di++) J(nefc, di) = 0.0f;\n        J(nefc, dof) = sgn;\n");
        rall("    //SPC_BEGIN\n", "");
        rall("    //SPC_END\n", "");
      } else {
        // 等式(joint): 非零はd1(値1)とd2(値-dpoly)の高々2個。列番号の昇順に並べる(密と同じ加算順になる)。
        rall("EQ_J_ROW", R"GLSL(    {
        int a_ = d1, b_ = (d2 >= 0) ? d2 : -1; float va_ = 1.0f, vb_ = -dpoly;
        if (b_ >= 0 && b_ < a_) { int ti_ = a_; a_ = b_; b_ = ti_; float tv_ = va_; va_ = vb_; vb_ = tv_; }
        RIDX(ei,0) = float(a_); RVAL(ei,0) = va_;
        if (b_ >= 0) { RIDX(ei,1) = float(b_); RVAL(ei,1) = vb_; RNNZ_SET(ei, 2); } else { RNNZ_SET(ei, 1); }
    }
)GLSL");
        rall("FL_J_ROW", "    RIDX(row,0) = float(dof); RVAL(row,0) = 1.0f; RNNZ_SET(row, 1);\n");
        rall("LIM_J_ROW", "RIDX(nefc,0) = float(dof); RVAL(nefc,0) = sgn; RNNZ_SET(nefc, 1);\n");
        const size_t b0 = body.find("    //SPC_BEGIN\n"), e0 = body.find("    //SPC_END\n");
        if(b0 == std::string::npos || e0 == std::string::npos || e0 < b0) throw std::logic_error("mjmlx solver: sparse接触の置換位置が見つからない");
        std::string sc = R"GLSL(
    // sparse: この接触が関わるdof(2つのbodyの祖先dofの和集合、昇順。pair_dofsに事前計算)だけでヤコビアンを作る。
    const int pdl_ = pair_idx * SP_PD;
    const int pn_ = int(pair_dofs[pdl_]);
    float jp_[SP_KR*3];
    float jn_[SP_KR];
    for (int k = 0; k < pn_*3; k++) jp_[k] = 0.0f;
    {
        int rid = int(body_rootid_buf[body2]);
        float ox = c_pos_x - SCOM(rid*3);
        float oy = c_pos_y - SCOM(rid*3+1);
        float oz = c_pos_z - SCOM(rid*3+2);
        for (int k = 0; k < pn_; k++) {
            int di = int(pair_dofs[pdl_+1+k]);
            if (body_dof_masks_buf[body2*NV+di] < 0.5f) continue;
            float ax=CDOF(di*6),ay=CDOF(di*6+1),az=CDOF(di*6+2);
            float lx=CDOF(di*6+3),ly=CDOF(di*6+4),lz=CDOF(di*6+5);
            jp_[k*3+0] += lx + (ay*oz - az*oy);
            jp_[k*3+1] += ly + (az*ox - ax*oz);
            jp_[k*3+2] += lz + (ax*oy - ay*ox);
        }
    }
    {
        int rid = int(body_rootid_buf[body1]);
        float ox = c_pos_x - SCOM(rid*3);
        float oy = c_pos_y - SCOM(rid*3+1);
        float oz = c_pos_z - SCOM(rid*3+2);
        for (int k = 0; k < pn_; k++) {
            int di = int(pair_dofs[pdl_+1+k]);
            if (body_dof_masks_buf[body1*NV+di] < 0.5f) continue;
            float ax=CDOF(di*6),ay=CDOF(di*6+1),az=CDOF(di*6+2);
            float lx=CDOF(di*6+3),ly=CDOF(di*6+4),lz=CDOF(di*6+5);
            jp_[k*3+0] -= lx + (ay*oz - az*oy);
            jp_[k*3+1] -= ly + (az*ox - ax*oz);
            jp_[k*3+2] -= lz + (ax*oy - ay*ox);
        }
    }
    for (int k = 0; k < pn_; k++) jn_[k] = c_norm_x*jp_[k*3] + c_norm_y*jp_[k*3+1] + c_norm_z*jp_[k*3+2];
    vec3 nn = vec3(c_norm_x, c_norm_y, c_norm_z);
    vec3 tt1, tt2;
    if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));
    else tt1 = msl_cross(nn, vec3(0,1,0));
    tt1 = msl_norm(tt1); tt2 = msl_cross(nn, tt1);
)GLSL";
        if(use_pyramidal) {
          sc += R"GLSL(
    if (condim >= 3 && contact_active) {
        float mu0 = fri0, mu0_sq = mu0*mu0;
        float invw_py = invw_t + mu0_sq*invw_t;
        float r_first = max(invw_py*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
)GLSL";
          sc += "        float r_py = max(2.0f*mu0_sq/" + detail_solver::solver_fmt_float(impratio) + "f*r_first, MJMINVAL_CV);\n";
          sc += R"GLSL(
        float D_py = 1.0f/r_py;
        float mu_vals[2] = float[](fri0, fri1);
        for (int tk = 0; tk < 2; tk++) {
            float mu_k = mu_vals[tk];
            vec3 tang = (tk==0) ? tt1 : tt2;
            for (int sg_i = 0; sg_i < 2; sg_i++) {
                float sg = (sg_i == 0) ? 1.0f : -1.0f;
                float jdot = 0.0f;
                for (int k = 0; k < pn_; k++) {
                    int di = int(pair_dofs[pdl_+1+k]);
                    float jt = tang.x*jp_[k*3]+tang.y*jp_[k*3+1]+tang.z*jp_[k*3+2];
                    float jv = jn_[k] + sg*mu_k*jt;
                    RIDX(row,k) = float(di); RVAL(row,k) = jv;
                    jdot += jv*qvel_in[qv_off+di];
                }
                RNNZ_SET(row, pn_);
                efc_D(row) = D_py;
                efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
                row++;
            }
        }
    } else if (contact_active) {
)GLSL";
        } else if(elliptic) {
          sc += R"GLSL(
    if (contact_active && condim >= 3 && fri0 > 1e-5f) {
        float r_n = max(invw_t*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
        for (int k_ = 0; k_ < 3; k_++) { efc_D(row+k_) = 0.0f; efc_floss(row+k_) = (k_ == 0) ? -2.0f : -3.0f; }
        float jd0 = 0.0f, jd1 = 0.0f, jd2 = 0.0f;
        for (int k = 0; k < pn_; k++) {
            int di = int(pair_dofs[pdl_+1+k]);
            float j0 = jn_[k];
            float j1 = tt1.x*jp_[k*3]+tt1.y*jp_[k*3+1]+tt1.z*jp_[k*3+2];
            float j2 = tt2.x*jp_[k*3]+tt2.y*jp_[k*3+1]+tt2.z*jp_[k*3+2];
            RIDX(row,k) = float(di); RVAL(row,k) = j0;
            RIDX(row+1,k) = float(di); RVAL(row+1,k) = j1;
            RIDX(row+2,k) = float(di); RVAL(row+2,k) = j2;
            float qv_ = qvel_in[qv_off+di];
            jd0 += j0*qv_; jd1 += j1*qv_; jd2 += j2*qv_;
        }
        RNNZ_SET(row, pn_); RNNZ_SET(row+1, pn_); RNNZ_SET(row+2, pn_);
        efc_aref(row) = -b_val*jd0 - k_val*imp_val*pos;
        efc_aref(row+1) = -b_val*jd1;
        efc_aref(row+2) = -b_val*jd2;
        CP(row,0) = 1.0f/r_n; CP(row,1) = fri0; CP(row,2) = max(fri1, 1e-5f);
        row += 3;
    } else if (contact_active) {
)GLSL";
        } else {
          sc += "    if (contact_active) {\n";
        }
        sc += R"GLSL(
        float jdot = 0.0f;
        for (int k = 0; k < pn_; k++) {
            int di = int(pair_dofs[pdl_+1+k]);
            RIDX(row,k) = float(di); RVAL(row,k) = jn_[k];
            jdot += jn_[k]*qvel_in[qv_off+di];
        }
        RNNZ_SET(row, pn_);
        float r = max(invw_t*(1.0f-imp_val)/imp_val, MJMINVAL_CV);
        efc_D(row) = 1.0f/r;
        efc_aref(row) = -b_val*jdot - k_val*imp_val*pos;
        row++;
    }
)GLSL";
        body.replace(b0, e0 + std::string("    //SPC_END\n").size() - b0, sc);
      }
    }
    {  // warmstart(MuJoCo mj_fwdConstraint): 前stepのqaccとqacc_smooth(=M^-1 qfrc_smooth)のコスト(Gauss+拘束)が小さい方を初期値にする。無効時はWS_*を消すだけで従来と同じGLSL
      auto rep_all = [&](const std::string& key, const std::string& with) { for(size_t q = body.find(key); q != std::string::npos; q = body.find(key, q + with.size())) body.replace(q, key.size(), with); };
      if(warmstart) {
        // qacc_smooth = M^-1 qfrc_smooth を木(Mのブロック対角)ごとに並列なコレスキーで解く。結果はsearch_dに入る。
        // 全dofを1列ずつ分解すると逐次のbarrierがNV回になるが、各木を同時に1列ずつ進めれば最大の木のdof数回で済む(Go2は18 -> 6)。
        // 木の境界は行の最後の非零列の累積最大から決める(数値的に0の要素があっても境界を誤らない)。
        const std::string chol = R"GLSL(
    {
        int hi_ = int(tid);
        for (int j = NV - 1; j > int(tid); j--) if (QM(int(tid), j) != 0.0f) { hi_ = j; break; }
        sh_bc[int(tid)] = float(hi_);
        barrier();
        int bs_ = 0, be_ = NV - 1; bool fe_ = false; float cm_ = 0.0f;
        for (int j = 0; j < NV; j++) {
            cm_ = max(cm_, sh_bc[j]);
            if (int(cm_) <= j) { if (j < int(tid)) bs_ = j + 1; else if (!fe_) { be_ = j; fe_ = true; } }
        }
        barrier();
        sh_bc[NV + int(tid)] = float(be_ - bs_ + 1);
        barrier();
        int mb_ = 0; for (int j = 0; j < NV; j++) mb_ = max(mb_, int(sh_bc[NV + j]));
        const int nb_ = be_ - bs_ + 1;
        if (mb_ <= 6) {
            // 木が6dof以下なら、各レーンが自分の木を私有レジスタ上で冗長に解く(共有メモリのbarrierなし)。余りは単位行列/右辺0で埋める。
            float A[6][6]; float y[6];
            for (int i = 0; i < 6; i++) {
                for (int j = 0; j < 6; j++) A[i][j] = (i == j) ? 1.0f : 0.0f;
                y[i] = 0.0f;
            }
            for (int i = 0; i < 6; i++) if (i < nb_) {
                for (int j = 0; j <= i; j++) A[i][j] = QM(bs_ + i, bs_ + j) + ((i == j) ? MJMINVAL_SV : 0.0f);
                y[i] = QFS(bs_ + i);
            }
            for (int j = 0; j < 6; j++) {
                float d = A[j][j];
                for (int k = 0; k < j; k++) d -= A[j][k]*A[j][k];
                d = sqrt(max(d, 1e-6f));
                A[j][j] = d;
                for (int i = j + 1; i < 6; i++) {
                    float sj = A[i][j];
                    for (int k = 0; k < j; k++) sj -= A[i][k]*A[j][k];
                    A[i][j] = sj / d;
                }
            }
            for (int i = 0; i < 6; i++) { float sj = y[i]; for (int k = 0; k < i; k++) sj -= A[i][k]*y[k]; y[i] = sj / A[i][i]; }
            for (int i = 5; i >= 0; i--) { float sj = y[i]; for (int k = i + 1; k < 6; k++) sj -= A[k][i]*y[k]; y[i] = sj / A[i][i]; }
            search_d(int(tid)) = y[int(tid) - bs_];
        } else {
        for (int c = bs_; c <= int(tid); c++) H(int(tid)*NV + c) = QM(int(tid), c) + ((c == int(tid)) ? MJMINVAL_SV : 0.0f);
        barrier();
        for (int jj = 0; jj < mb_; jj++) {
            const int j = bs_ + jj;
            if (jj < nb_) {
                float dj = H(j*NV + j);
                for (int k = bs_; k < j; k++) { float l = H(j*NV + k); dj -= l*l; }
                dj = sqrt(max(dj, 1e-6f));
                if (int(tid) > j) {
                    float sj = H(int(tid)*NV + j);
                    for (int k = bs_; k < j; k++) sj -= H(int(tid)*NV + k) * H(j*NV + k);
                    H(int(tid)*NV + j) = sj / dj;
                }
                if (int(tid) == j) sh_ld[j] = dj;
            }
            barrier();
        }
        float bt = QFS(int(tid));
        for (int ii = 0; ii < mb_; ii++) {
            const int i = bs_ + ii;
            if (ii < nb_ && int(tid) == i) sh_bc[i] = bt / sh_ld[i];
            barrier();
            if (ii < nb_ && int(tid) > i) bt -= H(int(tid)*NV + i) * sh_bc[i];
        }
        float yt = sh_bc[int(tid)];
        for (int ii = mb_ - 1; ii >= 0; ii--) {
            const int i = bs_ + ii;
            if (ii < nb_ && int(tid) == i) sh_bc[NV + i] = yt / sh_ld[i];
            barrier();
            if (ii < nb_ && int(tid) < i) yt -= H(i*NV + int(tid)) * sh_bc[NV + i];
        }
        search_d(int(tid)) = sh_bc[NV + int(tid)];
        }
    }
    barrier();
)GLSL";
        std::string cone_c;
        if(elliptic) {
          cone_c = "for (int ci2 = int(tid); ci2 < tg_ncp; ci2 += NV) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; vec3 p_ = CONE_P3(r0_);\n"
                   "        cone_fh(p_, CONE_X(r0_), c_, f_, H_); cw += c_; cone_fh(p_, vec3(efc_force(r0_), efc_force(r0_+1), efc_force(r0_+2)), c_, f_, H_); cs += c_; }";
        }
        const std::string init = "{  // warmstart\nqacc(int(tid)) = qacc_prev_in[uint(int(tid))*NBATCH+bid];\nbarrier();\n" + chol + R"GLSL(
barrier();
{ float s = 0.0f; for (int j = 0; j < NV; j++) s += QM(int(tid), j)*qacc(j); Ma(int(tid)) = s; }
for (int r2 = int(tid); r2 < nefc; r2 += NV) {
    float jw = 0.0f, js = 0.0f;
    for (int j = 0; j < NV; j++) { float jj = J(r2,j); jw += jj*qacc(j); js += jj*search_d(j); }
    Jaref(r2) = jw - efc_aref(r2); efc_force(r2) = js - efc_aref(r2);  // efc_forceは直後のEFC_REFRESHで上書きする一時領域
}
barrier();
{
    float cw = 0.5f*qacc(int(tid))*Ma(int(tid)) - qacc(int(tid))*QFS(int(tid));
    float cs = -0.5f*search_d(int(tid))*QFS(int(tid));
    for (int r2 = int(tid); r2 < nefc; r2 += NV) { cw += efc_cost(efc_D(r2), Jaref(r2), efc_floss(r2)); cs += efc_cost(efc_D(r2), efc_force(r2), efc_floss(r2)); }
    )GLSL" + cone_c + R"GLSL(
    sh_red[int(tid)] = cw; sh_red[NV+int(tid)] = cs;
}
barrier();
float sw_ = 0.0f, ss_ = 0.0f;
for (int i = 0; i < NV; i++) { sw_ += sh_red[i]; ss_ += sh_red[NV+i]; }
barrier();
if (!(sw_ < ss_)) {  // 同値/NaNはqacc_smooth側
    qacc(int(tid)) = search_d(int(tid)); Ma(int(tid)) = QFS(int(tid));
    for (int r2 = int(tid); r2 < nefc; r2 += NV) Jaref(r2) = efc_force(r2);
}
barrier();
for (int r2 = int(tid); r2 < nefc; r2 += NV) EFC_REFRESH(r2);
barrier();
}
)GLSL";
        rep_all("WS_INIT", init);
        size_t b0 = body.find("WS_END\n");  // 従来の0始点初期化(コメント行からWS_ENDまで)を除く
        size_t e0 = body.find("// qacc=0から始めるので");
        if(b0 == std::string::npos || e0 == std::string::npos || e0 > b0) throw std::logic_error("mjmlx solver: warmstart用の置換位置が見つからない");
        body.erase(e0, b0 + 7 - e0);
      } else {
        rep_all("WS_INIT\n", "");
        rep_all("WS_END\n", "");
      }
    }
    // cfrc_wrench: 接触ごとの法線力ではなく、ワールド座標の接触力(法線+摩擦)とトルク(ねじり/転がり)[F(3),T(3)]を書く。cfrc_ext(MuJoCo mj_rnePostConstraint)用で、無効なら従来のGLSLのまま。
    if(cfrc_wrench) {
      if(elliptic) throw std::logic_error("mjmlx: cfrc_wrench(接触wrench)は楕円錐に未対応(cone=pyramidalを使うこと)");
      auto sub = [&](const std::string& from, const std::string& to) {
        size_t q = body.find(from);
        if(q == std::string::npos) throw std::logic_error("mjmlx: cfrc_wrench置換元が見つからない");
        body.replace(q, from.size(), to);
      };
      sub("if (tid == 0u) for (int ci = 0; ci < MAX_CON; ci++) contact_fn_out[bid * uint(MAX_CON) + uint(ci)] = 0.0f;",
          "if (tid == 0u) for (int ci = 0; ci < int(contact_count_in[bid]) && ci < MAX_CON; ci++) for (int k = 0; k < 6; k++) contact_fn_out[(bid * uint(MAX_CON) + uint(ci)) * 6u + uint(k)] = 0.0f;");
      sub(R"GLSL(        float fn = 0.0f;
        if (ci < tg_ncp) ELL_FN
        contact_fn_out[bid * uint(MAX_CON) + uint(ci)] = fn;)GLSL",
          R"GLSL(        vec3 wf = vec3(0.0), wt = vec3(0.0);
        if (ci < tg_ncp) {
            int r0 = tg_crow0[ci], nr = tg_crow0[ci+1] - r0;
            int cio = int(con_off) + ci * CON_STRIDE;
            vec3 nn = vec3(contact_data_in[cio+3], contact_data_in[cio+4], contact_data_in[cio+5]);
            int pp = int(contact_data_in[cio+7]) * 18;
            vec3 tt1;
            if (abs(nn.z) < 0.999f) tt1 = msl_cross(nn, vec3(0,0,1));
            else tt1 = msl_cross(nn, vec3(0,1,0));
            tt1 = msl_norm(tt1);
            vec3 tt2 = msl_cross(nn, tt1);
            float fn = 0.0f;
            for (int r2 = r0; r2 < r0 + nr; r2++) fn += efc_force(r2);
            wf = nn * fn;
            // ピラミッド錐: 方向tkの2行(+,-)の力差*mu。tk=0,1は接線並進、2はねじり(法線まわり)、3,4は転がり(接線1,2まわり)(mju_decodePyramid)。
            for (int tk = 0; 2*tk + 1 < nr; tk++) {
                float ft = (efc_force(r0 + 2*tk) - efc_force(r0 + 2*tk + 1)) * pair_props[pp+4+tk] * FSC;
                vec3 dir = (tk == 0 || tk == 3) ? tt1 : ((tk == 1 || tk == 4) ? tt2 : nn);
                if (tk < 2) wf += dir * ft; else wt += dir * ft;
            }
        }
        uint wo = (bid * uint(MAX_CON) + uint(ci)) * 6u;
        contact_fn_out[wo] = wf.x; contact_fn_out[wo+1u] = wf.y; contact_fn_out[wo+2u] = wf.z;
        contact_fn_out[wo+3u] = wt.x; contact_fn_out[wo+4u] = wt.y; contact_fn_out[wo+5u] = wt.z;)GLSL");
    }
    // tendonの拘束行があるモデルは早期打ち切り(break)を出さない。早期打ち切りがワークグループの一部のスレッドだけ抜けるとlavapipeで発散する(原因未特定、全反復を回せば厳密解と一致する)。tendonが無いモデルのGLSLは従来どおり。
    {
      const std::string tgb = "TG_BREAK";
      const std::string rep_with = (ntlim + ntfl + nteq > 0) ? std::string() : "if (tg_done != 0) break;";
      for(size_t q = body.find(tgb); q != std::string::npos; q = body.find(tgb, q)) body.replace(q, tgb.size(), rep_with);
    }
    // 早期returnで依存が切れると前段がコンパイラに消されるので、各点の状態を出力に書いてから終了する。
    auto rep = [&](const std::string& key, bool on, const std::string& chk) {
        size_t p = body.find(key);
        if (p != std::string::npos) body.replace(p, key.size(), on ? "{ float chk_ = " + chk + "; qfrc_constraint_out[qfc_off + int(tid)] = chk_; return; }" : std::string());
    };
    const std::string rows = "0.0f; for (int r2 = 0; r2 < nefc; r2++) chk_ += J(r2,int(tid))*(efc_D(r2)+efc_aref(r2)+efc_force(r2))";
    rep("SABL0", sabl == 5, "sh_H[0] + sh_J[int(tid)] + solver_scratch[s_off + int(tid)]");
    rep("SABL1", sabl == 1, rows);
    rep("SABL2", sabl == 2, "grad(int(tid))");
    rep("SABL3", sabl == 3, "search_d(int(tid))");
    rep("SABL4", sabl == 4, "tg_ba + search_d(int(tid))");
    {
      auto rep_all2 = [&](const std::string& key, const std::string& with) { for(size_t q = body.find(key); q != std::string::npos; q = body.find(key, q + with.size())) body.replace(q, key.size(), with); };
      std::string spb = sparse ? kSpBuildSparse : kSpBuild;
      { const std::string k = "MLOHI_SCAN"; const std::string w = (block_m && !use_shared) ? "mlo = m_d0; mhi = m_d1 - 1;" : "for (int j = 0; j < NV; j++) { if (QMV(int(tid)*NV + j) != 0.0f) { mlo = min(mlo, j); mhi = max(mhi, j); } }"; spb.replace(spb.find(k), k.size(), w); }
      rep_all2("RNNZ_OFF", std::to_string(S_RNNZ)); rep_all2("CNNZ_OFF", std::to_string(S_CNNZ));
      auto rs = [&](std::string& t, const std::string& k, const std::string& w) { for(size_t q = t.find(k); q != std::string::npos; q = t.find(k, q + w.size())) t.replace(q, k.size(), w); };
      rs(spb, "RNNZ_OFF", std::to_string(S_RNNZ)); rs(spb, "CNNZ_OFF", std::to_string(S_CNNZ));
      rep_all2("SP_BUILD\n", fast ? spb : "");
      rep_all2("MV_SEARCH", fast ? "{ float s = 0.0f; for (int j = mlo; j <= mhi; j++) s += QMT(j)*search_d(j); Mv_arr(int(tid)) = s; }"
                                 : "{ float s = 0.0f; for (int j = 0; j < NV; j++) s += QM(int(tid), j)*search_d(j); Mv_arr(int(tid)) = s; }");
    }
    {
      size_t b0 = body.find("LS_BEGIN\n"), e0 = body.find("LS_END\n");
      if(b0 != std::string::npos && e0 != std::string::npos) {
        if(use_shared || fast) {
          std::string ls = kLineSearchParallel;  // globalメモリ版はbarrier後にバッファの可視性も要る(BARB)
          for(size_t q = ls.find("barrier();"); q != std::string::npos; q = ls.find("barrier();", q + 7)) ls.replace(q, 10, "BARB();");
          if(fast) {  // Jvを疎な行リストで計算
            const std::string dense = "for (int j = 0; j < NV; j++) s += J(r2,j)*search_d(j); Jv_arr(r2) = s;";
            size_t q = ls.find(dense);
            if(q == std::string::npos) throw std::logic_error("mjmlx solver: fast直線探索の置換位置が見つからない");
            ls.replace(q, dense.size(), sparse ? "int rn = RNNZ(r2); for (int k = 0; k < rn; k++) { s += RVAL(r2,k)*search_d(int(RIDX(r2,k))); } Jv_arr(r2) = s;"
                                              : "int rn = RNNZ(r2); if (rn >= 0) { for (int k = 0; k < rn; k++) { int j = int(RIDX(r2,k)); s += J(r2,j)*search_d(j); } } else { for (int j = 0; j < NV; j++) s += J(r2,j)*search_d(j); } Jv_arr(r2) = s;");
          }
          body.replace(b0, e0 + 7 - b0, ls);
        }
        else { body.erase(e0, 7); body.erase(b0, 9); }
      }
    }
    {
      static const bool use_cg = getenv("MJMLX_SOLVER_CG") != nullptr;  // 従来のCG法に戻す(比較用)
      size_t b0 = body.find("CG_BEGIN\n"), e0 = body.find("CG_END\n");
      if(b0 != std::string::npos && e0 != std::string::npos) {
        if(use_shared && !use_cg) body.replace(b0, e0 + 7 - b0, kDirectSolve);
        else if(fast) {
          std::string cg = kCgFast;
          const std::string key = "PREC_CONE", w = elliptic ? "if (efc_floss(r_) < -1.5f) { int k0_ = (efc_floss(r_) > -2.5f) ? 0 : ((efc_floss(r_-1) > -2.5f) ? 1 : 2); w_ = CH(r_, k0_); }" : "";  // 楕円錐の行: Hessianの対角(法線行=floss -2はCH(r,0)、接線行は先頭行からの距離で1か2)
          cg.replace(cg.find(key), key.size(), w);
          auto cr = [&](const std::string& k, const std::string& v) { size_t q = cg.find(k); if(q == std::string::npos) throw std::logic_error("mjmlx solver: CGの置換位置が見つからない: " + k); cg.replace(q, k.size(), v); };
          if(sparse) {
            cr("float jr_ = JCOL_AT;", "float jr_; if (cn_ >= 0) jr_ = CVAL(int(tid),k_); else { JFIND(r_, int(tid), jr_); }");
            cr("CG_ROWDOT", "for (int k = 0; k < rn; k++) { s += RVAL(r2,k)*cg_p(int(RIDX(r2,k))); }");
            cr("CG_COLDOT", "if (cn >= 0) { for (int k = 0; k < cn; k++) { jt += CVAL(int(tid),k)*Jv_arr(int(CIDX(int(tid),k))); } }\n          else { for (int r2 = 0; r2 < nefc; r2++) { float jv_; JFIND(r2, int(tid), jv_); jt += jv_*Jv_arr(r2); } }");
          } else {
            cr("float jr_ = JCOL_AT;", "float jr_ = J(r_, int(tid));");
            cr("CG_ROWDOT", "if (rn >= 0) { for (int k = 0; k < rn; k++) { int j = int(RIDX(r2,k)); s += J(r2,j)*cg_p(j); } }\n            else { for (int j = 0; j < NV; j++) s += J(r2,j)*cg_p(j); }");
            cr("CG_COLDOT", "if (cn >= 0) { for (int k = 0; k < cn; k++) { int r2 = int(CIDX(int(tid),k)); jt += J(r2,int(tid))*Jv_arr(r2); } }\n          else { for (int r2 = 0; r2 < nefc; r2++) jt += J(r2,int(tid))*Jv_arr(r2); }");
          }
          body.replace(b0, e0 + 7 - b0, cg);
        }
        else { body.erase(e0, 7); body.erase(b0, 9); }
      }
    }
    // 共有メモリ版はデータがsharedにあり(barrier()がworkgroupメモリの可視性も保証する)、globalのメモリバリアは不要。memoryBarrierBufferは未完了のglobal load/storeを全部待つので高コスト。
    static const bool keep_mbb = getenv("MJMLX_KEEP_MBB") != nullptr;
    if(use_shared && !keep_mbb) {
      const std::string mbb = "memoryBarrierBuffer();";
      for(size_t q = body.find(mbb); q != std::string::npos; q = body.find(mbb, q)) body.erase(q, mbb.size());
    }
    {
      // 楕円錐の分岐点(コード生成時に決める)。ピラミッド錐のモデルは元のテキスト/空に置換するので生成GLSLは従来と同じ。
      struct Sub { const char* key; const char* pyr; const char* ell; };
      static const Sub subs[] = {
        {"ELL_JINIT", "for (int r2 = int(tid); r2 < nefc; r2 += NV) { Jaref(r2) = -efc_aref(r2); EFC_REFRESH(r2); }",
                      "for (int r2 = int(tid); r2 < nefc; r2 += NV) Jaref(r2) = -efc_aref(r2);\nbarrier(); memoryBarrierBuffer();\nfor (int r2 = int(tid); r2 < nefc; r2 += NV) EFC_REFRESH(r2);"},
        {"ELL_CGJV", "Jv_arr(r2) = efc_D(r2)*act(r2)*s;", "Jv_arr(r2) = (efc_floss(r2) < -1.5f) ? s : efc_D(r2)*act(r2)*s;"},
        {"ELL_CG2", "", "for (int ci2 = int(tid); ci2 < tg_ncp; ci2 += NV) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; vec3 hv_ = CONE_HV(r0_, CONE_V(r0_)); Jv_arr(r0_) = hv_.x; Jv_arr(r0_+1) = hv_.y; Jv_arr(r0_+2) = hv_.z; }\n        barrier(); memoryBarrierBuffer();"},
        {"ELL_S_QC", "", "for (int ci2 = 0; ci2 < tg_ncp; ci2++) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; vec3 v_ = CONE_V(r0_); qc += 0.5f*dot(v_, CONE_HV(r0_, v_)); }"},
        {"ELL_S_DD", "", "for (int ci2 = 0; ci2 < tg_ncp; ci2++) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; vec3 v_ = CONE_V(r0_); cone_fh(CONE_P3(r0_), CONE_X(r0_) + mid*v_, c_, f_, H_); dd -= dot(f_, v_); }"},
        {"ELL_S_C0", "", "for (int ci2 = 0; ci2 < tg_ncp; ci2++) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; cone_fh(CONE_P3(r0_), CONE_X(r0_), c_, f_, H_); cc2 += c_; }"},
        {"ELL_S_CA", "", "for (int ci2 = 0; ci2 < tg_ncp; ci2++) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; cone_fh(CONE_P3(r0_), CONE_X(r0_) + a*CONE_V(r0_), c_, f_, H_); tc2 += c_; }"},
        {"ELL_P_BAR", "", "BARB();"},
        {"ELL_P_QC", "", "for (int ci2 = int(tid); ci2 < tg_ncp; ci2 += NV) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; vec3 v_ = CONE_V(r0_); qc_p += 0.5f*dot(v_, CONE_HV(r0_, v_)); }"},
        {"ELL_P_DD", "", "for (int ci2 = int(tid); ci2 < tg_ncp; ci2 += NV) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; vec3 v_ = CONE_V(r0_); cone_fh(CONE_P3(r0_), CONE_X(r0_) + mid*v_, c_, f_, H_); dd_p -= dot(f_, v_); }"},
        {"ELL_P_C", "", "for (int ci2 = int(tid); ci2 < tg_ncp; ci2 += NV) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue; float c_; vec3 f_; mat3 H_; vec3 x_ = CONE_X(r0_), v_ = CONE_V(r0_); vec3 p_ = CONE_P3(r0_);\n"
                           "            cone_fh(p_, x_, c_, f_, H_); cc_p += c_; cone_fh(p_, x_ + als[0]*v_, c_, f_, H_); tc_p0 += c_; cone_fh(p_, x_ + als[1]*v_, c_, f_, H_); tc_p1 += c_; cone_fh(p_, x_ + als[2]*v_, c_, f_, H_); tc_p2 += c_;\n"
                           "            cone_fh(p_, x_ + als[3]*v_, c_, f_, H_); tc_p3 += c_; cone_fh(p_, x_ + als[4]*v_, c_, f_, H_); tc_p4 += c_; }"},
        {"ELL_P_UPD", "for (int r2 = int(tid); r2 < nefc; r2 += NV) { Jaref(r2) += ba_local*Jv_arr(r2); EFC_REFRESH(r2); }",
                      "for (int r2 = int(tid); r2 < nefc; r2 += NV) Jaref(r2) += ba_local*Jv_arr(r2);\n    BARB();\n    for (int r2 = int(tid); r2 < nefc; r2 += NV) EFC_REFRESH(r2);"},
        {"ELL_HB", "", "for (int ci2 = 0; ci2 < tg_ncp; ci2++) { int r0_ = tg_crow0[ci2]; if (tg_crow0[ci2+1] - r0_ != 3) continue;\n"
                       "            vec3 jt_ = vec3(J(r0_, int(tid)), J(r0_+1, int(tid)), J(r0_+2, int(tid)));\n"
                       "            vec3 w_ = vec3(dot(jt_, vec3(CH(r0_,0), CH(r0_+1,0), CH(r0_+2,0))), dot(jt_, vec3(CH(r0_,1), CH(r0_+1,1), CH(r0_+2,1))), dot(jt_, vec3(CH(r0_,2), CH(r0_+1,2), CH(r0_+2,2))));\n"
                       "            for (int d = 0; d < NH; d++) ah[d] += w_.x*J(r0_, cj[d]) + w_.y*J(r0_+1, cj[d]) + w_.z*J(r0_+2, cj[d]);\n        }"},
        {"ELL_FN", "for (int r2 = tg_crow0[ci]; r2 < tg_crow0[ci+1]; r2++) fn += efc_force(r2);", "{ if (tg_crow0[ci+1] > tg_crow0[ci]) fn = efc_force(tg_crow0[ci]); }"},
        {"ELL_NROW", "((USE_PYR && cd_ >= 3) ? 4 : 1)", "((cd_ >= 3 && pair_props[pp_+4]*FSC > 1e-5f) ? 3 : 1)"},
      };
      for(const Sub& sb : subs) {
        const std::string key = sb.key, val = elliptic ? sb.ell : sb.pyr;
        size_t q = body.find(key);
        if(q == std::string::npos) { if(std::string(sb.key) == "ELL_CG2" || std::string(sb.key) == "ELL_CGJV") continue; }
        for(; q != std::string::npos; q = body.find(key, q + val.size())) body.replace(q, key.size(), val);
      }
    }
    ss.str(body);
  }
  std::vector<std::string> in_names = {"qM_in", "qfrc_smooth_in", "cdof_in", "subtree_com_in", "qvel_in", "contact_data_in", "contact_count_in", "pair_props", "body_dof_masks_buf", "body_rootid_buf", "qpos_in", "lim_tab", "fric_tab", "eq_tab"};
  if(ntlim + ntfl + nteq > 0) { in_names.push_back("ten_in"); in_names.push_back("tlim_tab"); in_names.push_back("tfric_tab"); }
  if(!cw.empty()) { in_names.push_back("cw_tab"); in_names.push_back("bxpos_in"); in_names.push_back("bxmat_in"); in_names.push_back("bxquat_in"); }
  if(eq_toggle) in_names.push_back("eq_act_in");
  if(rand & DR_BASE) in_names.push_back("fric_scale");
  if(rand & DR_CONTACT) in_names.push_back("con_sr");
  if(rand & DR_JOINT_LIMIT) in_names.push_back("jl_sr");
  if(rand & DR_INVWEIGHT) { in_names.push_back("body_iw"); in_names.push_back("mass_scale"); }
  if(warmstart) in_names.push_back("qacc_prev_in");
  if(block_m) in_names.push_back("mtab");
  if(sparse) in_names.push_back("pair_dofs");
  if(flex_nrigid >= 0) in_names.push_back("fcon_in");
  if(flex_edge_rows > 0) in_names.push_back("fe_tab");
  return mkx::fast::compute_kernel("mjmlx_solver", in_names, {"qfrc_constraint_out", "solver_scratch", "contact_fn_out", "qacc_out", "overflow_out"}, ss.str(), header);
}


// 接触ごとの法線力(solver出力contact_fn)をbodyごとの外力cfrc_ext[B,nb,6]=[torque(3),force(3)]に集約する。接触法線はgeom1->geom2向きなので、body2に+n*Fn、body1に-n*Fnを加える。トルクは0(環境側は力のノルムしか使わない)。
inline mkx::fast::Kernel<> make_cfrc_ext_kernel(int nb, int contact_stride, int max_contacts_per_env) {
  std::ostringstream ss;
  ss << "uint bid = gl_GlobalInvocationID.x;\n"
     << "const int NB = " << nb << ";\n"
     << "const int CON_STRIDE = " << contact_stride << ";\n"
     << "const int MAX_CON = " << max_contacts_per_env << ";\n"
     << R"GLSL(
uint out_off = bid * uint(NB) * 6u;
for (int i = 0; i < NB * 6; i++) cfrc_out[out_off + uint(i)] = 0.0f;
int ncon = int(contact_count_in[bid]);
for (int ci = 0; ci < ncon; ci++) {
    uint ci_off = bid * uint(MAX_CON) * uint(CON_STRIDE) + uint(ci * CON_STRIDE);
    vec3 n = vec3(contact_data_in[ci_off+3], contact_data_in[ci_off+4], contact_data_in[ci_off+5]);
    int pp = int(contact_data_in[ci_off+7]) * 18;
    int b1 = int(pair_props[pp+0]), b2 = int(pair_props[pp+1]);
    vec3 f = n * contact_fn_in[bid * uint(MAX_CON) + uint(ci)];
    for (int k = 0; k < 3; k++) {
        cfrc_out[out_off + uint(b2 * 6 + 3 + k)] += f[k];
        cfrc_out[out_off + uint(b1 * 6 + 3 + k)] -= f[k];
    }
}
)GLSL";
  return mkx::fast::compute_kernel("mjmlx_cfrc_ext", {"contact_data_in", "contact_count_in", "contact_fn_in", "pair_props"}, {"cfrc_out"}, ss.str(), "");
}

// cfrc_wrench版: solverが書いたワールド座標の接触力F・トルクT(接触点まわり)を、MuJoCo mj_rnePostConstraintと同じく各bodyの subtree_com[rootid] まわりの[torque(3),force(3)]に集約する(body1は負、body2は正、world(body 0)は除く)。
inline mkx::fast::Kernel<> make_cfrc_ext_wrench_kernel(int nb, int contact_stride, int max_contacts_per_env) {
  std::ostringstream ss;
  ss << "uint bid = gl_GlobalInvocationID.x;\n"
     << "const int NB = " << nb << ";\n"
     << "const int CON_STRIDE = " << contact_stride << ";\n"
     << "const int MAX_CON = " << max_contacts_per_env << ";\n"
     << R"GLSL(
uint out_off = bid * uint(NB) * 6u;
for (int i = 0; i < NB * 6; i++) cfrc_out[out_off + uint(i)] = 0.0f;
int ncon = int(contact_count_in[bid]);
for (int ci = 0; ci < ncon; ci++) {
    uint ci_off = bid * uint(MAX_CON) * uint(CON_STRIDE) + uint(ci * CON_STRIDE);
    vec3 pos = vec3(contact_data_in[ci_off+0], contact_data_in[ci_off+1], contact_data_in[ci_off+2]);
    int pp = int(contact_data_in[ci_off+7]) * 18;
    uint wo = (bid * uint(MAX_CON) + uint(ci)) * 6u;
    vec3 f = vec3(contact_wrench_in[wo], contact_wrench_in[wo+1u], contact_wrench_in[wo+2u]);
    vec3 t = vec3(contact_wrench_in[wo+3u], contact_wrench_in[wo+4u], contact_wrench_in[wo+5u]);
    for (int side = 0; side < 2; side++) {
        int b = int(pair_props[pp + side]);
        if (b == 0) continue;
        int rid = int(body_rootid_buf[b]);
        vec3 com = vec3(subtree_com_in[bid * uint(NB) * 3u + uint(rid * 3)], subtree_com_in[bid * uint(NB) * 3u + uint(rid * 3 + 1)], subtree_com_in[bid * uint(NB) * 3u + uint(rid * 3 + 2)]);
        vec3 tq = t + cross(pos - com, f);
        float sg = (side == 0) ? -1.0f : 1.0f;
        for (int k = 0; k < 3; k++) {
            cfrc_out[out_off + uint(b * 6 + k)] += sg * tq[k];
            cfrc_out[out_off + uint(b * 6 + 3 + k)] += sg * f[k];
        }
    }
}
)GLSL";
  return mkx::fast::compute_kernel("mjmlx_cfrc_ext_wrench", {"contact_data_in", "contact_count_in", "contact_wrench_in", "pair_props", "subtree_com_in", "body_rootid_buf"}, {"cfrc_out"}, ss.str(), "");
}

} // namespace mjmlx::mkx_kernels
