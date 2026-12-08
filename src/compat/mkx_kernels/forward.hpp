#pragma once
// Vendored from 20niship/mlx-cross-platform tests/mujoco/forward.hpp at commit 3202339e12231f3a68f9ee67e0b6085a33c52286.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include <mkx/ops/fast_kernel.hpp>

#include "rand_flags.hpp"
#include "fluid.hpp"
#include "tendon.hpp"
#include "site_trn.hpp"

// MuJoCo-MLX-Cpp
// make_forward_source(CRB法での質量行列組み立て+RNEでのqfrc_bias算出)の逐語GLSL移植。mkxにはMuJoCoのModel型が無いため、元コードがポインタで直接読んでいたモデル定数はホスト配列を引数で渡す設計にした。act_bias1/act_bias2は元のMSLでも本体未参照の死んだ定数のため省略、初期化子リスト`{a,b,c}`はGLSL非対応のため`TYPE[](a,b,c)`構文に置換した。

namespace mjmlx::mkx_kernels {

namespace detail_forward {

inline std::string int_array_literal(const std::vector<int>& v) {
  std::ostringstream ss;
  ss << "int[](";
  for(size_t i = 0; i < v.size(); i++) ss << v[i] << (i + 1 < v.size() ? "," : "");
  ss << ")";
  return ss.str();
}

// GLSLの浮動小数点リテラルは小数点が必須("0f"は不正、"0.0f"が必要)なため整形する。
inline std::string fmt_float(float x) {
  std::ostringstream ss;
  ss << x;
  std::string s = ss.str();
  if(s.find('.') == std::string::npos && s.find('e') == std::string::npos) s += ".0";
  return s;
}

inline std::string float_array_literal(const std::vector<float>& v) {
  std::ostringstream ss;
  ss << "float[](";
  for(size_t i = 0; i < v.size(); i++) ss << fmt_float(v[i]) << "f" << (i + 1 < v.size() ? "," : "");
  ss << ")";
  return ss.str();
}

} // namespace detail_forward

// actuatorのctrlrange/forcerangeクランプ。いずれもモデル読込後に不変なので、カーネル生成時に#defineで有無を切り替える(リミット無しなら追加コスト0)。
// 配列は全actuator分で、非limitedは+-1e30(分岐なしでクランプが恒等になる)。
// MUSCLE gain/bias(mju_muscleGain/mju_muscleBias)用の不変値。force<0のscale解決・L0等はホストで定数化する。
struct MuscleAct {
  int ai = 0, ten = -1, qa = 0, da = 0;  // ten>=0: tendon伝達(長さ/速度をS_TENから)、ten<0: JOINT伝達
  float gear = 1.0f;
  bool gain = false, bias = false;
  float range[2] = {0, 0}, lengthrange[2] = {0, 0}, acc0 = 1.0f;
  float force = -1.0f, scale = 200.0f, lmin = 0.5f, lmax = 1.6f, vmax = 1.5f, fpmax = 1.3f, fvmax = 1.2f;
};

struct ActLimits {
  bool ctrl = false, force = false;
  std::vector<MuscleAct> muscle;
  std::vector<float> ctrl_lo, ctrl_hi, force_lo, force_hi;
  // 関節のactuatorfrcrange: (dof, lo, hi)。関節に作用するactuator力の合計(qfrc_actuator)をクランプする。無ければ空でコードは出ない。
  struct DofFrc { int dof; float lo, hi; };
  std::vector<DofFrc> dof_frc;
  std::vector<SiteAct> site;  // SITE/SLIDERCRANK transmission(無ければ空)
};

inline mkx::fast::Kernel<> make_forward_kernel(int nb, int nv, int nq, int nu, int njnt, float dt, std::array<float, 3> gravity, const std::vector<int>& body_parentid, const std::vector<int>& body_rootid, const std::vector<float>& body_mass, const std::vector<float>& body_inertia,
                                             const std::vector<int>& dof_bodyid, const std::vector<int>& dof_parentid, const std::vector<float>& dof_damping, const std::vector<float>& dof_armature, const std::vector<float>& dof_stiffness, const std::vector<int>& dof_qposadr,
                                             const std::vector<float>& qpos_spring, const std::vector<float>& act_gain0, const std::vector<float>& act_bias0, const std::vector<int>& dof_jtype, const std::vector<int>& dof_rotaxis, const std::vector<int>& dof_jid,
                                             const std::vector<std::vector<int>>& body_dofs, int jnt_dofadr0,
                                             const std::vector<float>& act_gain1, const std::vector<float>& act_gain2, const std::vector<float>& act_bias1, const std::vector<float>& act_bias2,
                                             const std::vector<float>& act_gear, const std::vector<int>& act_qposadr, const std::vector<int>& act_dofadr, const std::vector<float>& body_gravcomp, const TendonHost* th = nullptr, int rand = 0, const std::vector<int>& free_dofs = {}, const ActLimits* lim = nullptr, const FluidHost* fluid = nullptr) {
  using namespace detail_forward;
  const bool has_ten = th && th->nten > 0;
  const bool r_base = rand & DR_BASE, r_damp = rand & DR_DAMPING, r_arm = rand & DR_ARMATURE, r_stiff = rand & DR_STIFFNESS, r_grav = rand & DR_GRAVITY;

  int off_crb          = 0;
  int off_cdof         = nb * 10;
  int off_cdof_dot     = off_cdof + nv * 6;
  int off_cacc         = off_cdof_dot + nv * 6;
  int off_cfrc         = off_cacc + nb * 6;
  int off_subpos       = off_cfrc + nb * 6;
  int off_submass      = off_subpos + nb * 3;
  int off_qfrc_bias    = off_submass + nb;
  int off_qfrc_passive = off_qfrc_bias + nv;
  int off_ten          = off_qfrc_passive + nv;
  int scratch_per_env  = off_ten + (has_ten ? tendon_scratch_floats(th->nten, nv) : 0);

  std::ostringstream ss;

  ss << "uint bid = gl_GlobalInvocationID.x;\n"
     << "const int NB = " << nb << ";\n"
     << "const int NV = " << nv << ";\n"
     << "const int NQ = " << nq << ";\n"
     << "const int NU = " << nu << ";\n"
     << "const int NJNT = " << njnt << ";\n"
     << "const int SCRATCH_SZ = " << scratch_per_env << ";\n\n";

  ss << "uint xip_off = bid * NB * 3;\n"
     << "uint xim_off = bid * NB * 9;\n"
     << "uint xa_off  = bid * NJNT * 3;\n"
     << "uint xax_off = bid * NJNT * 3;\n"
     << "uint xm_off  = bid * NB * 9;\n"
     << "uint q_off   = bid * NQ;\n"
     << "uint v_off   = bid * NV;\n"
     << "uint u_off   = bid * NU;\n"
     << "uint qM_off  = bid * NV * NV;\n"
     << "uint qfs_off = bid * NV;\n"
     << "uint sc_off  = bid * NB * 3;\n"
     << "uint ci_off  = bid * NB * 10;\n"
     << "uint cv_off  = bid * NB * 6;\n"
     << "uint qa_off  = bid * NV;\n"
     << "uint s_off   = bid * SCRATCH_SZ;\n"
     << "uint NBATCH = gl_NumWorkGroups.x * gl_WorkGroupSize.x;\n"
     << "#define SCR_IDX(x) (uint(x) * NBATCH + bid)  /* SoA配置: 隣接スレッド(env)が連続アドレスを触りコアレスする */\n\n";

  ss << "const int S_CRB = " << off_crb << ";\n"
     << "const int S_CDOF = " << off_cdof << ";\n"
     << "const int S_CDOFD = " << off_cdof_dot << ";\n"
     << "const int S_CACC = " << off_cacc << ";\n"
     << "const int S_CFRC = " << off_cfrc << ";\n"
     << "const int S_SUBP = " << off_subpos << ";\n"
     << "const int S_SUBM = " << off_submass << ";\n"
     << "const int S_BIAS = " << off_qfrc_bias << ";\n"
     << "const int S_PASS = " << off_qfrc_passive << ";\n\n";
  if(has_ten) ss << "const int S_TEN = " << off_ten << ";\n\n";

  ss << "const int body_par[" << nb << "] = " << int_array_literal(body_parentid) << ";\n";
  ss << "const int body_root[" << nb << "] = " << int_array_literal(body_rootid) << ";\n";
  // env別ランダム化(rand=true): mass_scale[b*NBATCH+env], com_delta[(b*3+k)*NBATCH+env](body座標系のCOM位置のずれ), gain_scale[a*NBATCH+env]。falseなら恒等(1.0f/素のxipos)でバッファは増えない。
  if(r_base) ss << "#define MSC(b) (mass_scale[uint(b)*NBATCH+bid])\n"
              << "#define GSC(a) (gain_scale[uint(a)*NBATCH+bid])\n"
              << "#define XIP(b,k) (xipos[uint((b)*3+(k))*NBATCH+bid] + xmat[uint((b)*9+(k)*3+0)*NBATCH+bid]*com_delta[uint((b)*3+0)*NBATCH+bid]"
                 " + xmat[uint((b)*9+(k)*3+1)*NBATCH+bid]*com_delta[uint((b)*3+1)*NBATCH+bid] + xmat[uint((b)*9+(k)*3+2)*NBATCH+bid]*com_delta[uint((b)*3+2)*NBATCH+bid])\n";
  else ss << "#define MSC(b) 1.0f\n#define GSC(a) 1.0f\n#define XIP(b,k) xipos[uint((b)*3+(k))*NBATCH+bid]\n";
  // dofごとのスケール(SoA: d*NBATCH+env)と重力(SoA: k*NBATCH+env)。無効な項目は恒等のマクロで、バッファは読まない。
  ss << (r_damp ? "#define DSC(d) * (dof_damp_scale[uint(d)*NBATCH+bid])\n" : "#define DSC(d)\n")
     << (r_arm ? "#define ASC(d) * (dof_arm_scale[uint(d)*NBATCH+bid])\n" : "#define ASC(d)\n")
     << (r_stiff ? "#define KSC(d) * (dof_stiff_scale[uint(d)*NBATCH+bid])\n" : "#define KSC(d)\n");
  if(r_grav) ss << "#define GRV(k) (gravity_v[uint(k)*NBATCH+bid])\n";
  ss << "const float body_mass[" << nb << "] = " << float_array_literal(body_mass) << ";\n";
  ss << "const float body_inert[" << nb * 3 << "] = " << float_array_literal(body_inertia) << ";\n";
  ss << "const int dof_bodyid[" << nv << "] = " << int_array_literal(dof_bodyid) << ";\n";
  ss << "const int dof_par[" << nv << "] = " << int_array_literal(dof_parentid) << ";\n";
  ss << "const float dof_damp[" << nv << "] = " << float_array_literal(dof_damping) << ";\n";
  ss << "const float dof_arm[" << nv << "] = " << float_array_literal(dof_armature) << ";\n";
  ss << "const float dof_stiff[" << nv << "] = " << float_array_literal(dof_stiffness) << ";\n";
  ss << "const int dof_qa[" << nv << "] = " << int_array_literal(dof_qposadr) << ";\n";
  ss << "const float qpos_spr[" << nq << "] = " << float_array_literal(qpos_spring) << ";\n";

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
    if(has_ten && th->has_tendon_actuator) ss << "const int act_ten[" << nu << "] = " << int_array_literal(th->act_tendon) << ";\n";
  }

  ss << "const int dof_jtype[" << nv << "] = " << int_array_literal(dof_jtype) << ";\n";
  ss << "const int dof_rotaxis[" << nv << "] = " << int_array_literal(dof_rotaxis) << ";\n";
  ss << "const int dof_jid[" << nv << "] = " << int_array_literal(dof_jid) << ";\n\n";

  // ═══ Phase A: subtree COM, cinert, cdof ═══
  ss << "// Phase A: subtree COM, cinert, cdof\n";

  ss << "for (int b = 0; b < NB; b++) {\n"
     << "  float m = body_mass[b]*MSC(b);\n"
     << "  scratch[SCR_IDX(S_SUBM + b)] = m;\n"
     << "  for (int k = 0; k < 3; k++)\n"
     << "    scratch[SCR_IDX(S_SUBP + b*3+k)] = XIP(b,k) * m;\n"
     << "}\n";

  ss << "for (int b = NB-1; b >= 1; b--) {\n"
     << "  int p = body_par[b];\n"
     << "  scratch[SCR_IDX(S_SUBM + p)] += scratch[SCR_IDX(S_SUBM + b)];\n"
     << "  for (int k = 0; k < 3; k++)\n"
     << "    scratch[SCR_IDX(S_SUBP + p*3+k)] += scratch[SCR_IDX(S_SUBP + b*3+k)];\n"
     << "}\n";

  ss << "for (int b = 0; b < NB; b++) {\n"
     << "  float sm = max(scratch[SCR_IDX(S_SUBM + b)], 1e-8f);\n"
     << "  for (int k = 0; k < 3; k++)\n"
     << "    subtree_com_out[uint(b*3+k)*NBATCH+bid] = scratch[SCR_IDX(S_SUBP + b*3+k)] / sm;\n"
     << "}\n\n";

  ss << "for (int b = 0; b < NB; b++) {\n"
     << "  float m = body_mass[b]*MSC(b);\n"
     << "  int rid = body_root[b];\n"
     << "  float off[3];\n"
     << "  for (int k = 0; k < 3; k++)\n"
     << "    off[k] = XIP(b,k) - subtree_com_out[uint(rid*3+k)*NBATCH+bid];\n"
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

  ss << "for (int di = 0; di < NV; di++) {\n"
     << "  int bdi = dof_bodyid[di];\n"
     << "  int jt = dof_jtype[di];\n"
     << "  int ji = dof_jid[di];\n"
     << "  int ra = dof_rotaxis[di];\n"
     << "  int rid = body_root[bdi];\n"
     << "  float rc[3]; for (int k=0;k<3;k++) rc[k] = subtree_com_out[uint(rid*3+k)*NBATCH+bid];\n"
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
     << "  for (int k=0;k<6;k++) scratch[SCR_IDX(S_CDOF + di*6+k)] = c6[k];\n"
     << "}\n\n";

  if(has_ten) emit_tendon_phase(ss, *th, nv, body_parentid, body_dofs);

  // ═══ Phase B: CRB → mass matrix ═══
  ss << "// Phase B: CRB + mass matrix\n";

  ss << "for (int b=0;b<NB;b++) for (int k=0;k<10;k++)\n"
     << "  scratch[SCR_IDX(S_CRB + b*10+k)] = cinert_out[uint(b*10+k)*NBATCH+bid];\n";

  ss << "for (int k=0;k<10;k++) scratch[SCR_IDX(S_CRB + k)] = 0.0f;\n";

  ss << "for (int b=NB-1;b>=1;b--) {\n"
     << "  int p = body_par[b];\n"
     << "  for (int k=0;k<10;k++) scratch[SCR_IDX(S_CRB + p*10+k)] += scratch[SCR_IDX(S_CRB + b*10+k)];\n"
     << "}\n\n";

  ss << "for (int i=0;i<NV*NV;i++) qM_out[uint(i)*NBATCH+bid] = 0.0f;\n";

  ss << "for (int i=0;i<NV;i++) {\n"
     << "  int bi = dof_bodyid[i];\n"
     << "  float I00=scratch[SCR_IDX(S_CRB+bi*10)], I11=scratch[SCR_IDX(S_CRB+bi*10+1)], I22=scratch[SCR_IDX(S_CRB+bi*10+2)];\n"
     << "  float I01=scratch[SCR_IDX(S_CRB+bi*10+3)], I02=scratch[SCR_IDX(S_CRB+bi*10+4)], I12=scratch[SCR_IDX(S_CRB+bi*10+5)];\n"
     << "  float px=scratch[SCR_IDX(S_CRB+bi*10+6)], py=scratch[SCR_IDX(S_CRB+bi*10+7)], pz=scratch[SCR_IDX(S_CRB+bi*10+8)];\n"
     << "  float mass=scratch[SCR_IDX(S_CRB+bi*10+9)];\n"
     << "  float w0=scratch[SCR_IDX(S_CDOF+i*6)], w1=scratch[SCR_IDX(S_CDOF+i*6+1)], w2=scratch[SCR_IDX(S_CDOF+i*6+2)];\n"
     << "  float l0=scratch[SCR_IDX(S_CDOF+i*6+3)], l1=scratch[SCR_IDX(S_CDOF+i*6+4)], l2=scratch[SCR_IDX(S_CDOF+i*6+5)];\n"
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
     << "      dot += ck * scratch[SCR_IDX(S_CDOF+j*6+k)];\n"
     << "    }\n"
     << "    qM_out[uint(i*NV+j)*NBATCH+bid] = dot;\n"
     << "    qM_out[uint(j*NV+i)*NBATCH+bid] = dot;\n"
     << "    j = dof_par[j];\n"
     << "  }\n"
     << "}\n";

  ss << "for (int i=0;i<NV;i++) qM_out[uint(i*NV+i)*NBATCH+bid] += dof_arm[i] ASC(i);\n\n";

  // ═══ Phase C: COM velocity ═══
  ss << "// Phase C: COM velocity\n";

  ss << "for (int b=0;b<NB;b++) for (int k=0;k<6;k++) { cvel_out[uint(b*6+k)*NBATCH+bid]=0.0f; scratch[SCR_IDX(S_CDOFD+k)]=0.0f; }\n"
     << "for (int di=0;di<NV;di++) for (int k=0;k<6;k++) scratch[SCR_IDX(S_CDOFD+di*6+k)]=0.0f;\n";

  for(int b = 1; b < nb; b++) {
    int pid = body_parentid[static_cast<size_t>(b)];
    ss << "{\n"
       << "  float cv[6]; for (int k=0;k<6;k++) cv[k] = cvel_out[uint(" << pid << "*6+k)*NBATCH+bid];\n";

    // cdof_dot = crossMotion(cvel, cdof)。MuJoCo(mj_comVel)は、hinge/slideは1自由度ずつ逐次に、
    // free(並進3dofは cdof_dot=0 で先に速度に加算、回転3dofは並進加算後の同じcvelでまとめて計算)とballは3自由度を同じcvelで計算してから速度に加算する。
    // 回転3dofを逐次の速度で計算すると、Σ_{i<j} ω_i ω_j (a_i×a_j) の項が余分に入りジャイロ項が約3倍ずれる。
    const auto& dofs_b = body_dofs[static_cast<size_t>(b)];
    auto emit_cdofd = [&](int di) {
      ss << "  {\n"
         << "    float ua[3] = float[](cv[0],cv[1],cv[2]);\n"
         << "    float ul[3] = float[](cv[3],cv[4],cv[5]);\n"
         << "    float va[3],vl[3]; for (int k=0;k<3;k++) { va[k]=scratch[SCR_IDX(S_CDOF+" << di << "*6+k)]; vl[k]=scratch[SCR_IDX(S_CDOF+" << di << "*6+3+k)]; }\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+0)]=ua[1]*va[2]-ua[2]*va[1];\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+1)]=ua[2]*va[0]-ua[0]*va[2];\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+2)]=ua[0]*va[1]-ua[1]*va[0];\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+3)]=ul[1]*va[2]-ul[2]*va[1]+ua[1]*vl[2]-ua[2]*vl[1];\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+4)]=ul[2]*va[0]-ul[0]*va[2]+ua[2]*vl[0]-ua[0]*vl[2];\n"
         << "    scratch[SCR_IDX(S_CDOFD+" << di << "*6+5)]=ul[0]*va[1]-ul[1]*va[0]+ua[0]*vl[1]-ua[1]*vl[0];\n"
         << "  }\n";
    };
    auto emit_add_vel = [&](int di) {
      ss << "  { float qv = qvel[v_off+" << di << "]; for (int k=0;k<6;k++) cv[k] += scratch[SCR_IDX(S_CDOF+" << di << "*6+k)] * qv; }\n";
    };
    for(size_t k = 0; k < dofs_b.size();) {
      int jt0 = dof_jtype[static_cast<size_t>(dofs_b[k])];
      if(jt0 == 0 && k + 6 <= dofs_b.size()) {  // free: 並進3(cdof_dot=0) + 回転3(同じcvelでまとめて)
        for(size_t t = 0; t < 3; t++) emit_add_vel(dofs_b[k + t]);
        for(size_t t = 3; t < 6; t++) emit_cdofd(dofs_b[k + t]);
        for(size_t t = 3; t < 6; t++) emit_add_vel(dofs_b[k + t]);
        k += 6;
      } else if(jt0 == 1 && k + 3 <= dofs_b.size()) {  // ball: 回転3を同じcvelでまとめて
        for(size_t t = 0; t < 3; t++) emit_cdofd(dofs_b[k + t]);
        for(size_t t = 0; t < 3; t++) emit_add_vel(dofs_b[k + t]);
        k += 3;
      } else {  // hinge/slide: 1自由度ずつ
        emit_cdofd(dofs_b[k]);
        emit_add_vel(dofs_b[k]);
        k += 1;
      }
    }

    ss << "  for (int k=0;k<6;k++) cvel_out[uint(" << b << "*6+k)*NBATCH+bid] = cv[k];\n"
       << "}\n";
  }
  ss << "\n";

  // ═══ Phase D: RNE (Newton-Euler) ═══
  ss << "// Phase D: RNE\n";

  ss << "for (int b=0;b<NB;b++) for (int k=0;k<6;k++) scratch[SCR_IDX(S_CACC+b*6+k)]=0.0f;\n"
     << "scratch[SCR_IDX(S_CACC+3)] = " << (r_grav ? std::string("-GRV(0)") : fmt_float(-gravity[0]) + "f") << ";\n"
     << "scratch[SCR_IDX(S_CACC+4)] = " << (r_grav ? std::string("-GRV(1)") : fmt_float(-gravity[1]) + "f") << ";\n"
     << "scratch[SCR_IDX(S_CACC+5)] = " << (r_grav ? std::string("-GRV(2)") : fmt_float(-gravity[2]) + "f") << ";\n";

  for(int b = 1; b < nb; b++) {
    int pid = body_parentid[static_cast<size_t>(b)];
    ss << "{\n"
       << "  float ac[6]; for (int k=0;k<6;k++) ac[k] = scratch[SCR_IDX(S_CACC+" << pid << "*6+k)];\n";
    for(int di : body_dofs[static_cast<size_t>(b)]) {
      ss << "  { float qv=qvel[v_off+" << di << "]; for (int k=0;k<6;k++) ac[k]+=scratch[SCR_IDX(S_CDOFD+" << di << "*6+k)]*qv; }\n";
    }
    ss << "  for (int k=0;k<6;k++) scratch[SCR_IDX(S_CACC+" << b << "*6+k)]=ac[k];\n"
       << "}\n";
  }

  ss << "for (int b=0;b<NB;b++) {\n"
     << "  float I00=cinert_out[uint(b*10)*NBATCH+bid], I11=cinert_out[uint(b*10+1)*NBATCH+bid], I22=cinert_out[uint(b*10+2)*NBATCH+bid];\n"
     << "  float I01=cinert_out[uint(b*10+3)*NBATCH+bid], I02=cinert_out[uint(b*10+4)*NBATCH+bid], I12=cinert_out[uint(b*10+5)*NBATCH+bid];\n"
     << "  float px=cinert_out[uint(b*10+6)*NBATCH+bid], py=cinert_out[uint(b*10+7)*NBATCH+bid], pz=cinert_out[uint(b*10+8)*NBATCH+bid], mass=cinert_out[uint(b*10+9)*NBATCH+bid];\n"
     << "  float aw0=scratch[SCR_IDX(S_CACC+b*6)], aw1=scratch[SCR_IDX(S_CACC+b*6+1)], aw2=scratch[SCR_IDX(S_CACC+b*6+2)];\n"
     << "  float al0=scratch[SCR_IDX(S_CACC+b*6+3)], al1=scratch[SCR_IDX(S_CACC+b*6+4)], al2=scratch[SCR_IDX(S_CACC+b*6+5)];\n"
     << "  float Ia0=I00*aw0+I01*aw1+I02*aw2+(py*al2-pz*al1);\n"
     << "  float Ia1=I01*aw0+I11*aw1+I12*aw2+(pz*al0-px*al2);\n"
     << "  float Ia2=I02*aw0+I12*aw1+I22*aw2+(px*al1-py*al0);\n"
     << "  float Ia3=mass*al0-(py*aw2-pz*aw1);\n"
     << "  float Ia4=mass*al1-(pz*aw0-px*aw2);\n"
     << "  float Ia5=mass*al2-(px*aw1-py*aw0);\n"
     << "  float vw0=cvel_out[uint(b*6)*NBATCH+bid], vw1=cvel_out[uint(b*6+1)*NBATCH+bid], vw2=cvel_out[uint(b*6+2)*NBATCH+bid];\n"
     << "  float vl0=cvel_out[uint(b*6+3)*NBATCH+bid], vl1=cvel_out[uint(b*6+4)*NBATCH+bid], vl2=cvel_out[uint(b*6+5)*NBATCH+bid];\n"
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
     << "  scratch[SCR_IDX(S_CFRC+b*6+0)]=Ia0+mcf0;\n"
     << "  scratch[SCR_IDX(S_CFRC+b*6+1)]=Ia1+mcf1;\n"
     << "  scratch[SCR_IDX(S_CFRC+b*6+2)]=Ia2+mcf2;\n"
     << "  scratch[SCR_IDX(S_CFRC+b*6+3)]=Ia3+mcf3;\n"
     << "  scratch[SCR_IDX(S_CFRC+b*6+4)]=Ia4+mcf4;\n"
     << "  scratch[SCR_IDX(S_CFRC+b*6+5)]=Ia5+mcf5;\n"
     << "}\n";

  ss << "for (int b=NB-1;b>=1;b--) {\n"
     << "  int p = body_par[b];\n"
     << "  for (int k=0;k<6;k++) scratch[SCR_IDX(S_CFRC+p*6+k)] += scratch[SCR_IDX(S_CFRC+b*6+k)];\n"
     << "}\n";

  ss << "for (int di=0;di<NV;di++) {\n"
     << "  int b=dof_bodyid[di]; float dot=0.0f;\n"
     << "  for (int k=0;k<6;k++) dot+=scratch[SCR_IDX(S_CDOF+di*6+k)]*scratch[SCR_IDX(S_CFRC+b*6+k)];\n"
     << "  scratch[SCR_IDX(S_BIAS+di)]=dot;\n"
     << "}\n\n";

  // ═══ Phase E: passive, actuation, qfrc_smooth ═══
  ss << "// Phase E: passive, actuation, qfrc_smooth\n";

  // spring/damperが全dofで0(モデルが持たない/disable flag)なら、その項のコードを出さない。
  const bool any_stiff = std::any_of(dof_stiffness.begin(), dof_stiffness.end(), [](float x) { return x != 0.0f; });
  const bool any_damp = std::any_of(dof_damping.begin(), dof_damping.end(), [](float x) { return x != 0.0f; });
  ss << "for (int di=0;di<NV;di++) {\n"
     << "  float f = 0.0f;\n";
  if(any_stiff) ss << "  if (dof_stiff[di] != 0.0f) f -= dof_stiff[di] KSC(di) * (qpos[q_off+dof_qa[di]] - qpos_spr[dof_qa[di]]);\n";
  if(any_damp) ss << "  if (dof_damp[di] != 0.0f) f -= dof_damp[di] DSC(di) * qvel[v_off+di];\n";
  ss << "  scratch[SCR_IDX(S_PASS+di)] = f;\n"
     << "}\n";
  if(has_ten) emit_tendon_passive(ss, *th, nv, rand & DR_TENDON_DAMPING);

  const bool ten_act = has_ten && th->has_tendon_actuator;
  const bool has_muscle = nu > 0 && lim && !lim->muscle.empty();
  std::string muscle_header;
  if(has_muscle) {
    // MUSCLEのgain/biasはlen/velに非線形に依存するので、actuatorごとにコード生成してmus_g/mus_bへ書く(非MUSCLEは0のまま、gain/bias式へ足すだけで分岐しない)。
    muscle_header =
      "float mus_FL(float L, float lmin, float lmax) {\n"
      "  float a = 0.5*(lmin+1.0), b = 0.5*(1.0+lmax);\n"
      "  float x0 = (L-lmin)/max(1e-15,a-lmin), x1 = (1.0-L)/max(1e-15,1.0-a), x2 = (L-1.0)/max(1e-15,b-1.0), x3 = (lmax-L)/max(1e-15,lmax-b);\n"
      "  float f = (L <= a) ? 0.5*x0*x0 : (L <= 1.0) ? 1.0-0.5*x1*x1 : (L <= b) ? 1.0-0.5*x2*x2 : 0.5*x3*x3;\n"
      "  return (L < lmin || L > lmax) ? 0.0 : f;\n"
      "}\n"
      "float mus_FV(float V, float fvmax) {\n"
      "  float y = fvmax-1.0;\n"
      "  return (V <= -1.0) ? 0.0 : (V <= 0.0) ? (V+1.0)*(V+1.0) : (V <= y) ? fvmax-(y-V)*(y-V)/max(1e-15,y) : fvmax;\n"
      "}\n"
      "float mus_FP(float L, float lmax) {\n"
      "  float b = 0.5*(1.0+lmax), x = (L-1.0)/max(1e-15,b-1.0), x2 = (L-b)/max(1e-15,b-1.0);\n"
      "  return (L <= 1.0) ? 0.0 : (L <= b) ? 0.5*x*x : 0.5+x2;\n"
      "}\n";
    ss << "float mus_g[NU], mus_b[NU];\n"
       << "for (int i=0;i<NU;i++) { mus_g[i]=0.0f; mus_b[i]=0.0f; }\n";
    for(const MuscleAct& mu : lim->muscle) {
      const float force = mu.force < 0 ? mu.scale / std::max(1e-15f, mu.acc0) : mu.force;
      const float L0 = (mu.lengthrange[1] - mu.lengthrange[0]) / std::max(1e-15f, mu.range[1] - mu.range[0]);
      const std::string a = std::to_string(mu.ai);
      ss << "{\n";
      if(mu.ten >= 0) ss << "  float len = scratch[SCR_IDX(S_TEN+" << mu.ten << "*(NV+2))] * " << fmt_float(mu.gear) << "f;\n"
                         << "  float vel = scratch[SCR_IDX(S_TEN+" << mu.ten << "*(NV+2)+1)] * " << fmt_float(mu.gear) << "f;\n";
      else ss << "  float len = qpos[q_off+" << mu.qa << "] * " << fmt_float(mu.gear) << "f;\n"
              << "  float vel = qvel[v_off+" << mu.da << "] * " << fmt_float(mu.gear) << "f;\n";
      ss << "  float L = " << fmt_float(mu.range[0]) << "f + (len - " << fmt_float(mu.lengthrange[0]) << "f) / " << fmt_float(std::max(1e-15f, L0)) << "f;\n";
      if(mu.gain) ss << "  float V = vel / " << fmt_float(std::max(1e-15f, L0 * mu.vmax)) << "f;\n"
                     << "  mus_g[" << a << "] = -" << fmt_float(force) << "f * mus_FL(L, " << fmt_float(mu.lmin) << "f, " << fmt_float(mu.lmax) << "f) * mus_FV(V, " << fmt_float(mu.fvmax) << "f);\n";
      if(mu.bias) ss << "  mus_b[" << a << "] = -" << fmt_float(force * mu.fpmax) << "f * mus_FP(L, " << fmt_float(mu.lmax) << "f);\n";
      ss << "}\n";
    }
  }
  const bool has_site = nu > 0 && lim && !lim->site.empty();
  if(nu > 0) {
    if(has_site) emit_site_actuators(ss, lim->site, nv, has_muscle);
    // tendon transmissionのactuatorは長さ・速度・momentをtendonのlength/velocity/Jから取る(spatialは時変)。
    ss << "for (int di=0;di<NV;di++) {\n"
       << "  float fa = " << (has_site ? "qs[di]" : "0.0f") << ";\n"
       << "  for (int ai=0;ai<NU;ai++) {\n"
       << "    float mom = act_moment[ai*NV+di];\n";
    if(ten_act) ss << "    int tn = act_ten[ai];\n"
                   << "    if (tn >= 0) mom = act_gear[ai] * scratch[SCR_IDX(S_TEN+tn*(NV+2)+2+di)];\n";
    ss << "    if (mom != 0.0f) {\n";
    if(ten_act) ss << "      float len = (tn >= 0) ? scratch[SCR_IDX(S_TEN+tn*(NV+2))] * act_gear[ai] : qpos[q_off+act_qa[ai]] * act_gear[ai];\n"
                   << "      float vel = (tn >= 0) ? scratch[SCR_IDX(S_TEN+tn*(NV+2)+1)] * act_gear[ai] : qvel[v_off+act_da[ai]] * act_gear[ai];\n";
    else ss << "      float len = qpos[q_off+act_qa[ai]] * act_gear[ai];\n"
            << "      float vel = qvel[v_off+act_da[ai]] * act_gear[ai];\n";
    ss
       << "      float gain = act_g0[ai] + act_g1[ai]*len + act_g2[ai]*vel" << (has_muscle ? " + mus_g[ai]" : "") << ";\n"
       << "      float bias = act_b0[ai] + act_b1[ai]*len + act_b2[ai]" << ((rand & DR_ACT_DAMPING) ? " * act_damp_scale[uint(ai)*NBATCH+bid]" : "") << "*vel" << (has_muscle ? " + mus_b[ai]" : "") << ";\n"
       << "      float u = ctrl[u_off+ai];\n"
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
       << "  qfrc_actuator_out[uint(di)*NBATCH+bid] = fa;\n"
       << "}\n";
    // MuJoCo mj_fwdActuation: qfrc_actuator を joint の actuatorfrcrange でクランプ(関節の先頭dofのみ)
    if(lim) for(const auto& c : lim->dof_frc)
      ss << "qfrc_actuator_out[uint(" << c.dof << ")*NBATCH+bid] = clamp(qfrc_actuator_out[uint(" << c.dof << ")*NBATCH+bid], " << fmt_float(c.lo) << "f, " << fmt_float(c.hi) << "f);\n";
  } else {
    ss << "for (int di=0;di<NV;di++) qfrc_actuator_out[uint(di)*NBATCH+bid] = 0.0f;\n";
  }

  // 重力補償(MuJoCo mj_gravcomp相当): gravcomp!=0のbodyのCOMに力 -m*gravcomp*gravity を掛け、そのbodyの祖先(自身含む)のdofへcdofで射影してqfrc_smoothへ足す。
  ss << "float qfrc_gc[NV]; for (int di=0;di<NV;di++) qfrc_gc[di]=0.0f;\n";
  for(int b = 1; b < nb; b++) {
    float gc = body_gravcomp[static_cast<size_t>(b)];
    if(gc == 0.0f) continue;
    float m = body_mass[static_cast<size_t>(b)] * gc;
    ss << "{\n"
       << "  float f[3] = float[](" << (r_grav ? fmt_float(-m) + "f*GRV(0)" : fmt_float(-m * gravity[0]) + "f") << "," << (r_grav ? fmt_float(-m) + "f*GRV(1)" : fmt_float(-m * gravity[1]) + "f") << "," << (r_grav ? fmt_float(-m) + "f*GRV(2)" : fmt_float(-m * gravity[2]) + "f") << ");\n"
       << "  for (int k=0;k<3;k++) f[k] *= MSC(" << b << ");\n"
       << "  int rid = body_root[" << b << "];\n"
       << "  float o[3]; for (int k=0;k<3;k++) o[k] = XIP(" << b << ",k) - subtree_com_out[uint(rid*3+k)*NBATCH+bid];\n"
       << "  float w[6] = float[](o[1]*f[2]-o[2]*f[1], o[2]*f[0]-o[0]*f[2], o[0]*f[1]-o[1]*f[0], f[0], f[1], f[2]);\n";
    for(int a = b; a > 0; a = body_parentid[static_cast<size_t>(a)])
      for(int di : body_dofs[static_cast<size_t>(a)])
        ss << "  { float dt=0.0f; for (int k=0;k<6;k++) dt += scratch[SCR_IDX(S_CDOF+" << di << "*6+k)]*w[k]; qfrc_gc[" << di << "] += dt; }\n";
    ss << "}\n";
  }

  // 自由関節(ボール等)の二乗空気抵抗 F=-k|v|v をqfrc_gcへ足す(rand時のみ。kはenv別の既定0)。
  if(r_base && !free_dofs.empty()) {
    for(size_t f = 0; f < free_dofs.size(); f++) {
      int d = free_dofs[f];
      ss << "{\n"
         << "  float vx = qvel[v_off+" << d << "], vy = qvel[v_off+" << d + 1 << "], vz = qvel[v_off+" << d + 2 << "];\n"
         << "  float kd = -drag_k[uint(" << f << ")*NBATCH+bid] * sqrt(vx*vx+vy*vy+vz*vz);\n"
         << "  qfrc_gc[" << d << "] += kd*vx; qfrc_gc[" << d + 1 << "] += kd*vy; qfrc_gc[" << d + 2 << "] += kd*vz;\n"
         << "}\n";
    }
  }

  if(fluid && fluid->on) emit_fluid(ss, *fluid, nb, body_parentid, body_rootid, body_dofs, body_mass, body_inertia);

  ss << "for (int di=0;di<NV;di++) {\n"
     << "  qfrc_smooth_out[uint(di)*NBATCH+bid] = scratch[SCR_IDX(S_PASS+di)] - scratch[SCR_IDX(S_BIAS+di)] + qfrc_actuator_out[uint(di)*NBATCH+bid] + qfrc_gc[di];\n"
     << "}\n";

  ss << "uint cd_off = bid * NV * 6;\n"
     << "for (int di=0;di<NV;di++) for (int k=0;k<6;k++)\n"
     << "  cdof_out[uint(di*6+k)*NBATCH+bid] = scratch[SCR_IDX(S_CDOF+di*6+k)];\n";

  // solverがtendonのlimit/frictionに使うため、Phase Tの結果(SoA)を出力に書く。
  if(has_ten) ss << "for (int i=0;i<" << tendon_scratch_floats(th->nten, nv) << ";i++) ten_out[uint(i)*NBATCH+bid] = scratch[SCR_IDX(S_TEN+i)];\n";

  (void)dt;

  // 作業領域(scratch)はスレッドごとの配列(ローカルメモリ)に置く。グローバルのscratchだと依存した読み書きが1回ごとにL2レイテンシ(数百cycle)を待ち、forwardの時間の大半を占めた。MJMLX_FWD_GLOBAL_SCRATCH=1で従来のグローバル版。
  static const bool global_scratch = getenv("MJMLX_FWD_GLOBAL_SCRATCH") != nullptr;
  std::string src = ss.str();
  if(!global_scratch) {
    const std::string from = "scratch[SCR_IDX(", to = "scrl[(";
    for(size_t q = src.find(from); q != std::string::npos; q = src.find(from, q)) { src.replace(q, from.size(), to); q += to.size(); }
    src = "float scrl[" + std::to_string(scratch_per_env) + "];\n" + src;
  }
  std::vector<std::string> in_names = {"xipos", "ximat", "xanchor", "xaxis", "xmat", "qpos", "qvel", "ctrl", "act_moment"};
  std::vector<std::string> out_names = {"qM_out", "qfrc_smooth_out", "subtree_com_out", "cinert_out", "cvel_out", "qfrc_actuator_out", "scratch", "cdof_out"};
  std::string header = muscle_header;
  if(has_site && site_needs_rotvec(lim->site)) header += detail_site::rotvec_glsl();
  if(has_ten) {
    out_names.push_back("ten_out");
    if(th->has_spatial) {
      for(const char* n : {"xpos", "geom_xpos", "geom_xmat"}) in_names.push_back(n);
      header += tendon_glsl_header(*th);
    }
  }
  if(has_site && !(has_ten && th->has_spatial)) in_names.push_back("xpos");  // spatial tendonが居ればそちらで入力済み
  header += fluid_glsl_header(fluid);
  if(r_base) for(const char* n : {"mass_scale", "com_delta", "gain_scale"}) in_names.push_back(n);
  if(r_base && !free_dofs.empty()) in_names.push_back("drag_k");
  if(r_damp) in_names.push_back("dof_damp_scale");
  if(r_arm) in_names.push_back("dof_arm_scale");
  if(r_stiff) in_names.push_back("dof_stiff_scale");
  if(r_grav) in_names.push_back("gravity_v");
  if(rand & DR_TENDON_DAMPING) in_names.push_back("ten_damp_scale");
  if(rand & DR_ACT_DAMPING) in_names.push_back("act_damp_scale");
  return mkx::fast::compute_kernel("mjmlx_forward", in_names, out_names, src, header);
}

} // namespace mjmlx::mkx_kernels
