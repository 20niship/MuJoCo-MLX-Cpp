// Copyright 2026 Arghya Sur
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Batched simulation: GPU kernels + compile(vmap(step)) for N parallel envs.
//
// ARCHITECTURE NOTE: 3-phase hybrid pipeline (same design as Python mujoco-mlx):
//   Phase 1: GPU kinematics kernel (single GPU dispatch for all N envs)
//   Phase 2: compile(vmap(forward_dynamics_without_euler))
//   Phase 3: GPU Euler kernel (single GPU dispatch for all N envs)
//
// DECISION: GPU kernels are NOT vmap-compatible (they operate on raw flat buffers
// with explicit per-env indexing via thread_position_in_grid). Therefore they must run
// OUTSIDE the vmap boundary. The vmap'd forward function (Phase 2) must use only pure
// MLX array ops -- no eval(), no data<>(), no CPU sync. Any such call would break the
// lazy computation graph that vmap traces.
//
// DECISION: The forward_fn lambda captures a Model pointer (mp). Inside vmap, this
// lambda builds a per-env computation graph. All model constants (cache arrays, option
// values) are accessed but never mutated. If solver iterations need overriding, a
// shared_ptr<Model> copy is created OUTSIDE the lambda to ensure the pointer remains
// valid for the lambda's lifetime.
//
// DECISION: Using mx::compile around the full pipeline (GPU kin → vmap(fwd) →
// GPU euler) enables MLX to fuse the computation graph. This is critical for
// performance: without compile, each MLX op dispatches a separate GPU kernel.
// With compile, MLX fuses compatible ops into fewer, larger kernels.

#include <algorithm>
#include <iterator>
#include <map>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "internal.h"
#include "mjmlx/mjmlx.h"
#include <sstream>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <memory>

// SIMD幅(32)を使い切るため、Bが64で割り切れるときだけ1ワークグループに64環境を載せる(割り切れなければ従来の1)。
// カーネルごとの最適なスレッドグループ幅(RTX3060実測): 1スレッド=1envの重いカーネルはワープ内分岐/ローカルメモリ競合を避けるため1が速い。環境変数MJMLX_TG_<NAME>で上書き可。
static uint32_t env_threadgroup(int B, const char* kernel = "", uint32_t def = 64u) {
    std::string key = std::string("MJMLX_TG_") + kernel;
    uint32_t tg = getenv(key.c_str()) ? (uint32_t)atoi(getenv(key.c_str())) : def;
    return (tg > 0 && B % tg == 0) ? tg : 1u;
}
#include "compat/mkx_kernels/rand_flags.hpp"
#include "compat/mkx_kernels/kinematics.hpp"
#include "compat/mkx_kernels/euler.hpp"
#include "compat/mkx_kernels/euler_devmem.hpp"
#include "compat/mkx_kernels/sleep.hpp"
#include "compat/mkx_kernels/forward.hpp"
#include "compat/mkx_kernels/tree_par.hpp"
#include "compat/mkx_kernels/activation.hpp"
#include "compat/mkx_kernels/collision.hpp"
#include "compat/mkx_kernels/solver.hpp"
#include "compat/mkx_kernels/island_solver.hpp"
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#else
#include <thread>
#include <vector>
#endif
#include <mujoco/mujoco.h>

namespace mjmlx {

static const int EULER_DEVMEM_MAX_NV = 2048;

// ── GPU forward dynamics kernel (smooth dynamics for nv > 80) ──────────────
// Replaces the vmap(forward_dynamics) path for large models. Single GPU dispatch
// per batch. Computes: com_pos → cinert → cdof → crb → qM → com_vel → rne →
// passive → actuation → qfrc_smooth.
//
// Scratch layout per env (in floats):
//   crb[nb*10], cdof[nv*6], cdof_dot[nv*6], cacc[nb*6], cfrc[nb*6],
//   sub_pos[nb*3], sub_mass[nb], qfrc_bias[nv], qfrc_passive[nv]

// Host-side model constants for mkx_kernels::make_forward_kernel.
struct ForwardHostConsts {
    std::array<float, 3> gravity{0, 0, 0};
    std::vector<int> body_parentid, body_rootid, dof_bodyid, dof_parentid;
    std::vector<float> body_gravcomp, body_mass, body_inertia, dof_damping, dof_armature, dof_stiffness;
    std::vector<int> dof_qposadr;
    std::vector<float> qpos_spring, act_gain0, act_bias0;
    // AFFINE gain/bias(length/velocity項)算出用。JOINT/JOINTINPARENT伝達のみ対応、他はgear=0でlength=0扱い。
    std::vector<float> act_gain1, act_gain2, act_bias1, act_bias2, act_gear;
    std::vector<int> act_qposadr, act_dofadr;
    mkx_kernels::ActLimits act_lim;
    std::vector<int> dof_jtype, dof_rotaxis, dof_jid;
    std::vector<mx::Shape> body_dofs;
    int jnt_dofadr0 = 0;
};

// 流体力(opt.density/viscosity)のモデル定数。density,viscosityが共に0ならon=false(forwardカーネルは従来と同じ)。
static mkx_kernels::FluidHost build_fluid_host(const Model& m) {
    mkx_kernels::FluidHost fh;
    if (m.opt.density == 0.0f && m.opt.viscosity == 0.0f) return fh;
    fh.on = true;
    fh.density = m.opt.density;
    fh.viscosity = m.opt.viscosity;
    mx::eval(m.opt.wind, m.body_ipos);
    for (int k = 0; k < 3; k++) fh.wind[k] = m.opt.wind.data<float>()[k];
    auto ip = m.body_ipos.data<float>();
    fh.body_ipos.resize(m.nbody);
    for (int b = 0; b < m.nbody; b++) for (int k = 0; k < 3; k++) fh.body_ipos[b][k] = ip[b * 3 + k];
    if (m.ngeom > 0 && m.geom_fluid.size() > 0) {
        mx::eval(m.geom_bodyid, m.geom_type, m.geom_size, m.geom_pos, m.geom_quat, m.geom_fluid);
        auto gb = m.geom_bodyid.data<int>(); auto gt = m.geom_type.data<int>();
        auto gs = m.geom_size.data<float>(); auto gp = m.geom_pos.data<float>();
        auto gq = m.geom_quat.data<float>(); auto gf = m.geom_fluid.data<float>();
        fh.geoms.resize(m.ngeom);
        for (int g = 0; g < m.ngeom; g++) {
            auto& o = fh.geoms[g];
            o.body = gb[g]; o.type = gt[g];
            for (int k = 0; k < 3; k++) { o.size[k] = gs[g * 3 + k]; o.pos[k] = gp[g * 3 + k]; }
            for (int k = 0; k < 4; k++) o.quat[k] = gq[g * 4 + k];
            for (int k = 0; k < 12; k++) o.fluid[k] = gf[g * 12 + k];
        }
    }
    return fh;
}

// tendon(固定/空間)のGPU計算に要るモデル定数。tendonが無ければnten=0。
static mkx_kernels::TendonHost build_tendon_host(const Model& m) {
    mkx_kernels::TendonHost th;
    if (m.ntendon == 0) return th;
    auto to_i = [](const mx::array& a) { mx::eval(a); auto p = a.data<int>(); return std::vector<int>(p, p + a.size()); };
    auto to_f = [](const mx::array& a) { mx::eval(a); auto p = a.data<float>(); return std::vector<float>(p, p + a.size()); };
    th.nten = m.ntendon;
    th.adr = to_i(m.tendon_adr);
    th.num = to_i(m.tendon_num);
    th.wtype = to_i(m.wrap_type);
    th.wobj = to_i(m.wrap_objid);
    th.wprm = to_f(m.wrap_prm);
    th.stiffness = to_f(m.tendon_stiffness);
    th.damping = to_f(m.tendon_damping);
    // spring/damper無効時は0にする(emit_tendon_passiveは0の項を出さない。implicitのtendon減衰もこのthから作る)
    if (m.opt.disableflags & DisableBit::SPRING) std::fill(th.stiffness.begin(), th.stiffness.end(), 0.0f);
    if (m.opt.disableflags & DisableBit::DAMPER) std::fill(th.damping.begin(), th.damping.end(), 0.0f);
    th.lengthspring = to_f(mx::flatten(m.tendon_lengthspring));
    th.jnt_qposadr = to_i(m.jnt_qposadr);
    th.jnt_dofadr = to_i(m.jnt_dofadr);
    for (int w : th.wtype) if (w != mkx_kernels::TW_JOINT) th.has_spatial = true;
    if (th.has_spatial) {
        if (m.nsite > 0) {
            th.site_body = to_i(m.site_bodyid);
            th.site_pos = to_f(mx::flatten(m.site_pos));
        }
        th.geom_body = to_i(m.geom_bodyid);
        auto gs = to_f(mx::flatten(m.geom_size));
        th.geom_radius.resize(m.ngeom);
        for (int g = 0; g < m.ngeom; g++) th.geom_radius[g] = gs[g * 3];
    }
    th.act_tendon.assign(std::max(m.nu, 1), -1);
    if (m.nu > 0 && m.actuator_trntype.size() > 0) {
        auto trnt = to_i(m.actuator_trntype);
        auto trnid = to_i(m.actuator_trnid);
        for (int a = 0; a < m.nu; a++)
            if (trnt[a] == 3) { th.act_tendon[a] = trnid[a * 2]; th.has_tendon_actuator = true; }  // TRN_TENDON
    }
    return th;
}

static ForwardHostConsts extract_forward_host_consts(const Model& m) {
    m.init_cache();
    int nb = m.nbody, nv = m.nv, nq = m.nq, nu = m.nu, njnt = m.njnt;

    mx::eval(m.body_parentid, m.body_mass, m.body_inertia, m.dof_damping);
    mx::eval(m.jnt_type, m.jnt_dofadr, m.jnt_qposadr, m.body_jntadr, m.body_jntnum);
    mx::eval(m.dof_bodyid);
    if (m.dof_armature.size() > 0) mx::eval(m.dof_armature);
    if (m.dof_parentid.size() > 0) mx::eval(m.dof_parentid);
    mx::eval(m.body_rootid);

    auto bpar_ptr = m.body_parentid.data<int>();
    auto bmass_ptr = m.body_mass.data<float>();
    auto binert_ptr = m.body_inertia.data<float>();
    auto jt_ptr = m.jnt_type.data<int>();
    auto jda_ptr = m.jnt_dofadr.data<int>();
    auto jqa_ptr = m.jnt_qposadr.data<int>();
    auto dbid_ptr = m.dof_bodyid.data<int>();
    auto ddamp_ptr = m.dof_damping.data<float>();
    auto dpar_ptr = m.dof_parentid.data<int>();
    auto broot_ptr = m.body_rootid.data<int>();

    ForwardHostConsts k;
    const bool dis_gravity = m.opt.disableflags & DisableBit::GRAVITY;
    const bool dis_spring = m.opt.disableflags & DisableBit::SPRING;
    const bool dis_damper = m.opt.disableflags & DisableBit::DAMPER;
    k.body_parentid.assign(bpar_ptr, bpar_ptr + nb);
    k.body_rootid.assign(broot_ptr, broot_ptr + nb);
    k.body_mass.assign(bmass_ptr, bmass_ptr + nb);
    k.body_gravcomp.assign(nb, 0.0f);
    if (m.ngravcomp > 0 && m.body_gravcomp.size() > 0 && !dis_gravity) {
        mx::eval(m.body_gravcomp);
        auto gc_ptr = m.body_gravcomp.data<float>();
        k.body_gravcomp.assign(gc_ptr, gc_ptr + nb);
    }
    k.body_inertia.assign(binert_ptr, binert_ptr + nb * 3);
    k.dof_bodyid.assign(dbid_ptr, dbid_ptr + nv);
    k.dof_parentid.assign(dpar_ptr, dpar_ptr + nv);
    // disable flag(gravity/spring/damper)に応じてモデル定数側で0にする。カーネルは非零の項だけ生成する(forward.hpp)ので、無効時は該当コードが出ない。
    k.dof_damping.assign(ddamp_ptr, ddamp_ptr + nv);
    if (dis_damper) std::fill(k.dof_damping.begin(), k.dof_damping.end(), 0.0f);

    k.dof_armature.assign(nv, 0.0f);
    if (m.dof_armature.size() > 0) {
        auto arm_ptr = m.dof_armature.data<float>();
        for (int i = 0; i < nv; i++) k.dof_armature[i] = arm_ptr[i];
    }

    k.dof_stiffness.assign(nv, 0.0f);
    if (m.jnt_stiffness.size() > 0 && !dis_spring) {
        mx::eval(m.jnt_stiffness);
        auto jstiff_ptr = m.jnt_stiffness.data<float>();
        for (int j = 0; j < njnt; j++) {
            int jt = jt_ptr[j], da = jda_ptr[j];
            if (jt == (int)JointType::HINGE || jt == (int)JointType::SLIDE) k.dof_stiffness[da] = jstiff_ptr[j];
        }
    }

    k.qpos_spring.assign(nq, 0.0f);
    if (m.qpos_spring.size() > 0) {
        mx::eval(m.qpos_spring);
        auto qsp_ptr = m.qpos_spring.data<float>();
        for (int i = 0; i < nq; i++) k.qpos_spring[i] = qsp_ptr[i];
    }

    k.act_gain0.assign(std::max(nu, 1), 0.0f);
    k.act_bias0.assign(std::max(nu, 1), 0.0f);
    k.act_gain1.assign(std::max(nu, 1), 0.0f);
    k.act_gain2.assign(std::max(nu, 1), 0.0f);
    k.act_bias1.assign(std::max(nu, 1), 0.0f);
    k.act_bias2.assign(std::max(nu, 1), 0.0f);
    if (nu > 0 && m.actuator_gainprm.size() > 0) {
        mx::eval(m.actuator_gainprm, m.actuator_biasprm);
        auto gp = m.actuator_gainprm.data<float>();
        auto bp = m.actuator_biasprm.data<float>();
        int ncol = (int)m.actuator_gainprm.shape(1);
        // MuJoCoはgaintype=FIXEDならgainprm[0]だけ、biastype=NONEならbiasprm全体を使わない(prmに値が残っていても無視)。MUSCLEは下で別に処理する。
        const bool have_types = m.actuator_gaintype.size() > 0 && m.actuator_biastype.size() > 0;
        if (have_types) mx::eval(m.actuator_gaintype, m.actuator_biastype);
        for (int i = 0; i < nu; i++) {
            const int gtp = have_types ? m.actuator_gaintype.data<int>()[i] : (int)GainType::AFFINE;
            const int btp = have_types ? m.actuator_biastype.data<int>()[i] : (int)BiasType::AFFINE;
            k.act_gain0[i] = gp[i * ncol];
            if (btp != (int)BiasType::NONE) k.act_bias0[i] = bp[i * ncol];
            if (ncol > 1 && gtp != (int)GainType::FIXED) k.act_gain1[i] = gp[i * ncol + 1];
            if (ncol > 1 && btp != (int)BiasType::NONE) k.act_bias1[i] = bp[i * ncol + 1];
            if (ncol > 2 && gtp != (int)GainType::FIXED) k.act_gain2[i] = gp[i * ncol + 2];
            if (ncol > 2 && btp != (int)BiasType::NONE) k.act_bias2[i] = bp[i * ncol + 2];
        }
    }

    {
        // ctrlrange/forcerangeクランプ(MuJoCo mj_fwdActuation相当)。CLAMPCTRL無効時はctrl側を出さない。
        auto& L = k.act_lim;
        L.ctrl_lo.assign(std::max(nu, 1), -1e30f); L.ctrl_hi.assign(std::max(nu, 1), 1e30f);
        L.force_lo = L.ctrl_lo; L.force_hi = L.ctrl_hi;
        if (nu > 0 && m.actuator_ctrllimited.size() > 0 && m.actuator_forcelimited.size() > 0) {
            mx::eval(m.actuator_ctrllimited, m.actuator_ctrlrange, m.actuator_forcelimited, m.actuator_forcerange);
            auto cl = m.actuator_ctrllimited.data<int>();
            auto cr = m.actuator_ctrlrange.data<float>();
            auto fl = m.actuator_forcelimited.data<int>();
            auto fr = m.actuator_forcerange.data<float>();
            bool clamp_ctrl = !(m.opt.disableflags & DisableBit::CLAMPCTRL);
            for (int i = 0; i < nu; i++) {
                if (clamp_ctrl && cl[i]) { L.ctrl = true; L.ctrl_lo[i] = cr[i * 2]; L.ctrl_hi[i] = cr[i * 2 + 1]; }
                if (fl[i]) { L.force = true; L.force_lo[i] = fr[i * 2]; L.force_hi[i] = fr[i * 2 + 1]; }
            }
        }
    }

    if (nu > 0 && m.jnt_actfrclimited.size() > 0) {
        mx::eval(m.jnt_actfrclimited, m.jnt_actfrcrange);
        auto fl = m.jnt_actfrclimited.data<int>();
        auto fr = m.jnt_actfrcrange.data<float>();
        for (int j = 0; j < njnt; j++)
            if (fl[j]) k.act_lim.dof_frc.push_back({jda_ptr[j], fr[j * 2], fr[j * 2 + 1]});
    }

    k.act_gear.assign(std::max(nu, 1), 0.0f);
    k.act_qposadr.assign(std::max(nu, 1), 0);
    k.act_dofadr.assign(std::max(nu, 1), 0);
    if (nu > 0 && m.actuator_trntype.size() > 0) {
        mx::eval(m.actuator_trntype, m.actuator_trnid, m.actuator_gear);
        auto trnt_ptr = m.actuator_trntype.data<int>();
        auto trnid_ptr = m.actuator_trnid.data<int>();
        auto gear_ptr = m.actuator_gear.data<float>();
        int gear_ncol = (int)m.actuator_gear.shape(1);
        for (int ai = 0; ai < nu; ai++) {
            int trnt = trnt_ptr[ai];
            if (trnt == 3) k.act_gear[ai] = gear_ptr[ai * gear_ncol];  // TENDON: 長さ/momentはカーネル側でtendonから取る
            if (trnt == 0 || trnt == 1) {  // JOINT (0) or JOINTINPARENT (1)
                int ji = trnid_ptr[ai * 2];
                if (ji >= 0 && ji < njnt) {
                    k.act_gear[ai] = gear_ptr[ai * gear_ncol];
                    k.act_qposadr[ai] = jqa_ptr[ji];
                    k.act_dofadr[ai] = jda_ptr[ji];
                }
            }
        }
    }

    // SITE(4) / SLIDERCRANK(2) transmission: momentが状態依存なのでforwardカーネル内で計算する(該当actuatorが無ければ何も生成しない)
    if (nu > 0 && m.actuator_trntype.size() > 0 && m.nsite > 0) {
        mx::eval(m.actuator_trntype, m.actuator_trnid, m.actuator_gear, m.actuator_cranklength, m.site_bodyid, m.site_pos, m.site_quat);
        const int* trnt = m.actuator_trntype.data<int>(); const int* trnid = m.actuator_trnid.data<int>();
        const float* gear = m.actuator_gear.data<float>(); const float* crank = m.actuator_cranklength.data<float>();
        const int* sbody = m.site_bodyid.data<int>(); const float* spos = m.site_pos.data<float>(); const float* squat = m.site_quat.data<float>();
        std::vector<int> last_dof(nb, -1);
        for (int di = 0; di < nv; di++) last_dof[dbid_ptr[di]] = di;
        auto chain = [&](int body) {  // bodyの運動に効くdof(最も近いdof持ちの祖先から、dof木を根まで)
            std::vector<int> v;
            int b = body;
            while (b > 0 && last_dof[b] < 0) b = k.body_parentid[b];
            if (b <= 0) return v;
            for (int d = last_dof[b]; d >= 0; d = dpar_ptr[d]) v.push_back(d);
            std::sort(v.begin(), v.end());
            return v;
        };
        auto fill = [&](int site, int& body, int& root, float* pos, float* mat, std::vector<int>& dofs) {
            body = sbody[site]; root = broot_ptr[body];
            for (int c = 0; c < 3; c++) pos[c] = spos[site * 3 + c];
            const float w = squat[site * 4], x = squat[site * 4 + 1], y = squat[site * 4 + 2], z = squat[site * 4 + 3];
            const float n = std::sqrt(w * w + x * x + y * y + z * z), r = n > 0 ? 1.0f / n : 1.0f;
            const float qw = w * r, qx = x * r, qy = y * r, qz = z * r;
            const float R[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
                                2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
                                2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)};
            for (int c = 0; c < 9; c++) mat[c] = R[c];
            dofs = chain(body);
        };
        for (int ai = 0; ai < nu; ai++) {
            if (trnt[ai] != 2 && trnt[ai] != 4) continue;
            mkx_kernels::SiteAct s;
            s.ai = ai; s.slider = trnt[ai] == 2;
            for (int c = 0; c < 6; c++) s.gear[c] = gear[ai * 6 + c];
            s.crank = crank[ai];
            fill(trnid[ai * 2], s.body0, s.root0, s.pos0, s.mat0, s.dofs0);
            const int id1 = trnid[ai * 2 + 1];
            s.has_ref = !s.slider && id1 >= 0;
            if (s.slider || s.has_ref) fill(id1, s.body1, s.root1, s.pos1, s.mat1, s.dofs1);
            k.act_lim.site.push_back(std::move(s));
        }
    }

    // MUSCLE gain/bias: gainprm/biasprmの先頭3要素をAFFINEとして誤読しないよう0にし、muscle用の不変値をact_lim.muscleへ集める。
    if (nu > 0 && m.actuator_gaintype.size() > 0 && m.actuator_lengthrange.size() > 0) {
        mx::eval(m.actuator_gaintype, m.actuator_biastype, m.actuator_gainprm, m.actuator_biasprm, m.actuator_lengthrange, m.actuator_acc0, m.actuator_trntype, m.actuator_trnid, m.actuator_gear);
        auto gt = m.actuator_gaintype.data<int>(); auto bt = m.actuator_biastype.data<int>();
        auto gp = m.actuator_gainprm.data<float>(); auto bp = m.actuator_biasprm.data<float>();
        auto lr = m.actuator_lengthrange.data<float>(); auto acc0 = m.actuator_acc0.data<float>();
        int ncol = (int)m.actuator_gainprm.shape(1);
        for (int ai = 0; ai < nu; ai++) {
            const bool g = gt[ai] == (int)GainType::MUSCLE, b = bt[ai] == (int)BiasType::MUSCLE;
            if (!g && !b) continue;
            mkx_kernels::MuscleAct mu;
            mu.ai = ai; mu.gain = g; mu.bias = b; mu.acc0 = acc0[ai];
            mu.lengthrange[0] = lr[ai * 2]; mu.lengthrange[1] = lr[ai * 2 + 1];
            const float* p = (g ? gp : bp) + ai * ncol;  // 9個の共通prm(range,force,scale,lmin,lmax,vmax,fpmax,fvmax)。gain/bias両方MUSCLEなら同値が前提
            mu.range[0] = p[0]; mu.range[1] = p[1]; mu.force = p[2]; mu.scale = p[3]; mu.lmin = p[4]; mu.lmax = p[5]; mu.vmax = p[6]; mu.fpmax = p[7]; mu.fvmax = p[8];
            if (g) { k.act_gain0[ai] = k.act_gain1[ai] = k.act_gain2[ai] = 0.0f; }
            if (b) { k.act_bias0[ai] = k.act_bias1[ai] = k.act_bias2[ai] = 0.0f; }
            const int trnt = m.actuator_trntype.data<int>()[ai];
            mu.gear = k.act_gear[ai];
            if (trnt == 3) mu.ten = m.actuator_trnid.data<int>()[ai * 2];
            else { mu.qa = k.act_qposadr[ai]; mu.da = k.act_dofadr[ai]; }
            k.act_lim.muscle.push_back(mu);
        }
    }

    std::vector<int> dof_jntid(nv, -1);
    for (int j = 0; j < njnt; j++) {
        int jt = jt_ptr[j], da = jda_ptr[j];
        int ndof = (jt == 0) ? 6 : (jt == 1) ? 3 : 1;
        for (int di = 0; di < ndof; di++) dof_jntid[da + di] = j;
    }

    k.dof_qposadr.assign(nv, 0);
    for (int j = 0; j < njnt; j++) {
        int jt = jt_ptr[j], da = jda_ptr[j], qa = jqa_ptr[j];
        int ndof = (jt == 0) ? 6 : (jt == 1) ? 3 : 1;
        for (int di = 0; di < ndof; di++) k.dof_qposadr[da + di] = qa + di;
    }

    k.body_dofs.assign(nb, {});
    for (int di = 0; di < nv; di++) k.body_dofs[dbid_ptr[di]].push_back(di);

    k.dof_jtype.assign(nv, -1);
    k.dof_rotaxis.assign(nv, -1);
    k.dof_jid.assign(nv, -1);
    for (int i = 0; i < nv; i++) {
        int ji = dof_jntid[i];
        k.dof_jid[i] = ji;
        k.dof_jtype[i] = (ji >= 0) ? jt_ptr[ji] : -1;
        int da = (ji >= 0) ? jda_ptr[ji] : 0;
        int jt = (ji >= 0) ? jt_ptr[ji] : -1;
        int sub = i - da;
        int rotax = -1;
        if (jt == 0 && sub >= 3) rotax = sub - 3;
        if (jt == 0 && sub < 3) rotax = -1 - sub;  // 並進DOF: 関節内のindexを負値で持つ(自由関節が先頭でない場合も正しいcdofにするため)
        if (jt == 1) rotax = sub;
        k.dof_rotaxis[i] = rotax;
    }

    if (m.opt.gravity.size() > 0 && !dis_gravity) {
        mx::eval(m.opt.gravity);
        auto gp = m.opt.gravity.data<float>();
        k.gravity = {gp[0], gp[1], gp[2]};
    }

    k.jnt_dofadr0 = (njnt > 0) ? jda_ptr[0] : 0;
    return k;
}
// 物体が多い(自由関節14個以上)かつ非対応機能なしのモデルでは、下の高速経路(木ごと並列forward/euler・ブロックM・islandソルバ・衝突レーン並列・scratch永続化)を使う(build_contextの先頭で決める)。
// MjmlxBatchedConfig.legacy=1のときは全て従来経路。個別の切替は持たない。
constexpr int kAutoFastMinFree = 5;  // 高速経路を自動でonにする自由関節の数の下限
static thread_local bool g_auto_fast = false;
constexpr int kFlexSolverFastMinNv = 256;  // これより大きいflexはsolverも疎(非零リスト+Jacobi前処理CG)版にする: nv=192では差が出ず、768では約5倍速い
static thread_local bool g_flex_fast = false;  // flexの頂点は木が小さく大量にあるので、forward/eulerを木ごと並列+ブロック質量行列にする(solverは従来のまま)
static bool tree_par_enabled() { return g_auto_fast || g_flex_fast; }
static bool block_m_enabled() { return g_auto_fast || g_flex_fast; }
static bool vram_fix_enabled() { return g_auto_fast; }
static bool g_vram_fix_any = false;  // いずれかのsimがkeep_scratchを使う(resetのcut_history用。cut_historyは値を変えない)
// 眠った木のkin/forward/euler/衝突の計算を飛ばす機能は、速度の利得が小さく自動では使わない(カーネル側のコードは残してある)。
static bool sleep_skip_enabled() { return false; }

// 眠れる物体(free jointが1つだけの木)の(qpos先頭, dof先頭)と、bodyごとの番号(その木が眠れる物体でなければ-1)。
static void compute_sleep_slots(const Model& m, std::vector<std::pair<int, int>>& dofs, std::vector<int>& slot_of_root) {
    const auto& root = m.cache.body_rootid_vec;
    const auto& dofbody = m.cache.dof_bodyid_vec;
    std::vector<int> tree_dofs(m.nbody, 0);
    slot_of_root.assign(m.nbody, -1);
    dofs.clear();
    for (int b : dofbody) tree_dofs[root[b]]++;
    for (const auto& [qa, da] : m.cache.free_joints) {
        const int b = dofbody[da];
        if (root[b] == b && tree_dofs[b] == 6) { slot_of_root[b] = (int)dofs.size(); dofs.push_back({qa, da}); }
    }
}

static int forward_scratch_per_env(const Model& m) {
    int nb = m.nbody, nv = m.nv;
    return nb*10 + nv*6 + nv*6 + nb*6 + nb*6 + nb*3 + nb + nv + nv + (m.ntendon > 0 ? mkx_kernels::tendon_scratch_floats(m.ntendon, nv) : 0);
}

// ── Backend-agnostic host data builders for GLSL (mkx_kernels) collision/solver dispatch ──
static const int CONTACT_STRIDE = 8;

// MJMLX_PROF=1: 各段(kin/forward/collision/solver/cfrc/euler)の直後に評価して区間時間を集計し、50step毎に標準エラーへ出す。
static void prof_stage(const char* name, const std::vector<mx::array>& outs) {
    static const bool on = getenv("MJMLX_PROF") != nullptr;
    if (!on) return;
    static std::map<std::string, double> acc; static int calls = 0; static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    auto t_enter = std::chrono::steady_clock::now();
    for (const auto& a : outs) mx::eval({a});
    auto now = std::chrono::steady_clock::now();
    acc[std::string(name) + ".build"] += std::chrono::duration<double>(t_enter - last).count();  // 前段のeval後からこの段のeval開始まで(ホスト側のグラフ構築)
    acc[std::string(name) + ".eval"] += std::chrono::duration<double>(now - t_enter).count();
    last = now;
    if (std::string(name) == "euler" && ++calls % 50 == 0) {
        fprintf(stderr, "[prof] per-substep ms:");
        for (auto& kv : acc) fprintf(stderr, " %s=%.1f", kv.first.c_str(), 1e3 * kv.second / 50);
        fprintf(stderr, "\n"); acc.clear();
    }
}

// GCC 12(CIのDockerイメージ)は、build_contextにインライン展開されたペアデータ作成ループのベクトル化でinternal compiler errorを出すため、この2関数ではベクトル化しない。
#if defined(__GNUC__) && !defined(__clang__)
#define MJMLX_NO_VECTORIZE __attribute__((optimize("no-tree-vectorize"), noinline))
#else
#define MJMLX_NO_VECTORIZE
#endif

MJMLX_NO_VECTORIZE static mx::array build_collision_pair_data(const Model& m) {
    m.init_cache();
    const auto& c = m.cache;
    int npairs = (int)c.collision_pairs.size();

    mx::eval(m.geom_type, m.geom_size, m.geom_dataid,
             m.mesh_vertadr, m.mesh_vertnum, m.mesh_vert, m.geom_sdf_info);
    auto gt = m.geom_type.data<int>();
    auto gs = m.geom_size.data<float>();
    auto gdi = m.geom_dataid.data<int>();

    // Compute per-geom bounding radius
    std::vector<float> geom_rb(m.ngeom, 0.0f);
    for (int g = 0; g < m.ngeom; g++) {
        int t = gt[g];
        if (t == 0) { geom_rb[g] = 1e6f; continue; }
        if (t == 2) { geom_rb[g] = gs[g*3]; continue; }
        if (t == 3) { geom_rb[g] = std::sqrt(gs[g*3]*gs[g*3] + gs[g*3+1]*gs[g*3+1]); continue; }
        if (t == 6) { geom_rb[g] = std::sqrt(gs[g*3]*gs[g*3] + gs[g*3+1]*gs[g*3+1] + gs[g*3+2]*gs[g*3+2]); continue; }
        if (t == 4) { geom_rb[g] = std::max(gs[g*3], std::max(gs[g*3+1], gs[g*3+2])); continue; }  // ellipsoid
        if (t == 5) { geom_rb[g] = std::sqrt(gs[g*3]*gs[g*3] + gs[g*3+1]*gs[g*3+1]); continue; }      // cylinder
        if (t == 8) { // SDF: bakeしたinfoのrbound(info[10])
            geom_rb[g] = m.geom_sdf_info.data<float>()[g * Model::SDF_INFO_STRIDE + 10];
            continue;
        }
        if (t == 7 && gdi[g] >= 0) {
            auto mva = m.mesh_vertadr.data<int>();
            auto mvn = m.mesh_vertnum.data<int>();
            auto mv = m.mesh_vert.data<float>();
            int mid = gdi[g], adr = mva[mid], nverts = mvn[mid];
            float maxr = 0;
            for (int v = 0; v < nverts; v++) {
                float x = mv[(adr+v)*3], y = mv[(adr+v)*3+1], z = mv[(adr+v)*3+2];
                float r = std::sqrt(x*x + y*y + z*z);
                if (r > maxr) maxr = r;
            }
            geom_rb[g] = maxr;
        }
    }

    // Build pair data: g1, g2, type1, type2, margin(検出しきい値), rbound_sum
    std::vector<float> data(npairs * 6);
    for (int p = 0; p < npairs; p++) {
        const auto& cp = c.collision_pairs[p];
        data[p*6+0] = (float)cp.g1;
        data[p*6+1] = (float)cp.g2;
        data[p*6+2] = (float)cp.type1;
        data[p*6+3] = (float)cp.type2;
        data[p*6+4] = cp.margin;
        data[p*6+5] = geom_rb[cp.g1] + geom_rb[cp.g2] + cp.margin;
    }
    return mx::array(data.data(), {npairs * 6}, mx::float32);
}

// solverカーネルのscratchレイアウト(GLSL版はefc長の配列7本)以上でなければならない。不足すると末尾のenvがバッファ外を読み書きしゼロ/不定値/GPUリカバリを起こす。不足すると末尾のenvがバッファ外を読み書きしゼロ/不定値/GPUリカバリを起こす。
static int solver_scratch_per_env(const Model& m, int max_efc, bool elliptic, bool fast, bool compact, bool sparse = false) {
    return mkx_kernels::solver_scratch_floats(m.nv, max_efc, elliptic, fast, compact, sparse);
}

// 楕円錐(cone="elliptic")としてGPUソルバで解くか。対応はcondim 1/3のペアのみ(法線+接線2の錐)。condim 2/4/6のペアがあるモデルは警告してモデル全体をピラミッド錐で解く。
static bool solver_use_elliptic(const Model& m) {
    if (m.opt.cone != ConeType::ELLIPTIC) return false;
    m.init_cache();
    for (const auto& cp : m.cache.collision_pairs) {
        if (cp.condim != 1 && cp.condim != 3) {
            fprintf(stderr, "[mjmlx WARNING] cone=elliptic is supported by the batched GPU solver only for condim 1/3 (found condim=%d); falling back to the pyramidal cone for the whole model.\n", (int)cp.condim);
            return false;
        }
    }
    return true;
}

// Build solver pair properties buffer (18 floats per pair)
// 関節リミット拘束の静的テーブル(1関節13float): dof, qposadr, lo, hi, margin, solref(2), solimp(5), invweight。hinge/slide行の後ろにball行(同形式、loは未使用)。
static std::vector<float> build_solver_limit_table(const Model& m, int& n_out, int& nball_out) {
    std::vector<float> tab;
    n_out = 0; nball_out = 0;
    if ((m.opt.disableflags & DisableBit::LIMIT) || m.jnt_limited.size() == 0) return tab;
    mx::eval(m.jnt_limited, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, m.jnt_range, m.dof_invweight0);
    auto limited = m.jnt_limited.data<int>();
    auto jtypes = m.jnt_type.data<int>();
    auto jqpa = m.jnt_qposadr.data<int>();
    auto jda = m.jnt_dofadr.data<int>();
    auto jrange = m.jnt_range.data<float>();
    auto iw = m.dof_invweight0.data<float>();
    const float* margin = nullptr; const float* sref = nullptr; const float* simp = nullptr;
    if (m.jnt_margin.size() > 0) { mx::eval(m.jnt_margin); margin = m.jnt_margin.data<float>(); }
    if (m.jnt_solref.size() > 0) { mx::eval(m.jnt_solref); sref = m.jnt_solref.data<float>(); }
    if (m.jnt_solimp.size() > 0) { mx::eval(m.jnt_solimp); simp = m.jnt_solimp.data<float>(); }
    // hinge/slide(n_out本)を先に、ball(nball_out本、range[1]=最大角のcone制約)をその後ろに並べる。
    for (int pass = 0; pass < 2; pass++) {
    for (int j = 0; j < m.njnt; j++) {
        if (!limited[j]) continue;
        const bool is_ball = jtypes[j] == (int)JointType::BALL;
        if (is_ball != (pass == 1)) continue;
        if (!is_ball && jtypes[j] != (int)JointType::SLIDE && jtypes[j] != (int)JointType::HINGE) continue;
        tab.push_back((float)jda[j]);
        tab.push_back((float)jqpa[j]);
        tab.push_back(jrange[j*2]);
        tab.push_back(jrange[j*2+1]);
        tab.push_back(margin ? margin[j] : 0.0f);
        tab.push_back(sref ? sref[j*2] : 0.02f);
        tab.push_back(sref ? sref[j*2+1] : 1.0f);
        const float dsi[5] = {0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
        for (int k = 0; k < 5; k++) tab.push_back(simp ? simp[j*5+k] : dsi[k]);
        tab.push_back(iw[jda[j]]);
        (is_ball ? nball_out : n_out)++;
    }
    }
    return tab;
}

// joint型の等式拘束テーブル(1本あたり21float): dof1, dof2(-1=なし), qposadr1, qposadr2, qpos0_1, qpos0_2, polycoef(5), solref(2), solimp(5), invweight, is_tendon, 等式番号(eq_active用)。
// tendon型はdof1/dof2をtendon番号、qpos0_*をtendon_length0として同じ表に載せる。connect/weld型はbuild_solver_cw_specsが別に扱う。
static std::vector<float> build_solver_equality_table(const Model& m, int& n_out, int& nten_out, bool toggle) {
    std::vector<float> tab;
    n_out = 0; nten_out = 0;
    if ((m.opt.disableflags & DisableBit::EQUALITY) || m.cache.equality_cache.empty()) return tab;
    mx::eval(m.jnt_qposadr);
    auto jqa = m.jnt_qposadr.data<int>();
    for (const auto& e : m.cache.equality_cache) {
        if (!e.active0 && !toggle) continue;  // eq_toggle無効なら初期無効の等式は行ごと作らない
        if (e.type == 3) {
            mx::eval(m.tendon_length0, m.tendon_invweight0);
            const float* tl0 = m.tendon_length0.data<float>();
            const float* tiw = m.tendon_invweight0.data<float>();
            const bool two = e.id2 >= 0;
            const float row[] = {(float)e.id1, two ? (float)e.id2 : -1.0f, 0.0f, 0.0f, tl0[e.id1], two ? tl0[e.id2] : 0.0f};
            tab.insert(tab.end(), row, row + 6);
            for (int k = 0; k < 5; k++) tab.push_back(e.data[k]);
            for (int k = 0; k < 2; k++) tab.push_back(e.solref[k]);
            for (int k = 0; k < 5; k++) tab.push_back(e.solimp[k]);
            tab.push_back(tiw[e.id1] + (two ? tiw[e.id2] : 0.0f));
            tab.push_back(1.0f);
            tab.push_back((float)e.eq_id);
            n_out++; nten_out++;
            continue;
        }
        if (e.type != 2) continue;  // connect/weld
        tab.push_back((float)e.da1);
        tab.push_back((float)e.da2);
        tab.push_back((float)jqa[e.id1]);
        tab.push_back(e.da2 >= 0 ? (float)jqa[e.id2] : 0.0f);
        tab.push_back(e.qpos0_ref1);
        tab.push_back(e.qpos0_ref2);
        for (int k = 0; k < 5; k++) tab.push_back(e.data[k]);
        for (int k = 0; k < 2; k++) tab.push_back(e.solref[k]);
        for (int k = 0; k < 5; k++) tab.push_back(e.solimp[k]);
        tab.push_back(e.invweight);
        tab.push_back(0.0f);
        tab.push_back((float)e.eq_id);
        n_out++;
    }
    return tab;
}

// connect/weld型の等式拘束(1本あたり3行/6行)の静的な構造とfloat表(1本24float)。表の並びはmkx_kernels::gen_cw_blockが読む:
// a1(3: body1側アンカー), a2(3: body2側アンカー), relquat(4), torquescale, solref(2), solimp(5), invweight並進, invweight回転, 予備4。
// MuJoCoのmjModel.eq_dataはconnectが[body1アンカー, body2アンカー]、weldが[body2アンカー, body1アンカー, relpose(pos3+quat4), torquescale]の並び(weldは入れ替わる)。
static std::vector<mkx_kernels::EqCwSpec> build_solver_cw_specs(const Model& m, std::vector<float>& tab, bool toggle) {
    std::vector<mkx_kernels::EqCwSpec> specs;
    tab.clear();
    if ((m.opt.disableflags & DisableBit::EQUALITY) || m.cache.equality_cache.empty()) return specs;
    m.init_cache();
    mx::eval(m.body_invweight0, m.jnt_dofadr);
    const float* biw = m.body_invweight0.data<float>();
    for (const auto& e : m.cache.equality_cache) {
        if (e.type != 0 && e.type != 1) continue;
        if (!e.active0 && !toggle) continue;
        mkx_kernels::EqCwSpec s;
        s.eq_id = e.eq_id;
        s.weld = e.type == 1;
        s.b1 = e.id1; s.b2 = e.id2 < 0 ? 0 : e.id2;
        for (int side = 0; side < 2; side++) {
            const int b = side == 0 ? s.b1 : s.b2;
            if (b == 0) continue;
            mx::eval(m.cache.body_dof_masks[b]);
            const float* mk = m.cache.body_dof_masks[b].data<float>();
            auto& dl = side == 0 ? s.dofs1 : s.dofs2;
            for (int d = 0; d < m.nv; d++) if (mk[d] > 0.5f) dl.push_back(d);
            (side == 0 ? s.rid1 : s.rid2) = m.cache.body_rootid_vec[b];
            // Jdot*v(MuJoCo 4.0のmj_Jdotv)用: 各dofの種別(0=hinge/slide, 1=ball/free回転, 2=free並進)と、同じbodyの最後のdofの鎖内位置
            auto& kd = side == 0 ? s.kind1 : s.kind2;
            auto& en = side == 0 ? s.end1 : s.end2;
            for (size_t i = 0; i < dl.size(); i++) {
                const auto& di = m.cache.dof_info[dl[i]];
                const int off = dl[i] - m.jnt_dofadr.data<int>()[di.jnt_idx];
                kd.push_back(di.jnt_type == (int)JointType::BALL || (di.jnt_type == (int)JointType::FREE && off >= 3) ? 1 : (di.jnt_type == (int)JointType::FREE ? 2 : 0));
                int e = (int)i;
                while (e + 1 < (int)dl.size() && m.cache.dof_info[dl[e + 1]].body_id == di.body_id) e++;
                en.push_back(e);
            }
        }
        float row[mkx_kernels::EQ_CW_STRIDE] = {};
        const float* a_b1 = s.weld ? &e.data[3] : &e.data[0];
        const float* a_b2 = s.weld ? &e.data[0] : &e.data[3];
        for (int k = 0; k < 3; k++) { row[k] = a_b1[k]; row[3 + k] = a_b2[k]; }
        for (int k = 0; k < 4; k++) row[6 + k] = s.weld ? e.data[6 + k] : (k == 0 ? 1.0f : 0.0f);
        row[10] = s.weld ? e.data[10] : 1.0f;
        row[11] = e.solref[0]; row[12] = e.solref[1];
        for (int k = 0; k < 5; k++) row[13 + k] = e.solimp[k];
        row[18] = biw[s.b1 * 2] + biw[s.b2 * 2];
        row[19] = biw[s.b1 * 2 + 1] + biw[s.b2 * 2 + 1];
        tab.insert(tab.end(), row, row + mkx_kernels::EQ_CW_STRIDE);
        specs.push_back(std::move(s));
    }
    return specs;
}

// DOF摩擦損失(frictionloss)拘束の静的テーブル(1dofあたり10float): dof, frictionloss, solref(2), solimp(5), invweight。
static std::vector<float> build_solver_friction_table(const Model& m, int& n_out) {
    std::vector<float> tab;
    n_out = 0;
    if ((m.opt.disableflags & DisableBit::FRICTIONLOSS) || m.dof_frictionloss.size() == 0) return tab;
    mx::eval(m.dof_frictionloss, m.dof_invweight0, m.dof_solref, m.dof_solimp);
    auto fl = m.dof_frictionloss.data<float>();
    auto iw = m.dof_invweight0.data<float>();
    auto sr = m.dof_solref.data<float>();
    auto si = m.dof_solimp.data<float>();
    for (int i = 0; i < m.nv; i++) {
        if (fl[i] <= 0.0f) continue;
        tab.push_back((float)i);
        tab.push_back(fl[i]);
        tab.push_back(sr[i*2]);
        tab.push_back(sr[i*2+1]);
        for (int k = 0; k < 5; k++) tab.push_back(si[i*5+k]);
        tab.push_back(iw[i]);
        n_out++;
    }
    return tab;
}

// tendonのlimit拘束テーブル(1tendon 13float): tendon, 0, lo, hi, margin, solref(2), solimp(5), invweight。
static std::vector<float> build_tendon_limit_table(const Model& m, int& n_out) {
    std::vector<float> tab;
    n_out = 0;
    if ((m.opt.disableflags & DisableBit::LIMIT) || m.ntendon == 0) return tab;
    mx::eval(m.tendon_limited, m.tendon_range, m.tendon_margin, m.tendon_solref_lim, m.tendon_solimp_lim, m.tendon_invweight0);
    auto limited = m.tendon_limited.data<uint8_t>();
    auto range = m.tendon_range.data<float>();
    auto margin = m.tendon_margin.data<float>();
    auto sref = m.tendon_solref_lim.data<float>();
    auto simp = m.tendon_solimp_lim.data<float>();
    auto iw = m.tendon_invweight0.data<float>();
    for (int t = 0; t < m.ntendon; t++) {
        if (!limited[t]) continue;
        tab.push_back((float)t);
        tab.push_back(0.0f);
        tab.push_back(range[t*2]);
        tab.push_back(range[t*2+1]);
        tab.push_back(margin[t]);
        for (int k = 0; k < 2; k++) tab.push_back(sref[t*2+k]);
        for (int k = 0; k < 5; k++) tab.push_back(simp[t*5+k]);
        tab.push_back(iw[t]);
        n_out++;
    }
    return tab;
}

// tendonのfrictionloss拘束テーブル(1tendon 10float): tendon, frictionloss, solref(2), solimp(5), invweight。
static std::vector<float> build_tendon_friction_table(const Model& m, int& n_out) {
    std::vector<float> tab;
    n_out = 0;
    if ((m.opt.disableflags & DisableBit::FRICTIONLOSS) || m.ntendon == 0) return tab;
    mx::eval(m.tendon_frictionloss, m.tendon_solref_fri, m.tendon_solimp_fri, m.tendon_invweight0);
    auto fl = m.tendon_frictionloss.data<float>();
    auto sref = m.tendon_solref_fri.data<float>();
    auto simp = m.tendon_solimp_fri.data<float>();
    auto iw = m.tendon_invweight0.data<float>();
    for (int t = 0; t < m.ntendon; t++) {
        if (fl[t] <= 0.0f) continue;
        tab.push_back((float)t);
        tab.push_back(fl[t]);
        for (int k = 0; k < 2; k++) tab.push_back(sref[t*2+k]);
        for (int k = 0; k < 5; k++) tab.push_back(simp[t*5+k]);
        tab.push_back(iw[t]);
        n_out++;
    }
    return tab;
}

MJMLX_NO_VECTORIZE static mx::array build_solver_pair_props(const Model& m) {
    m.init_cache();
    const auto& c = m.cache;
    int npairs = (int)c.collision_pairs.size();
    std::vector<float> data(npairs * 18, 0.0f);
    for (int p = 0; p < npairs; p++) {
        const auto& cp = c.collision_pairs[p];
        data[p*18+0] = (float)cp.body1;
        data[p*18+1] = (float)cp.body2;
        data[p*18+2] = (float)cp.condim;
        data[p*18+3] = cp.margin - cp.gap;  // includemargin: dist < includemarginで拘束行を作り、拘束のposは dist - includemargin
        for (int k = 0; k < 5; k++) data[p*18+4+k] = cp.friction[k];
        data[p*18+9] = cp.solref[0];
        data[p*18+10] = cp.solref[1];
        for (int k = 0; k < 5; k++) data[p*18+11+k] = cp.solimp[k];
        data[p*18+16] = cp.invweight_t;
        data[p*18+17] = cp.invweight_r;
    }
    data.insert(data.end(), m.flex.pair_props.begin(), m.flex.pair_props.end());  // flexペアはrigidペアの後ろ(pair番号 = npairs + flexペア番号)
    return mx::array(data.data(), {(int)data.size()}, mx::float32);
}

// Build body_dof_masks buffer (nb × nv flat)
static mx::array build_body_dof_masks(const Model& m) {
    m.init_cache();
    int nb = m.nbody, nv = m.nv;
    std::vector<float> data(nb * nv, 0.0f);
    for (int b = 0; b < nb; b++) {
        mx::eval(m.cache.body_dof_masks[b]);
        auto ptr = m.cache.body_dof_masks[b].data<float>();
        for (int d = 0; d < nv; d++) data[b * nv + d] = ptr[d];
    }
    return mx::array(data.data(), {nb * nv}, mx::float32);
}


// 衝突判定を1env=Wスレッドで並列に回す(ペア表をレーンへ飛び飛びに割当て、接触はレーン順に詰める)。hfield/sleepなしのみ。
static bool broadphase_requested() { return g_auto_fast; }
// islandソルバ: 木の表 [木ごと(d0,d1,ブロックのoffset)] + [bodyごとの木番号(-1=静止)] + [dofごとの木番号]。木のdof数が多すぎるときはok=false。
static bool solver_island_requested() { return g_auto_fast; }
static std::vector<float> build_island_tab(const Model& m, const std::vector<float>& dof_tab, mkx_kernels::IslandShape& sh, bool* ok) {
    const int nv = m.nv, nb = m.nbody;
    std::vector<int> tree_of_dof(nv, -1);
    std::vector<float> tab;
    int nt = 0, nd = 0;
    for (int d = 0; d < nv;) {
        const int d0 = (int)dof_tab[d * 3], d1 = (int)dof_tab[d * 3 + 1];
        tab.push_back((float)d0); tab.push_back((float)d1); tab.push_back(dof_tab[d * 3 + 2]);
        for (int k = d0; k < d1; k++) tree_of_dof[k] = nt;
        nd = std::max(nd, d1 - d0);
        nt++;
        d = d1;
    }
    m.init_cache();
    for (int b = 0; b < nb; b++) {
        mx::eval(m.cache.body_dof_masks[b]);
        const float* mk = m.cache.body_dof_masks[b].data<float>();
        int t = -1;
        for (int d = 0; d < nv; d++) if (mk[d] > 0.5f) { t = tree_of_dof[d]; break; }
        tab.push_back((float)t);
    }
    for (int d = 0; d < nv; d++) tab.push_back((float)tree_of_dof[d]);
    sh.nt = nt; sh.nd = nd;
    *ok = nd <= mkx_kernels::ISL_ND_MAX && nd > 0;
    sh.nd = (nd + 7) & ~7;  // 記録の行をvec4で読み書きするため8の倍数にそろえる(余りは0。Jはfp16で8個=vec4 1本にパックする)
    return tab;
}

// MJMLX_SOLVER_SPARSE=1: ソルバのヤコビアンを(列番号,値)のリストで持つ。MJMLX_TREE_PAR=1,MJMLX_BLOCK_M=1が前提(満たさない・モデルが対応しないときは警告して従来経路)。


// Build body_rootid buffer
static mx::array build_body_rootid(const Model& m) {
    m.init_cache();
    int nb = m.nbody;
    std::vector<float> data(nb);
    for (int b = 0; b < nb; b++) data[b] = (float)m.cache.body_rootid_vec[b];
    return mx::array(data.data(), {nb}, mx::float32);
}

// ── Context: GPU kernels + model constants ─────────────────────────────────

using KernelFn = mkx::fast::Kernel<>;

struct BatchedStepContext {
    mkx_kernels::SolverLimits limits{128, 256, 30};  // 1envあたりの接触数・拘束行数の上限とCG回数
    // sleep(物体を止めて衝突・拘束の計算から外す)。sleep_slots=0なら無効で、カーネルもstepの入出力も従来のまま。
    int sleep_slots = 0, sleep_steps = 25;
    float sleep_tol = 0.0f;
    std::vector<int> sleep_geom_slot;                // geomごとの種別(>=0: 眠れる物体の番号、-1: 常に起きている、-2: 静止物)
    std::vector<std::pair<int, int>> sleep_dofs;     // 眠れる物体ごとの(qposの先頭, dofの先頭)
    std::optional<KernelFn> sleep_kernel;
    // MJMLX_SLEEP_SKIP: 眠った木の計算を飛ばす。on=trueのときkin/forward/euler/衝突カーネルは眠り状態の入力を持つ(眠っていなければ全部計算するので結果は同じ)
    mkx_kernels::SleepSkip skip;
    mx::array skip_bslot = mx::zeros({1});           // bodyごとの眠れる物体の番号(なければ-1)
    std::vector<int> skip_slot_of_dof;               // dof先頭 -> 眠れる物体の番号(-1なら眠れない)
    std::shared_ptr<EnvRand> er;  // nullptrならランダム化なし(カーネルは従来のまま)
    std::shared_ptr<EqToggle> et;  // nullptrなら等式のenv別on/offなし(カーネルは従来のまま)
    bool eq_toggle_in_kernel = false;  // 実際にsolverカーネルがeq_active入力を持つ(等式行が1本以上ある時)
    std::shared_ptr<MocapBuf> mocap;  // nullptrならmocapなし(運動学カーネルは従来のまま)
    std::optional<KernelFn> kin_kernel;
    std::optional<KernelFn> euler_kernel;
    std::optional<KernelFn> euler_devmem_kernel;
    std::vector<KernelFn> rk4_advance;  // RK4のみ(空ならEuler等): 段1..3と最終のqpos,qvel前進(mj_integratePos相当)。係数(A/B)はkernelごとのコンパイル時定数
    std::optional<KernelFn> euler_acc_kernel;  // solverのqaccをそのまま積分する軽量版(コレスキーをやり直さない)
    std::optional<KernelFn> forward_kernel;
    std::optional<KernelFn> flex_coll_kernel;  // flex x geom 接触(flexに接触ペアがある時だけ作る)
    int flex_nrigid_pairs = 0;
    mx::array flex_edge_tab = mx::array({});
    int flex_fe_rows = 0;
    std::optional<KernelFn> flex_kernel;  // flexの弾性力をqfrc_smoothへ足す(flexが無ければ作らない)
    mx::array flex_data = mx::array({});
    bool uses_devmem_euler = false;
    bool euler_uses_ten = false, euler_uses_ctrl = false;  // implicit/implicitfastでtendon経由のD(ten_out)/gain2(ctrl)をEulerカーネルに渡す(無ければ従来の5入力)
    bool uses_gpu_forward = false;
    // MJMLX_TREE_PAR=1: forward/eulerを木ごとに並列化(T>0なら有効。dispatchは1env=1ワークグループ、1スレッド=1本の木)
    int fwd_tree_T = 0, euler_tree_T = 0;
    int block_m_size = 0;  // >0: 質量行列を木ごとのブロックで持つ(1envあたりの要素数)。0は密なnv x nv
    mx::array block_m_dof_tab = mx::zeros({1}), block_m_idx = mx::zeros({1}, mx::int32);  // ソルバ用のdofごとの表 / ブロック->密の変換(inverse dynamics用)
    mx::array fwd_tree_tab = mx::zeros({1}), euler_tree_tab = mx::zeros({1});

    mx::array body_parentid = mx::zeros({1}, mx::int32);
    mx::array body_pos = mx::zeros({1});
    mx::array body_quat = mx::zeros({1});
    mx::array body_ipos = mx::zeros({1});
    mx::array body_iquat = mx::zeros({1});
    mx::array body_jntadr = mx::zeros({1}, mx::int32);
    mx::array body_jntnum = mx::zeros({1}, mx::int32);
    mx::array jnt_type_arr = mx::zeros({1}, mx::int32);
    mx::array jnt_qposadr_arr = mx::zeros({1}, mx::int32);
    mx::array jnt_pos_arr = mx::zeros({1});
    mx::array jnt_axis_arr = mx::zeros({1});
    mx::array qpos0 = mx::zeros({1});
    mx::array geom_bodyid_arr = mx::zeros({1}, mx::int32);
    mx::array geom_pos_arr = mx::zeros({1});
    mx::array geom_quat_arr = mx::zeros({1});

    // Forward kernel model constants
    mx::array make_m_mask = mx::zeros({1});
    mx::array act_moment = mx::zeros({1});
    int fwd_scratch_per_env = 0;
    bool fwd_site_xpos = false;  // forwardカーネルがSITE/SLIDERCRANK用のxposを別入力で要る
    mkx_kernels::TendonHost ten;  // tendonが無ければnten=0(GLSLは従来と同一)
    mx::array ten_lim_tab = mx::zeros({1});
    mx::array ten_fric_tab = mx::zeros({1});
    int solver_ntlim = 0, solver_ntfl = 0;
    mx::array solver_eq_tab = mx::zeros({1});
    int solver_neq = 0, solver_nteq = 0;
    std::vector<mkx_kernels::EqCwSpec> solver_cw;  // connect/weld(無ければ空: 生成GLSLは従来と同一)
    mx::array solver_cw_tab = mx::zeros({1});

    // Collision kernel
    std::optional<KernelFn> collision_kernel;
    bool uses_gpu_collision = false;
    mx::array zero_con = mx::zeros({1}), zero_cnt = mx::zeros({1});  // contact無効でソルバだけ走るときに渡す空の接触バッファ
    mx::array coll_pair_data = mx::zeros({1});
    mx::array coll_hf_data = mx::zeros({1});  // hfield標高(hfieldがあるモデルだけ衝突カーネルに渡す)
    bool coll_has_hfield = false;
    mx::array coll_mesh_verts = mx::zeros({1});
    mx::array coll_sdf_info = mx::zeros({1});
    mx::array coll_sdf_grid = mx::zeros({1});
    mx::array coll_mesh_vertadr = mx::zeros({1});
    mx::array coll_mesh_vertnum = mx::zeros({1});
    mx::array coll_geom_dataid = mx::zeros({1});
    mx::array coll_geom_size = mx::zeros({1});
    int num_collision_pairs = 0;

    // Solver kernel
    std::optional<KernelFn> solver_kernel;
    std::optional<KernelFn> cfrc_ext_kernel;
    bool uses_gpu_solver = false;
    bool solver_warmstart = false;  // 前stepのqaccをsolverの初期値候補にする(カーネル生成時に決まる。無効ならGLSL/バッファとも従来と同じ)
    bool cfrc_wrench = false;  // cfrc_extに摩擦力とトルクを含める(solverが接触ごとの6Dを書く)
    mx::array solver_pair_props = mx::zeros({1});
    mx::array solver_body_dof_masks = mx::zeros({1});
    mx::array solver_body_rootid = mx::zeros({1});
    mx::array solver_limit_tab = mx::zeros({1});
    mx::array solver_fric_tab = mx::zeros({1});
    int solver_nlim = 0;
    int solver_nblim = 0;  // ball関節のlimit本数(lim_tabのhinge/slide行の後ろ)
    int solver_nfl = 0;
    int solver_scratch_size = 0;
    // MJMLX_SLEEP_VRAM_FIX=1: solverのscratch出力は誰も使わず、出力ノードが先に破棄されると永続バッファに割り当たらずstepごとに一時確保(解放はsyncまで遅延)になる。
    // 出力を握って永続バッファを使い回し、VRAMを「同期間隔のstep数 x scratch」から「scratch 1つ」にする。
    bool keep_scratch = false;
    std::vector<mx::array> keep_alive;
    int coll_par_W = 0, coll_par_cap = 24;  // MJMLX_BROADPHASE=1: 衝突のレーン数と1レーンの接触上限
    bool solver_island = false;  // MJMLX_SOLVER_ISLAND=1: 木ごとのブロックGauss-Seidelソルバ
    int island_W = 64;
    mx::array island_tab = mx::zeros({1});
    bool solver_sparse = false;  // 疎リスト版solver(現在は自動では使わない)
    mx::array solver_pair_dofs = mx::zeros({1});

    int nbody = 0, njnt = 0, nq = 0, nv = 0, nu = 0, ngeom = 0;
};

// 運動学カーネルの入力(mocapがあるモデルだけ末尾にmocap配列を足す)
static std::vector<mx::array> kin_inputs(const BatchedStepContext& c, const mx::array& qpos_flat, const mx::array& skip_sleep) {
    std::vector<mx::array> v = {c.body_parentid, c.body_pos, c.body_quat, c.body_ipos, c.body_iquat, c.body_jntadr, c.body_jntnum,
        c.jnt_type_arr, c.jnt_qposadr_arr, c.jnt_pos_arr, c.jnt_axis_arr, c.qpos0, c.geom_bodyid_arr, c.geom_pos_arr, c.geom_quat_arr, qpos_flat};
    if (c.mocap) v.push_back(c.mocap->arr);
    if (c.skip.on) { v.push_back(c.skip_bslot); v.push_back(skip_sleep); }
    return v;
}

static std::shared_ptr<BatchedStepContext> build_context(const Model& m, int solver_iters_override = 0, std::shared_ptr<EnvRand> er = nullptr, std::shared_ptr<MocapBuf> mocap = nullptr, bool cfrc_wrench = false, std::shared_ptr<EqToggle> et = nullptr, mkx_kernels::SolverLimits limits = {128, 256, 30}, float sleep_tol = 0.0f, int sleep_steps = 25, bool legacy = false) {
    auto ctx = std::make_shared<BatchedStepContext>();
    ctx->limits = limits;
    g_auto_fast = false;
    if (!legacy && (int)m.cache.free_joints.size() >= kAutoFastMinFree && !m.has_sdf && !m.flex.on && m.ntendon == 0 && !er && !et && !build_fluid_host(m).on) {
        const ForwardHostConsts fc0 = extract_forward_host_consts(m);
        g_auto_fast = fc0.act_lim.muscle.empty() && fc0.act_lim.site.empty();
    }
    g_flex_fast = !g_auto_fast && !legacy && m.flex.on && m.nv > 32 && !getenv("MJMLX_FLEX_NOFAST") && !m.has_sdf && m.ntendon == 0 && !er && !et && !build_fluid_host(m).on;
    ctx->limits.fast = (mkx_kernels::solver_fast_default((int)m.cache.free_joints.size()) || g_auto_fast || (g_flex_fast && m.nv > kFlexSolverFastMinNv)) && !mkx_kernels::solver_use_shared(m.nv);
    if (g_flex_fast && ctx->limits.fast) ctx->limits.cg_tol = 1e-5f;
    ctx->er = er;
    ctx->mocap = mocap;
    ctx->et = et;
    ctx->nbody = m.nbody;
    ctx->njnt = m.njnt;
    ctx->nq = m.nq;
    ctx->nv = m.nv;
    ctx->nu = m.nu;
    ctx->ngeom = m.ngeom;

    ctx->body_parentid = mx::astype(m.body_parentid, mx::int32);
    ctx->body_pos = mx::astype(mx::flatten(m.body_pos), mx::float32);
    ctx->body_quat = mx::astype(mx::flatten(m.body_quat), mx::float32);
    ctx->body_ipos = mx::astype(mx::flatten(m.body_ipos), mx::float32);
    ctx->body_iquat = mx::astype(mx::flatten(m.body_iquat), mx::float32);
    ctx->body_jntadr = mx::astype(m.body_jntadr, mx::int32);
    ctx->body_jntnum = mx::astype(m.body_jntnum, mx::int32);
    ctx->jnt_type_arr = mx::astype(m.jnt_type, mx::int32);
    ctx->jnt_qposadr_arr = mx::astype(m.jnt_qposadr, mx::int32);
    ctx->jnt_pos_arr = (m.njnt > 0)
        ? mx::astype(mx::flatten(m.jnt_pos), mx::float32) : mx::zeros({1});
    ctx->jnt_axis_arr = (m.njnt > 0)
        ? mx::astype(mx::flatten(m.jnt_axis), mx::float32) : mx::zeros({1});
    ctx->qpos0 = mx::astype(mx::flatten(m.qpos0), mx::float32);
    ctx->geom_bodyid_arr = (m.ngeom > 0)
        ? mx::astype(m.geom_bodyid, mx::int32) : mx::zeros({1}, mx::int32);
    ctx->geom_pos_arr = (m.ngeom > 0)
        ? mx::astype(mx::flatten(m.geom_pos), mx::float32) : mx::zeros({1});
    ctx->geom_quat_arr = (m.ngeom > 0)
        ? mx::astype(mx::flatten(m.geom_quat), mx::float32) : mx::zeros({1});

    mx::eval(ctx->body_parentid); mx::eval(ctx->body_pos); mx::eval(ctx->body_quat);
    mx::eval(ctx->body_ipos); mx::eval(ctx->body_iquat);
    mx::eval(ctx->body_jntadr); mx::eval(ctx->body_jntnum);
    mx::eval(ctx->jnt_type_arr); mx::eval(ctx->jnt_qposadr_arr);
    mx::eval(ctx->jnt_pos_arr); mx::eval(ctx->jnt_axis_arr);
    mx::eval(ctx->qpos0); mx::eval(ctx->geom_bodyid_arr);
    mx::eval(ctx->geom_pos_arr); mx::eval(ctx->geom_quat_arr);

    // Build kinematics kernel
    // DECISION: GPU kernel stack memory is limited (~24KB per thread). The kinematics
    // kernel needs ~7 floats per body (pos, quat) as working storage. If nbody is too
    // large, we skip the GPU kernel and fall back to the scalar CPU path.
    // MJMLX_SLEEP_SKIP=1: 眠れる物体の番号を先に決める(kin/forward/eulerのカーネルが眠り状態を読むため)
    if (sleep_tol > 0.0f && !m.cache.free_joints.empty() && m.opt.integrator != IntegratorType::RK4 && sleep_skip_enabled()) {
        std::vector<std::pair<int, int>> dofs;
        std::vector<int> slot_of;
        compute_sleep_slots(m, dofs, slot_of);
        if (!dofs.empty()) {
            ctx->skip = {true, (int)dofs.size(), std::max(sleep_steps, 1)};
            ctx->skip_slot_of_dof.assign(m.nv, -1);
            for (size_t k = 0; k < dofs.size(); k++) ctx->skip_slot_of_dof[dofs[k].second] = (int)k;
            std::vector<float> bs(m.nbody);
            for (int b = 0; b < m.nbody; b++) bs[b] = (float)slot_of[m.cache.body_rootid_vec[b]];
            ctx->skip_bslot = mx::array(bs.data(), {m.nbody}, mx::float32);
            mx::eval(ctx->skip_bslot);
        }
    }
    const mkx_kernels::SleepSkip* skp = ctx->skip.on ? &ctx->skip : nullptr;
    int stack_bytes = m.nbody * 7 * 4;
    if (stack_bytes <= 24000) {
        ctx->kin_kernel = mkx_kernels::make_kinematics_kernel(m.nbody, m.njnt, m.nq, m.ngeom, mocap ? mocap->body : std::vector<int>{}, skp);
    }

    // Extract joint integration plan (shared by both euler kernel variants)
    mx::eval(m.jnt_type); mx::eval(m.jnt_qposadr); mx::eval(m.jnt_dofadr);
    mx::eval(m.dof_damping);
    auto jt_ptr = m.jnt_type.data<int32_t>();
    auto qa_ptr = m.jnt_qposadr.data<int32_t>();
    auto da_ptr = m.jnt_dofadr.data<int32_t>();

    std::vector<int> s_qa, s_da;
    std::vector<std::pair<int,int>> fj, bj;
    for (int j = 0; j < m.njnt; j++) {
        int jt = jt_ptr[j], qa = qa_ptr[j], da = da_ptr[j];
        if (jt == (int)JointType::HINGE || jt == (int)JointType::SLIDE) {
            s_qa.push_back(qa); s_da.push_back(da);
        } else if (jt == (int)JointType::FREE) {
            fj.push_back({qa, da});
        } else if (jt == (int)JointType::BALL) {
            bj.push_back({qa, da});
        }
    }

    auto damp_ptr = m.dof_damping.data<float>();
    std::vector<float> damp_vals(damp_ptr, damp_ptr + m.nv);
    std::vector<float> damp_joint = damp_vals;  // 関節damping分だけ(env別倍率の対象。actuator速度項は含まない)
    // MuJoCoのEulerは関節dampingだけを陰的に扱い、`eulerdamp`を無効にした模型(Go2など)ではそれも陽的になる。CPUと挙動を合わせるため、
    // Eulerかつeulerdamp無効のときは陰的dampingを入れない。implicit/implicitfastはactuatorの速度項も含めて陰的に扱う(下のブロック)。
    const bool integ_implicit = (m.opt.integrator == IntegratorType::IMPLICIT || m.opt.integrator == IntegratorType::IMPLICITFAST);
    const bool is_rk4 = (m.opt.integrator == IntegratorType::RK4);
    // RK4は陽的(mj_RungeKuttaは陰的dampingを使わない)なので、euler系カーネルのqaccをそのまま各段の加速度として使えるよう陰的dampingは入れない。
    const bool euler_damp_off = ((m.opt.integrator == IntegratorType::EULER) && (m.opt.disableflags & DisableBit::EULERDAMP)) || is_rk4;
    const bool damper_off = m.opt.disableflags & DisableBit::DAMPER;  // MuJoCoのmj_EulerSkipも damper無効なら陰的dampingを使わない
    if (damper_off) { std::fill(damp_vals.begin(), damp_vals.end(), 0.0f); std::fill(damp_joint.begin(), damp_joint.end(), 0.0f); }
    if (euler_damp_off) { std::fill(damp_vals.begin(), damp_vals.end(), 0.0f); std::fill(damp_joint.begin(), damp_joint.end(), 0.0f); }

    // mujoco本家のimplicit/implicitfast(mj_implicitSkip https://github.com/google-deepmind/mujoco/blob/71d430c71f8593a977136485e81314ec19a66e7e/src/engine/engine_forward.c#L1799)は (M - h*D) qacc = qfrc_smooth + qfrc_constraint を解く。
    // D = d(qfrc_smooth)/d(qvel) = -diag(dof_damping) - sum_t damping_t J_t J_t^T + sum_a (bias_vel_a + gain_vel_a*ctrl_a) m_a m_a^T (m_a = gear*J_tendon または gear*e_dof。mjd_passive_vel / mjd_actuator_vel)。
    // 対角分(関節damping、JOINT transmissionのbias_vel)はdof_dampingと同じ機構に畳み込む(従来のGLSLと同一)。tendon経由の分とgain2(ctrl依存)の分はImplicitDense(dense D)で実行時に足す。
    // 未対応: Coriolis微分(mjd_rne_vel。implicitのみ。implicitfastはMuJoCoも省略)、SITE/SLIDERCRANK transmission、muscle gain、fluid受動力、forcerange飽和時の微分0化。
    auto idd = std::make_shared<mkx_kernels::ImplicitDense>();
    if (integ_implicit) {
        idd->nu = m.nu;
        idd->nten = m.ntendon;
        idd->ctrl_limited.assign(std::max(m.nu, 1), 0);
        idd->ctrl_lo.assign(std::max(m.nu, 1), 0.0f);
        idd->ctrl_hi.assign(std::max(m.nu, 1), 0.0f);
        std::vector<mkx_kernels::ImplicitDense::Ten> tens(m.ntendon);
        std::vector<char> ten_used(m.ntendon, 0);
        if (m.ntendon > 0) {
            auto th = build_tendon_host(m);
            for (int t = 0; t < m.ntendon; t++) {
                tens[t].t = t;
                tens[t].c0 = th.damping[t];
                if (th.damping[t] != 0.0f) ten_used[t] = 1;
                const int adr = th.adr[t], num = th.num[t];
                if (th.wtype[adr] == mkx_kernels::TW_JOINT)  // 固定tendon: Jの非零はwrapしている関節のdofだけ
                    for (int j = 0; j < num; j++) tens[t].dofs.push_back(th.jnt_dofadr[th.wobj[adr + j]]);
            }
        }
        if (m.nu > 0 && m.actuator_biastype.size() > 0 && !(m.opt.disableflags & DisableBit::ACTUATION)) {
            mx::eval(m.actuator_biastype, m.actuator_biasprm, m.actuator_gaintype, m.actuator_gainprm,
                     m.actuator_trntype, m.actuator_trnid, m.actuator_gear, m.actuator_ctrllimited, m.actuator_ctrlrange);
            auto biastype_ptr = m.actuator_biastype.data<int32_t>();
            auto biasprm_ptr = m.actuator_biasprm.data<float>();
            auto gaintype_ptr = m.actuator_gaintype.data<int32_t>();
            auto gainprm_ptr = m.actuator_gainprm.data<float>();
            auto atrntype_ptr = m.actuator_trntype.data<int32_t>();
            auto atrnid_ptr = m.actuator_trnid.data<int32_t>();
            auto agear_ptr = m.actuator_gear.data<float>();
            auto clim_ptr = m.actuator_ctrllimited.data<int32_t>();
            auto crange_ptr = m.actuator_ctrlrange.data<float>();
            int bias_ncol = (int)m.actuator_biasprm.shape(1);
            int gain_ncol = (int)m.actuator_gainprm.shape(1);
            int gear_ncol = (int)m.actuator_gear.shape(1);
            for (int ai = 0; ai < m.nu; ai++) {
                int trnt = atrntype_ptr[ai];
                if (trnt != 0 && trnt != 1 && trnt != 3) continue;  // JOINT/JOINTINPARENT/TENDON以外(SITE等)は対象外
                int tid = atrnid_ptr[ai * 2];
                if (trnt == 3 ? (tid < 0 || tid >= m.ntendon) : (tid < 0 || tid >= m.njnt)) continue;
                float bias_vel = (biastype_ptr[ai] == 1) ? biasprm_ptr[ai * bias_ncol + 2] : 0.0f;  // 1=AFFINE
                float gain_vel = (gaintype_ptr[ai] == 1) ? gainprm_ptr[ai * gain_ncol + 2] : 0.0f;   // 1=AFFINE
                if (bias_vel == 0.0f && gain_vel == 0.0f) continue;
                float gear = agear_ptr[ai * gear_ncol];
                float g2 = gear * gear;
                if (gain_vel != 0.0f) {  // ctrlでクランプした値を使う(mjd_actuator_velと同じ)
                    idd->ctrl_limited[ai] = clim_ptr[ai] != 0;
                    idd->ctrl_lo[ai] = crange_ptr[ai * 2]; idd->ctrl_hi[ai] = crange_ptr[ai * 2 + 1];
                }
                if (trnt == 3) {
                    tens[tid].c0 += -bias_vel * g2;
                    if (gain_vel != 0.0f) tens[tid].ck.push_back({ai, -gain_vel * g2});
                    ten_used[tid] = 1;
                } else {
                    int da = da_ptr[tid];
                    damp_vals[da] += -bias_vel * g2;
                    if (gain_vel != 0.0f) idd->diags.push_back({da, {{ai, -gain_vel * g2}}});
                }
            }
        }
        for (int t = 0; t < m.ntendon; t++) if (ten_used[t] && (tens[t].c0 != 0.0f || !tens[t].ck.empty())) idd->tens.push_back(tens[t]);
    }

    const bool rand_damp = er && (er->flags & mkx_kernels::DR_DAMPING);
    ctx->euler_uses_ten = idd->uses_ten();
    ctx->euler_uses_ctrl = idd->uses_ctrl();

    // Build Euler kernel — two tiers:
    //   nv ≤ 80:   thread-local kernel (fastest, everything in registers/stack)
    //   nv ≤ 2048: device-memory kernel (L in global GPU memory, vectors thread-local)
    mkx_kernels::EulerTree E_tree;
    std::function<void(const std::vector<int>&)> euler_block_rebuild;  // 木ごと並列のeulerをブロック版の質量行列に作り直す(forward側が決まってから呼ぶ)
    int euler_stack = 2 * m.nv * m.nv + 4 * m.nv + m.nq;
    if (!tree_par_enabled() && euler_stack * 4 <= 24000 && m.nv <= 80) {  // 自動の高速経路(木ごと並列)は小さいnvでもdevmem側の木ごとeulerを使う(ブロックMとislandに必要)
        ctx->euler_kernel = mkx_kernels::make_euler_kernel(m.nv, m.nq, m.opt.timestep, s_qa, s_da, fj, bj, damp_vals, rand_damp ? &damp_joint : nullptr, idd->empty() ? nullptr : idd.get());
        // 陰的なdamping/actuator速度項が無ければEulerの加速度は M^-1(qfrc_smooth+qfrc_constraint) でsolverのqaccと同じ。solverは収束許容まで解いているので再計算を省く
        bool no_implicit = idd->empty() && std::all_of(damp_vals.begin(), damp_vals.end(), [](float v) { return v == 0.0f; });
        if (no_implicit && mkx_kernels::solver_use_shared(m.nv) && !getenv("MJMLX_EULER_EXACT"))
            ctx->euler_acc_kernel = mkx_kernels::make_euler_from_qacc_kernel(m.nv, m.nq, m.opt.timestep, s_qa, s_da, fj, bj);
    } else if (m.nv <= EULER_DEVMEM_MAX_NV) {
        // 質量行列は木ごとのブロック対角なので、各dofの木の先頭dofを行の最初の非零列にする(陰的なtendon項は木をまたいで結合するので、その場合は実行時に調べる)。
        std::vector<int> fz_static;
        if (idd->tens.empty()) {
            mx::eval(m.dof_parentid);
            const int* par = m.dof_parentid.data<int>();
            fz_static.assign(m.nv, 0);
            for (int i = 0; i < m.nv; i++) fz_static[i] = par[i] < 0 ? i : fz_static[par[i]];
        }
        ctx->euler_devmem_kernel = mkx_kernels::make_euler_devmem_kernel(m.nv, m.nq, m.opt.timestep, s_qa, s_da, fj, bj, damp_vals, rand_damp ? &damp_joint : nullptr, idd->empty() ? nullptr : idd.get(), fz_static.empty() ? nullptr : &fz_static);
        if (tree_par_enabled() && !is_rk4 && idd->tens.empty()) {
            mx::eval(m.dof_parentid);
            E_tree = mkx_kernels::build_euler_tree(m.nv, std::vector<int>(m.dof_parentid.data<int>(), m.dof_parentid.data<int>() + m.nv), s_qa, s_da, fj, bj, damp_vals, rand_damp ? &damp_joint : nullptr);
            if (E_tree.ok && E_tree.maxD <= 64 && E_tree.T <= 1024) {
                if (skp) {  // 木ごとの眠れる物体の番号をtableの末尾に足す(木のdof範囲がちょうど6のものだけ)
                    for (int t = 0; t < E_tree.T; t++) {
                        const int d0 = (int)E_tree.table[t * 5], d1 = (int)E_tree.table[t * 5 + 1];
                        E_tree.table.push_back((float)(d1 - d0 == 6 ? ctx->skip_slot_of_dof[d0] : -1));
                    }
                }
                ctx->euler_devmem_kernel = mkx_kernels::make_euler_tree_kernel(E_tree, m.nv, m.nq, m.opt.timestep, s_qa, s_da, fj, bj, rand_damp ? &damp_joint : nullptr, idd->empty() ? nullptr : idd.get(), false, skp);
                ctx->euler_tree_T = E_tree.T;
                ctx->euler_tree_tab = mx::array(E_tree.table.data(), {(int)E_tree.table.size()}, mx::float32);
                mx::eval(ctx->euler_tree_tab);
                // 質量行列をブロックで持つときは、木のdof範囲が一致するforward側が決まってから、ブロック版のeulerカーネルに作り直す
                euler_block_rebuild = [&](const std::vector<int>& off) {
                    for (size_t t = 0; t < off.size(); t++) E_tree.table[t * 5 + 4] = static_cast<float>(off[t]);
                    ctx->euler_devmem_kernel = mkx_kernels::make_euler_tree_kernel(E_tree, m.nv, m.nq, m.opt.timestep, s_qa, s_da, fj, bj, rand_damp ? &damp_joint : nullptr, idd->empty() ? nullptr : idd.get(), true, skp);
                    ctx->euler_tree_tab = mx::array(E_tree.table.data(), {(int)E_tree.table.size()}, mx::float32);
                    mx::eval(ctx->euler_tree_tab);
                };
            }
        }
        ctx->uses_devmem_euler = true;
    }

    if (is_rk4) {
        // 係数: 段1..3は A={1/2,1/2,1}で直前の段のみ、最終は B={1/6,1/3,1/3,1/6}。
        const float C[4][4] = {{0.5f, 0, 0, 0}, {0, 0.5f, 0, 0}, {0, 0, 1.0f, 0}, {1.0f / 6, 1.0f / 3, 1.0f / 3, 1.0f / 6}};
        for (int k = 0; k < 4; k++) ctx->rk4_advance.push_back(mkx_kernels::make_rk4_advance_kernel(m.nv, m.nq, m.opt.timestep, C[k], C[k], s_qa, s_da, fj, bj));
    }

    // Build all-GLSL forward kernel whenever there's anything to collide (see ponytail note above the collision/solver gates below for why nv alone no longer excludes this path).
    {
        ctx->fwd_scratch_per_env = forward_scratch_per_env(m);
        if (m.nu > 0 && m.cache.act_moment_const.size() > 0) {
            ctx->act_moment = mx::astype(mx::flatten(m.cache.act_moment_const), mx::float32);
        } else {
            ctx->act_moment = mx::zeros({std::max(m.nv, 1)});
        }
        mx::eval(ctx->act_moment);

        ForwardHostConsts fc = extract_forward_host_consts(m);
        ctx->ten = build_tendon_host(m);
        const mkx_kernels::FluidHost fluid_host = build_fluid_host(m);
        // actuation無効: nu=0で生成するとアクチュエータ力のコード(gain/bias/clamp/muscle)は一切出ない(qfrc_actuator=0)
        const int fwd_nu = (m.opt.disableflags & DisableBit::ACTUATION) ? 0 : m.nu;
        const bool fwd_tree_ok = tree_par_enabled() && ctx->ten.nten == 0 && !fluid_host.on && fc.act_lim.muscle.empty() && fc.act_lim.site.empty() && !(er && (er->flags & mkx_kernels::DR_BASE) && !er->free_dof.empty()) && !(er && (er->flags & mkx_kernels::DR_TENDON_DAMPING));
        if (fwd_tree_ok) {
            auto L = mkx_kernels::build_tree_layout(m.nbody, m.nv, fc.body_parentid, fc.body_rootid, fc.dof_bodyid);
            if (L.ok && L.maxD <= 64 && L.maxB <= 64 && L.T <= 512) {
                // 質量行列をブロックで持てるのは、eulerも木ごと並列で、両者の木のdof範囲が一致するとき
                mkx_kernels::BlockMPlan bp;
                if (block_m_enabled() && ctx->euler_tree_T > 0 && euler_block_rebuild) {
                    bp = mkx_kernels::plan_block_m(L, E_tree, m.nv);
                    if (!bp.ok && getenv("MJMLX_PROF")) fprintf(stderr, "[prof] block_m: 木のdof範囲がforwardとeulerで一致せず密のまま\n");
                    if (bp.ok) {
                        euler_block_rebuild(bp.eul_off);
                        ctx->block_m_size = bp.mbs;
                        ctx->block_m_dof_tab = mx::array(bp.dof_tab.data(), {(int)bp.dof_tab.size()}, mx::float32);
                        // ブロック->密(inverse dynamics用): 密(i,j)のブロック内の要素番号。ブロック外は末尾の0を指す
                        std::vector<int> idx((size_t)m.nv * m.nv, bp.mbs);
                        for (int i = 0; i < m.nv; i++) {
                            const int d0 = (int)bp.dof_tab[i * 3], d1 = (int)bp.dof_tab[i * 3 + 1], bo = (int)bp.dof_tab[i * 3 + 2];
                            for (int j = d0; j < d1; j++) { const int a = i - d0, b = j - d0; idx[(size_t)i * m.nv + j] = bo + (a >= b ? a * (a + 1) / 2 + b : b * (b + 1) / 2 + a); }
                        }
                        ctx->block_m_idx = mx::array(idx.data(), {(int)idx.size()}, mx::int32);
                        mx::eval(ctx->block_m_dof_tab, ctx->block_m_idx);
                    }
                }
                ctx->fwd_tree_T = L.T;
                std::vector<int> fslot;
                if (skp) for (int t = 0; t < L.T; t++) fslot.push_back(L.d1[t] - L.d0[t] == 6 ? ctx->skip_slot_of_dof[L.d0[t]] : -1);
                auto tab = mkx_kernels::tree_forward_table(L, ctx->block_m_size > 0 ? &bp.fwd_off : nullptr, skp ? &fslot : nullptr);
                std::vector<float> ctab;  // 定数表はftabの後ろに載せる(定数配列のままだとスレッドごとのローカルメモリでVRAMが膨らむ)
                ctx->forward_kernel = mkx_kernels::make_forward_tree_kernel(L, m.nbody, m.nv, m.nq, fwd_nu, m.njnt, fc.gravity, fc.body_parentid, fc.body_mass, fc.body_inertia,
                    fc.dof_bodyid, fc.dof_parentid, fc.dof_damping, fc.dof_armature, fc.dof_stiffness, fc.dof_qposadr, fc.qpos_spring, fc.act_gain0, fc.act_bias0,
                    fc.dof_jtype, fc.dof_rotaxis, fc.dof_jid, fc.act_gain1, fc.act_gain2, fc.act_bias1, fc.act_bias2,
                    fc.act_gear, fc.act_qposadr, fc.act_dofadr, fc.body_gravcomp, er ? er->flags : 0, &fc.act_lim, ctx->block_m_size > 0, skp, &ctab, (int)tab.size());
                tab.insert(tab.end(), ctab.begin(), ctab.end());
                ctx->fwd_tree_tab = mx::array(tab.data(), {(int)tab.size()}, mx::float32);
                mx::eval(ctx->fwd_tree_tab);
            }
        }
        if (ctx->fwd_tree_T == 0)
        ctx->forward_kernel = mkx_kernels::make_forward_kernel(
            m.nbody, m.nv, m.nq, fwd_nu, m.njnt, m.opt.timestep, fc.gravity,
            fc.body_parentid, fc.body_rootid, fc.body_mass, fc.body_inertia,
            fc.dof_bodyid, fc.dof_parentid, fc.dof_damping, fc.dof_armature,
            fc.dof_stiffness, fc.dof_qposadr, fc.qpos_spring, fc.act_gain0, fc.act_bias0,
            fc.dof_jtype, fc.dof_rotaxis, fc.dof_jid, fc.body_dofs, fc.jnt_dofadr0,
            fc.act_gain1, fc.act_gain2, fc.act_bias1, fc.act_bias2,
            fc.act_gear, fc.act_qposadr, fc.act_dofadr, fc.body_gravcomp, ctx->ten.nten > 0 ? &ctx->ten : nullptr, er ? er->flags : 0, er ? er->free_dof : std::vector<int>{}, &fc.act_lim, fluid_host.on ? &fluid_host : nullptr);
        ctx->fwd_site_xpos = fwd_nu > 0 && !fc.act_lim.site.empty() && !ctx->ten.has_spatial;
        ctx->uses_gpu_forward = true;
        if (m.flex.on) {
            ctx->flex_kernel = mkx_kernels::make_flex_kernel(m.flex);
            ctx->flex_data = mx::array(m.flex.data.data(), {(int)std::max<size_t>(m.flex.data.size(), 1)}, mx::float32);
            mx::eval(ctx->flex_data);
        }
        if (tree_par_enabled() && getenv("MJMLX_PROF")) fprintf(stderr, "[prof] tree_par: forward trees=%d euler trees=%d (0=従来経路) block_m=%d(1envあたり要素数、0=密)\n", ctx->fwd_tree_T, ctx->euler_tree_T, ctx->block_m_size);
    }

    // disable flag: contactまたはconstraint無効なら衝突カーネルは作らず、(constraint無効なら)ソルバも作らない。
    const bool dis_constraint = m.opt.disableflags & DisableBit::CONSTRAINT;
    const bool dis_contact = (m.opt.disableflags & DisableBit::CONTACT) || dis_constraint;

    // Build collision kernel (replaces vmap collision) whenever there's anything to collide.
    if (m.cache.collision_pairs.size() > 0 && !dis_contact) {
        ctx->num_collision_pairs = (int)m.cache.collision_pairs.size();

        ctx->coll_pair_data = build_collision_pair_data(m);
        mx::eval(ctx->coll_pair_data);

        // Mesh vertex data
        ctx->coll_mesh_verts = mx::astype(mx::flatten(m.mesh_vert), mx::float32);
        ctx->coll_mesh_vertadr = mx::astype(mx::flatten(m.mesh_vertadr), mx::float32);
        ctx->coll_mesh_vertnum = mx::astype(mx::flatten(m.mesh_vertnum), mx::float32);
        ctx->coll_geom_dataid = mx::astype(mx::flatten(m.geom_dataid), mx::float32);
        ctx->coll_geom_size = mx::astype(mx::flatten(m.geom_size), mx::float32);
        if (m.has_sdf) {
            ctx->coll_sdf_info = m.geom_sdf_info;
            ctx->coll_sdf_grid = m.sdf_grid;
        }
        mx::eval(ctx->coll_sdf_info, ctx->coll_sdf_grid);
        mx::eval(ctx->coll_mesh_verts, ctx->coll_mesh_vertadr,
                 ctx->coll_mesh_vertnum, ctx->coll_geom_dataid, ctx->coll_geom_size);

        // hfieldを含むペアのうち sphere/capsule/box のものだけ専用経路で処理する(他は接触なし。validate_modelが警告)。hfieldが無ければnullptrのまま。
        mkx_kernels::HfieldHost hf_host;
        for (const auto& cp : m.cache.collision_pairs) if (cp.type1 == 1 || cp.type2 == 1) ctx->coll_has_hfield = true;
        if (ctx->coll_has_hfield) {
            mx::eval(m.hfield_nrow, m.hfield_ncol, m.hfield_adr, m.hfield_size, m.hfield_data, m.geom_dataid);
            const int* hn = m.hfield_nrow.data<int>(); const int* hc = m.hfield_ncol.data<int>(); const int* ha = m.hfield_adr.data<int>();
            const float* hs = m.hfield_size.data<float>();
            hf_host.nrow.assign(hn, hn + m.nhfield); hf_host.ncol.assign(hc, hc + m.nhfield); hf_host.adr.assign(ha, ha + m.nhfield);
            hf_host.size.assign(hs, hs + 4 * m.nhfield);
            const int* gdi = m.geom_dataid.data<int>();
            for (int p = 0; p < (int)m.cache.collision_pairs.size(); p++) {
                const auto& cp = m.cache.collision_pairs[p];
                if (cp.type1 == 1 && (cp.type2 == 2 || cp.type2 == 3 || cp.type2 == 6))
                    hf_host.pairs.push_back({cp.g1, cp.g2, cp.type2, p, gdi[cp.g1], cp.margin});
            }
            ctx->coll_hf_data = mx::astype(mx::flatten(m.hfield_data), mx::float32);
            mx::eval(ctx->coll_hf_data);
        }

        if (sleep_tol > 0.0f && !m.cache.free_joints.empty()) {
            // 眠れるのは、free jointが1つだけの木(ばらばらの物体)。ロボットは常に起きている。床や壁など自由度のない木は静止物として扱う。
            const auto& root = m.cache.body_rootid_vec;
            const auto& dofbody = m.cache.dof_bodyid_vec;
            std::vector<int> tree_dofs(m.nbody, 0), slot_of;
            for (int b : dofbody) tree_dofs[root[b]]++;
            compute_sleep_slots(m, ctx->sleep_dofs, slot_of);
            mx::eval(m.geom_bodyid);
            const int* gb = m.geom_bodyid.data<int>();
            ctx->sleep_geom_slot.assign(m.ngeom, -1);
            for (int g = 0; g < m.ngeom; g++) {
                const int r = root[gb[g]];
                ctx->sleep_geom_slot[g] = slot_of[r] >= 0 ? slot_of[r] : (tree_dofs[r] == 0 ? -2 : -1);
            }
            ctx->sleep_slots = (int)ctx->sleep_dofs.size();
            ctx->sleep_tol = sleep_tol;
            ctx->sleep_steps = std::max(sleep_steps, 1);
            ctx->sleep_kernel = mkx_kernels::make_sleep_kernel(m.nq, m.nv, ctx->sleep_dofs, ctx->sleep_tol, ctx->sleep_steps);
        }
        if (getenv("MJMLX_PROF")) fprintf(stderr, "[prof] collision: ngeom=%d pairs=%d\n", m.ngeom, (int)m.cache.collision_pairs.size());
        if (broadphase_requested()) {
            if (ctx->coll_has_hfield || m.cache.collision_pairs.empty()) {}  // hfieldは従来経路
            else { const int npr = (int)m.cache.collision_pairs.size();  // ペアが多いほどレーンを増やす(50物体1900ペアで32、200物体2.2万ペアで128が最速)
            ctx->coll_par_W = (npr < 3000 ? 32 : npr < 10000 ? 64 : 128); // 1レーンの接触上限: 全体の上限をレーン数で割った値の2倍(接触はレーンごとに偏る)。足りないと接触を落として成功率が下がる(200物体で24だと11/24)。
            ctx->coll_par_cap = std::min(128, std::max(24, 2 * ((ctx->limits.max_con + ctx->coll_par_W - 1) / ctx->coll_par_W))); }
        }
        ctx->collision_kernel = mkx_kernels::make_collision_kernel(
            m.ngeom, (int)m.cache.collision_pairs.size(), ctx->limits.max_con,
            m.has_sdf ? m.opt.sdf_initpoints : 0, m.opt.sdf_iterations, ctx->coll_pair_data.data<float>(),
            ctx->coll_has_hfield ? &hf_host : nullptr, er ? er->flags : 0,
            ctx->sleep_slots > 0 ? &ctx->sleep_geom_slot : nullptr, ctx->sleep_slots, ctx->skip.on,
            ctx->coll_par_W, ctx->coll_par_cap);
        ctx->uses_gpu_collision = true;
    }

    ctx->flex_fe_rows = m.flex.fe_rows;
    if (m.flex.fe_rows > 0) { ctx->flex_edge_tab = mx::array(m.flex.fe_tab.data(), {(int)m.flex.fe_tab.size()}, mx::float32); mx::eval(ctx->flex_edge_tab); }
    if (!m.flex.cpairs.empty() && !dis_contact) {
        ctx->flex_nrigid_pairs = (int)m.cache.collision_pairs.size();
        ctx->flex_coll_kernel = mkx_kernels::make_flex_collision_kernel(m.flex, m.ngeom, ctx->limits.max_con, ctx->flex_nrigid_pairs);
        ctx->flex_data = mx::array(m.flex.data.data(), {(int)std::max<size_t>(m.flex.data.size(), 1)}, mx::float32);
        mx::eval(ctx->flex_data);
    }

    // Build solver kernel (constraint construction + Newton solver) whenever there's anything to collide.
    if ((m.cache.collision_pairs.size() > 0 || !m.flex.cpairs.empty() || m.flex.fe_rows > 0) && !dis_constraint) {
        {
            auto lt = build_solver_limit_table(m, ctx->solver_nlim, ctx->solver_nblim);
            auto ft = build_solver_friction_table(m, ctx->solver_nfl);
            if (lt.empty()) lt.push_back(0.0f);
            if (ft.empty()) ft.push_back(0.0f);
            ctx->solver_limit_tab = mx::array(lt.data(), {(int)lt.size()}, mx::float32);
            ctx->solver_fric_tab = mx::array(ft.data(), {(int)ft.size()}, mx::float32);
            mx::eval(ctx->solver_limit_tab, ctx->solver_fric_tab);
            auto tl = build_tendon_limit_table(m, ctx->solver_ntlim);
            auto tf = build_tendon_friction_table(m, ctx->solver_ntfl);
            if (tl.empty()) tl.push_back(0.0f);
            if (tf.empty()) tf.push_back(0.0f);
            ctx->ten_lim_tab = mx::array(tl.data(), {(int)tl.size()}, mx::float32);
            ctx->ten_fric_tab = mx::array(tf.data(), {(int)tf.size()}, mx::float32);
            mx::eval(ctx->ten_lim_tab, ctx->ten_fric_tab);
            auto eqt = build_solver_equality_table(m, ctx->solver_neq, ctx->solver_nteq, et != nullptr);
            if (eqt.empty()) eqt.push_back(0.0f);
            ctx->solver_eq_tab = mx::array(eqt.data(), {(int)eqt.size()}, mx::float32);
            mx::eval(ctx->solver_eq_tab);
            std::vector<float> cwt;
            ctx->solver_cw = build_solver_cw_specs(m, cwt, et != nullptr);
            ctx->eq_toggle_in_kernel = et != nullptr && (ctx->solver_neq > 0 || !ctx->solver_cw.empty());
            if (!cwt.empty()) { ctx->solver_cw_tab = mx::array(cwt.data(), {(int)cwt.size()}, mx::float32); mx::eval(ctx->solver_cw_tab); }
        }
        // contact無効で、他の拘束(limit/frictionloss/equality/tendon)も無ければソルバ自体を作らない
        const bool solver_trivial = dis_contact && m.flex.fe_rows == 0 && ctx->solver_nlim + ctx->solver_nblim + ctx->solver_nfl + ctx->solver_ntlim + ctx->solver_ntfl + ctx->solver_neq + ctx->solver_nteq == 0 && ctx->solver_cw.empty();
        if (!solver_trivial) {
        const bool use_elliptic = solver_use_elliptic(m);
        int raw_si = (solver_iters_override > 0) ? solver_iters_override : std::max(m.opt.iterations, 1);
        // モデル既定のiterations(CPU厳密Cholesky向けに100等)はGPUのCGソルバでは過大なので3で頭打ちにする。呼び出し側がsolver_iterationsで明示した値は尊重する(接触が複数重なると3回では収束せず速度が発散する場合がある)。
        // SDF接触は1ペアで多数点(sdf_initpoints)になり剛性も高いため、3回ではNewtonが収束せず発散/脱落する(SDFギアは5回以上で一致)。
        int si = (solver_iters_override > 0) ? solver_iters_override : std::min(raw_si, (m.has_sdf || !m.flex.cpairs.empty()) ? 10 : 3);  // flexの接触は数が多く3回では収束しない(布とboxで10回でCPUと一致)
        const int cgi = ctx->limits.cg_iters;  // CPUとの差を小さくするため十分に回す(CG_TOLで早期終了する)
        // frictionloss拘束(区分二次で飽和する)は有効/無効の切り替わりを反復で辿るため、3回では静止付近で1e-2級のずれが残る(8回で1e-4)。速度優先ならconfigのsolver_iterationsで下げられる。
        if (ctx->solver_nfl > 0 || ctx->solver_ntfl > 0) si = std::max(si, std::min(raw_si, 8));
        // 楕円錐は摩擦の側面/頂点/底面の切り替わりを反復で辿る(非共有メモリ版のCG近似Newtonでは3回だと静止摩擦が1e-2級ずれ、6回で厳密に一致する)。
        if (use_elliptic && solver_iters_override <= 0) si = std::max(si, std::min(raw_si, 8));
        // 物体が多いシーン(fast経路)は接触が多く、8回では静止摩擦が足りず箱や円柱まで滑る(piperのピッキングで確認。20回でCPU MuJoCoと同じ挙動)。収束したenvは早期に抜ける。
        if (ctx->limits.fast && solver_iters_override <= 0) si = std::max(si, std::min(raw_si, 20));
        ctx->keep_scratch = vram_fix_enabled();
        if (ctx->keep_scratch) g_vram_fix_any = true;
        mkx_kernels::IslandShape isl_shape;
        if (solver_island_requested()) {
            const char* why = nullptr;
            bool ok = false;
            if (!(use_elliptic && !cfrc_wrench && ctx->block_m_size > 0 && ctx->limits.fast)) why = "楕円錐・MJMLX_TREE_PAR=1,MJMLX_BLOCK_M=1・物体が多いシーン(fast経路)・cfrc_wrenchなしが前提";
            else if (ctx->solver_ntlim + ctx->solver_ntfl + ctx->solver_nteq > 0 || !ctx->solver_cw.empty() || ctx->solver_nblim > 0 || er || et || dis_contact) why = "tendon/equality/ball limit/env乱択は未対応";
            else {
                mx::eval(ctx->block_m_dof_tab);
                std::vector<float> dt(ctx->block_m_dof_tab.data<float>(), ctx->block_m_dof_tab.data<float>() + ctx->block_m_dof_tab.size());
                auto tab = build_island_tab(m, dt, isl_shape, &ok);
                if (ok && ctx->solver_neq > 0) {  // 等式はjoint型で、2つのdofが同じ木のものだけ
                    mx::eval(ctx->solver_eq_tab);
                    const float* et_ = ctx->solver_eq_tab.data<float>();
                    const int nt_ = isl_shape.nt, nb_ = m.nbody;
                    for (int q = 0; q < ctx->solver_neq && ok; q++) {
                        const int d1 = (int)et_[q * 21], d2 = (int)et_[q * 21 + 1];
                        if (et_[q * 21 + 19] > 0.5f || (d2 >= 0 && tab[3 * nt_ + nb_ + d1] != tab[3 * nt_ + nb_ + d2])) ok = false;
                    }
                }
                if (!ok) why = "木のdof数が多すぎる、または等式が木をまたぐ/tendon型";
                else { ctx->island_tab = mx::array(tab.data(), {(int)tab.size()}, mx::float32); mx::eval(ctx->island_tab); }
            }
            if (!why) ctx->solver_island = true;  // 非対応(why)は黙って従来のソルバへ
        }
        ctx->solver_scratch_size = solver_scratch_per_env(m, ctx->limits.max_efc, use_elliptic, ctx->limits.fast, ctx->block_m_size > 0, ctx->solver_sparse);
        if (getenv("MJMLX_PROF")) fprintf(stderr, "[prof] solver: fast=%d sparse=%d max_efc=%d scratch=%d float/env\n", (int)ctx->limits.fast, (int)ctx->solver_sparse, ctx->limits.max_efc, ctx->solver_scratch_size);
        if (getenv("MJMLX_PROF") && ctx->solver_island) fprintf(stderr, "[prof] island: nt=%d nd=%d max_con=%d\n", isl_shape.nt, isl_shape.nd, ctx->limits.max_con);
        if (!ctx->solver_island && ctx->solver_scratch_size != mkx_kernels::solver_scratch_floats(m.nv, ctx->limits.max_efc, use_elliptic, ctx->limits.fast, ctx->block_m_size > 0, ctx->solver_sparse)) throw std::logic_error("mjmlx: solver scratch確保量がカーネルの必要量と不一致");
        if (ctx->solver_island) ctx->solver_scratch_size = mkx_kernels::island_scratch_floats(isl_shape, ctx->limits.max_con, ctx->solver_nfl, ctx->solver_nlim, ctx->solver_neq);
        ctx->solver_pair_props = build_solver_pair_props(m);
        ctx->solver_body_dof_masks = build_body_dof_masks(m);
        ctx->solver_body_rootid = build_body_rootid(m);
        if (er && (er->flags & mkx_kernels::DR_INVWEIGHT)) {
            mx::eval(m.body_invweight0);
            std::vector<float> iw(m.nbody);
            for (int b = 0; b < m.nbody; b++) iw[b] = m.body_invweight0.data<float>()[b * 2];
            er->body_iw = mx::array(iw.data(), {m.nbody}, mx::float32);
            mx::eval(er->body_iw);
        }
        mx::eval(ctx->solver_pair_props, ctx->solver_body_dof_masks, ctx->solver_body_rootid);

        bool use_pyramidal = (m.opt.cone == ConeType::PYRAMIDAL) || (m.opt.cone == ConeType::ELLIPTIC && !use_elliptic);  // 楕円錐非対応のモデルはピラミッド錐にフォールバック
        bool refsafe = (m.opt.disableflags & DisableBit::REFSAFE) == 0;
        // warmstart(MuJoCoのqacc_warmstart)。disable warmstartを尊重する。共有メモリ版のsolverのみ。RK4は各段のqaccでqacc_warmstartが上書きされるため未対応。
        // モデルのiterationsがGPUの上限(si)以内のときだけ有効にする: CPUもsiと同じ回数で打ち切るので始点の違いが結果に出る(warmstartで合う)。
        // iterationsが多いモデルはCPUが収束するので始点に依らず、GPUは上限(3回)で打ち切るため衝突直後などでwarmstart(qacc_smooth始点)の方が収束が遅く、有効にすると悪化する(flag_gravity_on等)。
        ctx->solver_warmstart = !(m.opt.disableflags & DisableBit::WARMSTART) && mkx_kernels::solver_use_shared(m.nv) && !is_rk4 && si >= std::max(m.opt.iterations, 1) && !(getenv("MJMLX_SOLVER_WARMSTART") && atoi(getenv("MJMLX_SOLVER_WARMSTART")) == 0);
        if (ctx->solver_island) {
            ctx->island_W = std::clamp(1 << (32 - __builtin_clz((unsigned)std::max(isl_shape.nt - 1, 1))), 64, 256);  // 1スレッド=1本の木。木の数以上の2冪(64〜256)にすると木が多いシーンでsolverが速い(木201本: 64スレッドの19.6msが256で11.5ms)
            ctx->solver_kernel = mkx_kernels::make_island_solver_kernel(isl_shape, m.nbody, m.nv, m.nq, m.opt.timestep, refsafe, m.opt.impratio, 12, ctx->solver_nlim, ctx->solver_nfl, ctx->solver_neq, ctx->limits.max_con, ctx->island_W, 0.3f, 4e-3f);
        } else
        ctx->solver_kernel = mkx_kernels::make_solver_kernel(
            m.nbody, m.nv, m.nq, m.opt.timestep, use_pyramidal, refsafe, m.opt.impratio, si, cgi, getenv("MJMLX_ABL_NOLIM") ? 0 : ctx->solver_nlim, getenv("MJMLX_ABL_NOFL") ? 0 : ctx->solver_nfl, ctx->solver_ntlim, ctx->solver_ntfl, ctx->solver_neq, ctx->solver_nteq, ctx->euler_acc_kernel.has_value(), er ? er->flags : 0, getenv("MJMLX_ABL_NOLIM") ? 0 : ctx->solver_nblim, ctx->solver_cw, cfrc_wrench, use_elliptic, ctx->eq_toggle_in_kernel, dis_contact, ctx->solver_warmstart, ctx->limits, ctx->block_m_size > 0, ctx->solver_sparse, ctx->flex_coll_kernel ? ctx->flex_nrigid_pairs : -1, m.flex.fe_rows);  // ABL_*: 計測用(物理が変わる)
        ctx->cfrc_wrench = cfrc_wrench;
        if (!dis_contact)  // 接触が無ければcfrc_ext(接触力のbody別合計)も不要
            ctx->cfrc_ext_kernel = cfrc_wrench ? mkx_kernels::make_cfrc_ext_wrench_kernel(m.nbody, CONTACT_STRIDE, ctx->limits.max_con)
                                               : mkx_kernels::make_cfrc_ext_kernel(m.nbody, CONTACT_STRIDE, ctx->limits.max_con);
        ctx->uses_gpu_solver = true;
        }
    }

    return ctx;
}

// ── Hybrid batched step ──────────────────────────────────────────────────────

// mkx::vmap(fn, batched_inputs)相当(issue #14): fnをグラフ複製なしで1回だけ呼ぶ。mx_compat_mkx.hのsum/sum_axis/matmul/reshape等はvmap-awareなmkx::側へ委譲済みなのでfn自体(forward_fn)は書き換え不要。
static std::vector<mx::array> mkx_vmap_batch0(
    const std::function<std::vector<mx::array>(const std::vector<mx::array>&)>& fn,
    const std::vector<mx::array>& batched_inputs, int batch_size)
{
    std::function<std::vector<mx::Raw<float>>(const std::vector<mx::Raw<float>>&)> raw_fn =
        [&fn](const std::vector<mx::Raw<float>>& raw_in) -> std::vector<mx::Raw<float>> {
        std::vector<mx::array> mx_in;
        mx_in.reserve(raw_in.size());
        for (auto& r : raw_in) mx_in.push_back(mx::from_raw(r.node(), mx::Dtype::Float32));
        auto mx_out = fn(mx_in);
        std::vector<mx::Raw<float>> raw_out;
        raw_out.reserve(mx_out.size());
        for (auto& o : mx_out) raw_out.push_back(mx::to_raw(o));
        return raw_out;
    };
    std::vector<mx::Raw<float>> raw_inputs;
    raw_inputs.reserve(batched_inputs.size());
    for (auto& in : batched_inputs) raw_inputs.push_back(mx::to_raw(in));

    auto raw_results = mkx::vmap<mx::Backend>(raw_fn, raw_inputs);

    std::vector<mx::array> results;
    results.reserve(raw_results.size());
    for (auto& r : raw_results) results.push_back(mx::from_raw(r.node(), mx::Dtype::Float32));
    return results;
}

// mj_RungeKutta(engine_forward.c)相当: 状態(qpos,qvel)を中間値にして1step分のkernel列(kin->forward->collision->solver)を4回回し、
// F=(qvel_k, qacc_k)の重み付き平均で最終状態を作る。各段は A={1/2,1/2,1}、最終は B={1/6,1/3,1/3,1/6}。
// 位置は平均速度でmj_integratePos(quat正規化を含む)、速度は qvel0+h*平均加速度。
// ponytail: actは各stepにつきEulerのまま(activationカーネルが段の外)。段ごとのactを進めるには各段でact_stepを呼ぶ必要がある。
template <class MakeStage>
static std::function<std::vector<mx::array>(const std::vector<mx::array>&)>
make_rk4_step(const std::shared_ptr<BatchedStepContext>& ctx, int B, int nq, int nv, MakeStage make_stage) {
    using StepFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
    std::vector<StepFn> stage;
    for (int k = 0; k < 4; k++) stage.push_back(make_stage(k + 1));
    return [ctx, stage, B, nq, nv](const std::vector<mx::array>& state) -> std::vector<mx::array> {
        auto qpos0 = mx::astype(mx::flatten(state[0]), mx::float32);
        auto qvel0 = mx::astype(mx::flatten(state[1]), mx::float32);
        auto grid = std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1};
        auto tgroup = std::array<uint32_t, 3>{env_threadgroup(B), 1, 1};
        // 段kの状態 = advance(k): a_0..a_(k-1), v_1..v_(k-1)から係数付きで作る(未使用入力はダミーのqvel0を渡す)
        auto advance = [&](int k, const std::vector<mx::array>& a, const std::vector<mx::array>& v) {
            std::vector<mx::array> in = {qpos0, qvel0};
            for (int j = 0; j < 4; j++) in.push_back(j < (int)a.size() ? a[j] : qvel0);
            for (int j = 1; j < 4; j++) in.push_back(j < (int)v.size() ? v[j] : qvel0);
            auto raw = ctx->rk4_advance[k](mx::fast::kernel_inputs(in),
                mx::fast::kernel_shapes({{B * nq}, {B * nv}, {B * nv}, {B * nv}}), grid, tgroup);
            return mx::fast::kernel_outputs(raw);
        };
        auto o0 = stage[0]({qpos0, qvel0, state[2]});
        std::vector<mx::array> v = {qvel0}, a = {o0[9]};
        for (int k = 1; k <= 3; k++) {
            auto nx = advance(k - 1, a, v);
            v.push_back(nx[3]);  // RKMK補正済み速度(次段の位置増分用)。状態のqvelはnx[1]
            a.push_back(stage[k]({nx[0], nx[1], state[2]})[9]);
        }
        auto fin = advance(3, a, v);
        std::vector<mx::array> out = {mx::reshape(fin[0], {B, nq}), mx::reshape(fin[1], {B, nv}), o0[2], o0[3], o0[4], o0[5], o0[6], o0[7], o0[8]};
        // 1stepで4段分のグラフ(中間バッファ多数)になるので、step_nで未評価のまま積み上がってVkDeviceMemory枯渇しないよう毎step評価する。
        for (const auto& o : out) mx::eval(o);
        return out;
    };
}

std::function<std::vector<mx::array>(const std::vector<mx::array>&)>
make_batched_step(const Model& m, int num_envs, bool use_gpu, int solver_iterations_override, const void* owner,
                  std::function<std::vector<mx::array>(const mx::array&)>* kinematics_out, std::shared_ptr<EnvRand> env_rand, std::shared_ptr<MocapBuf> mocap, bool cfrc_wrench, std::shared_ptr<EqToggle> eq_toggle, bool* warmstart_out, int max_con, int max_efc, int cg_iters, float sleep_tol, int sleep_steps, int* sleep_slots_out, bool legacy) {
    m.init_cache();
    auto ctx = build_context(m, solver_iterations_override, env_rand, mocap, cfrc_wrench, eq_toggle, {max_con, max_efc, cg_iters}, sleep_tol, sleep_steps, legacy);
    if (warmstart_out) *warmstart_out = ctx->solver_warmstart;
    if (sleep_slots_out) *sleep_slots_out = ctx->sleep_slots;
    if (mocap && !ctx->kin_kernel) throw std::runtime_error("mocap needs the GPU kinematics kernel");
    if (env_rand && !ctx->uses_gpu_forward) throw std::runtime_error("domain_rand needs the GPU forward kernel (the model must have collision pairs)");
    int B = num_envs;
    if (ctx->uses_gpu_solver && !ctx->uses_gpu_collision) {  // contact無効でソルバだけ走る: 空の接触バッファを1度だけ作る
        ctx->zero_con = mx::zeros({B * ctx->limits.max_con * CONTACT_STRIDE}); ctx->zero_cnt = mx::zeros({B});
        mx::eval(ctx->zero_con, ctx->zero_cnt);
    }

    int nq = m.nq, nv = m.nv, nu = m.nu;
    int nb = m.nbody, nj = m.njnt, ng = m.ngeom;

    // DECISION: Solver iteration count comes from the model XML (e.g. humanoid.xml
    // specifies iterations="1" for Newton). The caller can override via
    // solver_iterations_override > 0. We do NOT artificially inflate the iteration count
    // -- the XML value is authoritative. Previously, a forced minimum of 3 iterations
    // was used as a workaround for mass matrix bugs. That has been fixed (see io.cpp
    // make_m_mask fix) and the override removed.
    int effective_iters = (solver_iterations_override > 0) ? solver_iterations_override : m.opt.iterations;

    bool has_kin = ctx->kin_kernel.has_value();
    bool has_euler = ctx->euler_kernel.has_value();
    bool has_euler_dm = ctx->euler_devmem_kernel.has_value();

    // If we need to override iterations, create a mutable copy on heap
    // that outlives this function (captured by lambdas).
    std::shared_ptr<Model> model_override;
    const Model* mp = &m;
    if (effective_iters != m.opt.iterations) {
        model_override = std::make_shared<Model>(m);
        model_override->opt.iterations = effective_iters;
        mp = model_override.get();
    }

    if (has_kin && (has_euler || has_euler_dm) && use_gpu) {

        if (kinematics_out) {
            *kinematics_out = [ctx, B, nb, nj, ng](const mx::array& qpos) {
                std::vector<mx::Shape> shapes = {
                    {B * nb * 3}, {B * nb * 4}, {B * nb * 9}, {B * nb * 3}, {B * nb * 9},
                    (nj > 0) ? mx::Shape{B * nj * 3} : mx::Shape{1}, (nj > 0) ? mx::Shape{B * nj * 3} : mx::Shape{1},
                    (ng > 0) ? mx::Shape{B * ng * 3} : mx::Shape{1}, (ng > 0) ? mx::Shape{B * ng * 9} : mx::Shape{1},
                };
                auto raw = (*ctx->kin_kernel)(
                    mx::fast::kernel_inputs(kin_inputs(*ctx, mx::astype(mx::flatten(qpos), mx::float32), ctx->skip.on ? mx::zeros({2 * ctx->skip.S * B}) : mx::zeros({1}))),
                    mx::fast::kernel_shapes(shapes),
                    std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "KIN", 64u), 1, 1});
                return mx::fast::kernel_outputs(raw);
            };
        }

        // For large models (nv > 80), use all-GPU pipeline:
        //   GPU kin → GPU forward → GPU euler_devmem
        // For small models (nv ≤ 80), use hybrid pipeline:
        //   GPU kin → vmap(forward) → GPU euler
        bool use_gpu_fwd = ctx->uses_gpu_forward;

        // vmap forward (only built for nv ≤ 80)
        std::function<std::vector<mx::array>(const std::vector<mx::array>&)> vmapped_fwd;
        if (!use_gpu_fwd) {
            auto forward_fn = [mp, nq, nv, nu, nb, nj, ng](
                const std::vector<mx::array>& inputs) -> std::vector<mx::array>
            {
                const Model& m_ref = *mp;
                Data d;
                d.qpos = inputs[0]; d.qvel = inputs[1];
                d.ctrl = (nu > 0) ? inputs[2] : mx::zeros({1});
                d.xpos = mx::reshape(inputs[3], {nb, 3});
                d.xquat = mx::reshape(inputs[4], {nb, 4});
                d.xmat = mx::reshape(inputs[5], {nb, 3, 3});
                d.xipos = mx::reshape(inputs[6], {nb, 3});
                d.ximat = mx::reshape(inputs[7], {nb, 3, 3});
                if (nj > 0) { d.xanchor = mx::reshape(inputs[8], {nj, 3}); d.xaxis = mx::reshape(inputs[9], {nj, 3}); }
                if (ng > 0) { d.geom_xpos = mx::reshape(inputs[10], {ng, 3}); d.geom_xmat = mx::reshape(inputs[11], {ng, 3, 3}); }
                d.qfrc_applied = mx::zeros(mx::Shape{nv});
                d.xfrc_applied = mx::zeros(mx::Shape{nb, 6});
                d = vmap_forward(m_ref, d, false);
                return {
                    mx::flatten(d.qM), d.qfrc_smooth, d.qfrc_constraint,
                    mx::flatten(d.xpos), mx::flatten(d.subtree_com),
                    mx::flatten(d.cinert), mx::flatten(d.cvel),
                    d.qfrc_actuator, mx::flatten(d.qfrc_bias),
                };
            };
            vmapped_fwd = [forward_fn, B](const std::vector<mx::array>& state) {
                return mkx_vmap_batch0(forward_fn, state, B);
            };
        }

        // kRk4はコンパイル時定数(Eulerでは従来と同じコードのまま、RK4のときだけ各段のqaccを末尾に追加で返す)。ownerは段ごとに別にする(MX_MARK_PERSISTENTのバッファが段間で衝突しないように)。
        using StepFn = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;
        auto make_pipeline = [&](auto rk4_tag, const void* owner) -> StepFn {
        constexpr bool kRk4 = decltype(rk4_tag)::value;
        return [ctx, vmapped_fwd, model_override, use_gpu_fwd, B, nq, nv, nu, nb, nj, ng, owner](
                const std::vector<mx::array>& state) -> std::vector<mx::array>
        {
            auto qpos_batch = state[0];
            auto qvel_batch = state[1];
            auto ctrl_batch = state[2];
            // 4番目の入力qacc(B,nv)があればinverse dynamicsモード: forwardの後、衝突/ソルバを走らせずにqfrc_inverseだけ返す。
            // MuJoCo mj_inverseの qfrc_inverse = M*qacc + qfrc_bias - qfrc_passive - qfrc_constraint は、forwardの qfrc_smooth = passive + actuator + applied - bias を使うと
            // M*qacc - qfrc_smooth + qfrc_actuator(+applied=0) になる(actuatorはctrlによらず相殺する)。拘束力(接触・limit・等式・frictionloss)は含めない(自由空間のみ)。
            const size_t n_extra = (ctx->solver_warmstart ? 1u : 0u) + (ctx->sleep_slots > 0 ? 1u : 0u);  // 入力[3..]のwarmstart(qacc_prev)とsleep状態
            const bool inv = state.size() > 3u + n_extra;  // warmstart時は入力[3]がqacc_prevなので、inverseは5入力(末尾はダミー)
            auto inverse_from_fwd = [&](const mx::array& qM_soa, const mx::array& qsmooth_soa, const mx::array& qact_aos) {
                mx::array M = mx::zeros({1});
                if (ctx->block_m_size > 0) {  // ブロック形式 -> 密(ブロック外は末尾に足した0を指す)
                    auto blk = mx::concatenate({mx::reshape(qM_soa, {ctx->block_m_size, B}), mx::zeros({1, B})}, 0);
                    M = mx::reshape(mx::transpose(mx::take(blk, ctx->block_m_idx, 0)), {B, nv, nv});
                } else M = mx::reshape(mx::transpose(mx::reshape(qM_soa, {nv * nv, B})), {B, nv, nv});
                auto qsm = mx::transpose(mx::reshape(qsmooth_soa, {nv, B}));
                auto Mqacc = mx::sum(mx::multiply(M, mx::reshape(mx::astype(state[3], mx::float32), {B, 1, nv})), 2);
                return std::vector<mx::array>{mx::add(mx::subtract(Mqacc, qsm), qact_aos)};
            };

            // ── Phase 1: GPU kinematics ──
            // SLEEP_SKIP: 眠った木を飛ばすための眠り状態(inverseのときは全部起きている扱い)。skip無効なら使わない。
            mx::array skip_sleep = mx::zeros({1});
            if (ctx->skip.on) skip_sleep = (ctx->sleep_slots > 0 && !inv) ? state[3 + (ctx->solver_warmstart ? 1 : 0)] : mx::zeros({2 * ctx->skip.S * B});
            auto qpos_flat = mx::astype(mx::flatten(qpos_batch), mx::float32);
            std::vector<mx::Shape> kin_shapes = {
                {B * nb * 3}, {B * nb * 4}, {B * nb * 9},
                {B * nb * 3}, {B * nb * 9},
                (nj > 0) ? mx::Shape{B * nj * 3} : mx::Shape{1},
                (nj > 0) ? mx::Shape{B * nj * 3} : mx::Shape{1},
                (ng > 0) ? mx::Shape{B * ng * 3} : mx::Shape{1},
                (ng > 0) ? mx::Shape{B * ng * 9} : mx::Shape{1},
            };
            auto kin_raw = (*ctx->kin_kernel)(
                mx::fast::kernel_inputs(kin_inputs(*ctx, qpos_flat, skip_sleep)),
                mx::fast::kernel_shapes(kin_shapes),
                std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "KIN", 64u), 1, 1}
            );
            // loc_idは__LINE__由来なので1出力1行で明示(同一行だと全出力が同じキーに衝突する)。shapeは毎step固定のため全出力永続化(issue #14)。
            MX_MARK_PERSISTENT(kin_raw[0], owner);
            MX_MARK_PERSISTENT(kin_raw[1], owner);
            MX_MARK_PERSISTENT(kin_raw[2], owner);
            MX_MARK_PERSISTENT(kin_raw[3], owner);
            MX_MARK_PERSISTENT(kin_raw[4], owner);
            MX_MARK_PERSISTENT(kin_raw[5], owner);
            MX_MARK_PERSISTENT(kin_raw[6], owner);
            MX_MARK_PERSISTENT(kin_raw[7], owner);
            MX_MARK_PERSISTENT(kin_raw[8], owner);
            auto kin = mx::fast::kernel_outputs(kin_raw);
            prof_stage("kin", kin);

            // kinematicsの出力はSoA(成分*B+env)。GPU forward/collisionはSoAのまま読む。vmap経路とstate出力はAoS({B,...})が要るので転置する。
            auto kin_view = [&](int idx, int per, mx::Shape shp, bool soa) {
                return soa ? mx::reshape(kin[idx], shp) : mx::reshape(mx::transpose(mx::reshape(kin[idx], {per, B})), shp);
            };
            auto xpos   = kin_view(0, nb * 3, {B, nb, 3}, use_gpu_fwd);
            auto xipos  = kin_view(3, nb * 3, {B, nb, 3}, use_gpu_fwd);
            auto ximat  = kin_view(4, nb * 9, {B, nb, 3, 3}, use_gpu_fwd);
            auto xanchor = (nj > 0) ? kin_view(5, nj * 3, {B, nj, 3}, use_gpu_fwd) : mx::zeros({B, 1});
            auto xaxis   = (nj > 0) ? kin_view(6, nj * 3, {B, nj, 3}, use_gpu_fwd) : mx::zeros({B, 1});

            mx::array qM_flat = mx::zeros({1});
            mx::array qfrc_smooth_flat = mx::zeros({1});
            mx::array qfrc_constraint_flat = mx::zeros({1});
            mx::array ten_flat = mx::zeros({1});  // forwardのten_out(implicitのtendon経由Dに使う)
            mx::array solver_qacc = mx::zeros({1});
            bool have_solver_qacc = false;
            // touchセンサがあるときだけ接触配列(collision/solverの出力)をstepの出力に足す(無ければ追加コストなし)
            const BatchedSim* bsim = static_cast<const BatchedSim*>(owner);
            const bool want_con = bsim && bsim->sensor && sensor_needs_contacts(*bsim->sensor);
            std::optional<mx::array> con_data_o, con_cnt_o, con_fn_o;
            bool have_ovf = false;
            std::optional<mx::array> sleep_wake;  // 衝突カーネルが出す、起こす物体の印(SoA: 物体*B+env)
            const mx::array sleep_in = ctx->sleep_slots > 0 ? state[3 + (ctx->solver_warmstart ? 1 : 0)] : mx::zeros({1});
            mx::array ovf_coll = mx::zeros({1}), ovf_solver = mx::zeros({1});  // 上限超過で落とした接触数(env別)。GPU衝突+ソルバ経路でだけ有効
            mx::array cfrc_ext_flat = mx::zeros({1});  // 接触が無い経路でだけ下でB*nb*6のゼロ配列にする(毎substep 1.4MBのホストでのゼロ埋めは約250us)
            mx::array subtree_com_out = mx::zeros({1});
            mx::array cinert_out = mx::zeros({1});
            mx::array cvel_out = mx::zeros({1});
            mx::array qfrc_actuator_out = mx::zeros({1});

            if (use_gpu_fwd) {
                // ── Phase 2a: all-GLSL forward kernel (whenever there's anything to collide) ──
                auto xmat = mx::reshape(kin[2], {B, nb, 3, 3});
                int scratchSz = ctx->fwd_scratch_per_env;

                std::vector<mx::array> fwd;
                const bool has_ten = ctx->ten.nten > 0;
                {
                    std::vector<mx::array> fwd_in = {mx::flatten(xipos), mx::flatten(ximat),
                         mx::flatten(xanchor), mx::flatten(xaxis), mx::flatten(xmat),
                         mx::flatten(qpos_batch), mx::flatten(qvel_batch), mx::flatten(ctrl_batch),
                         ctx->act_moment};
                    const int ftT = ctx->fwd_tree_T;
                    std::vector<mx::Shape> fwd_shapes = {{B * (ctx->block_m_size > 0 ? ctx->block_m_size : nv * nv)}, {B * nv}, {B * nb * 3},
                         {B * nb * 10}, {B * nb * 6}, {B * nv},
                         {ftT > 0 ? B : B * scratchSz}, {B * nv * 6}};
                    if (has_ten) {
                        fwd_shapes.push_back({B * mkx_kernels::tendon_scratch_floats(ctx->ten.nten, nv)});
                        if (ctx->ten.has_spatial) { fwd_in.push_back(mx::flatten(xpos)); fwd_in.push_back(mx::flatten(kin[7])); fwd_in.push_back(mx::flatten(kin[8])); }
                    }
                    if (ctx->fwd_site_xpos) fwd_in.push_back(mx::flatten(xpos));  // SITE/SLIDERCRANK actuatorのsite位置用(spatial tendonが居れば上で入力済み)
                    if (ctx->er) {
                        const int rf = ctx->er->flags;
                        if (rf & mkx_kernels::DR_BASE) { fwd_in.push_back(ctx->er->mass_a); fwd_in.push_back(ctx->er->com_a); fwd_in.push_back(ctx->er->gain_a); if (ctx->er->nfree > 0) fwd_in.push_back(ctx->er->drag_a); }
                        if (rf & mkx_kernels::DR_DAMPING) fwd_in.push_back(ctx->er->dscale_a);
                        if (rf & mkx_kernels::DR_ARMATURE) fwd_in.push_back(ctx->er->ascale_a);
                        if (rf & mkx_kernels::DR_STIFFNESS) fwd_in.push_back(ctx->er->kscale_a);
                        if (rf & mkx_kernels::DR_GRAVITY) fwd_in.push_back(ctx->er->grav_a);
                        if (rf & mkx_kernels::DR_TENDON_DAMPING) fwd_in.push_back(ctx->er->tdscale_a);
                        if (rf & mkx_kernels::DR_ACT_DAMPING) fwd_in.push_back(ctx->er->adscale_a);
                    }
                    if (ftT > 0) { fwd_in.push_back(ctx->fwd_tree_tab); if (ctx->skip.on) fwd_in.push_back(skip_sleep); }
                    auto fwd_raw = (*ctx->forward_kernel)(
                        mx::fast::kernel_inputs(fwd_in),
                        mx::fast::kernel_shapes(fwd_shapes),
                        std::array<uint32_t, 3>{static_cast<uint32_t>(ftT > 0 ? B * mkx_kernels::tree_fwd_ty(ftT) : B), 1, 1}, std::array<uint32_t, 3>{ftT > 0 ? static_cast<uint32_t>(mkx_kernels::tree_fwd_ty(ftT) * mkx_kernels::tree_fwd_ln(ftT, B)) : env_threadgroup(B, "FWD", 64u), 1, 1}
                    );
                    // shapeは毎step固定のため全出力永続化(issue #14: alloc/free churn削減)。
                    MX_MARK_PERSISTENT(fwd_raw[0], owner);
                    MX_MARK_PERSISTENT(fwd_raw[1], owner);
                    MX_MARK_PERSISTENT(fwd_raw[2], owner);
                    MX_MARK_PERSISTENT(fwd_raw[3], owner);
                    MX_MARK_PERSISTENT(fwd_raw[4], owner);
                    MX_MARK_PERSISTENT(fwd_raw[5], owner);
                    MX_MARK_PERSISTENT(fwd_raw[6], owner);
                    MX_MARK_PERSISTENT(fwd_raw[7], owner);
                    if (has_ten) MX_MARK_PERSISTENT(fwd_raw[8], owner);
                    fwd = mx::fast::kernel_outputs(fwd_raw);
                    prof_stage("forward", fwd);
                }

                qM_flat = fwd[0];
                qfrc_smooth_flat = fwd[1];
                if (ctx->flex_kernel) {
                    auto fx = (*ctx->flex_kernel)(
                        mx::fast::kernel_inputs({mx::flatten(qpos_batch), mx::flatten(qvel_batch), qfrc_smooth_flat, ctx->flex_data}),
                        mx::fast::kernel_shapes({{B * nv}}),
                        std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "FLEX", 64u), 1, 1});
                    qfrc_smooth_flat = mx::fast::kernel_outputs(fx)[0];
                }
                if (has_ten) ten_flat = fwd[8];
                // forwardの出力はSoA(成分*B+env)。solver/eulerはSoAのまま読み、state出力は転置してAoSに戻す。
                auto fwd_aos = [&](int idx, int per, mx::Shape shp) { return mx::reshape(mx::transpose(mx::reshape(fwd[idx], {per, B})), shp); };
                subtree_com_out = fwd_aos(2, nb * 3, {B, nb, 3});
                cinert_out = fwd_aos(3, nb * 10, {B, nb, 10});
                cvel_out = fwd_aos(4, nb * 6, {B, nb, 6});
                qfrc_actuator_out = fwd_aos(5, nv, {B, nv});
                auto cdof_flat = fwd[7]; // (B * nv * 6)
                if (inv) return inverse_from_fwd(qM_flat, qfrc_smooth_flat, qfrc_actuator_out);

                // ── Collision + Solver ──
                if (ctx->uses_gpu_collision || ctx->uses_gpu_solver) {
                    // Collision kernel: detect contacts from geom transforms
                    // collisionは1スレッド=1envで自分のgeomを順に読むためAoS({B,ng,..})に転置して渡す(SoAのまま読むと成分ごとに別キャッシュラインになり遅い)。
                    auto geom_xpos_flat = mx::flatten(kin_view(7, ng * 3, {B, ng, 3}, true));
                    auto geom_xmat_flat = mx::flatten(kin_view(8, ng * 9, {B, ng, 3, 3}, true));

                    int con_buf_sz = B * ctx->limits.max_con * CONTACT_STRIDE;
                    std::vector<mx::array> coll;
                    if (!ctx->uses_gpu_collision) coll = {ctx->zero_con, ctx->zero_cnt};  // contact無効: 衝突はディスパッチしない
                    else {
                        std::vector<mx::array> coll_in = {geom_xpos_flat, geom_xmat_flat,
                             ctx->coll_mesh_verts, ctx->coll_pair_data,
                             ctx->coll_mesh_vertadr, ctx->coll_mesh_vertnum,
                             ctx->coll_geom_dataid, ctx->coll_geom_size,
                             ctx->coll_sdf_info, ctx->coll_sdf_grid};
                        if (ctx->coll_has_hfield) coll_in.push_back(ctx->coll_hf_data);
                        if (ctx->er && (ctx->er->flags & mkx_kernels::DR_GEOM_SIZE)) coll_in.push_back(ctx->er->gsize_a);
                        const int SL = ctx->sleep_slots;
                        if (SL > 0) coll_in.push_back(mx::slice(sleep_in, {SL * B}, {2 * SL * B}));  // 眠っているかの印(状態の後半)
                        auto coll_raw = (*ctx->collision_kernel)(
                            mx::fast::kernel_inputs(coll_in),
                            mx::fast::kernel_shapes(SL > 0 && ctx->coll_par_W > 0 ? std::vector<mx::Shape>{{con_buf_sz}, {B}, {B}, {B * ctx->coll_par_W * ctx->coll_par_cap * 8}, {SL * B}} : SL > 0 ? std::vector<mx::Shape>{{con_buf_sz}, {B}, {B}, {SL * B}} : ctx->coll_par_W > 0 ? std::vector<mx::Shape>{{con_buf_sz}, {B}, {B}, {B * ctx->coll_par_W * ctx->coll_par_cap * 8}} : std::vector<mx::Shape>{{con_buf_sz}, {B}, {B}}),
                            ctx->coll_par_W > 0 ? std::array<uint32_t, 3>{static_cast<uint32_t>(B * ctx->coll_par_W), 1, 1} : std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1},
                            ctx->coll_par_W > 0 ? std::array<uint32_t, 3>{static_cast<uint32_t>(ctx->coll_par_W), 1, 1} : std::array<uint32_t, 3>{env_threadgroup(B, "COLL", 32u), 1, 1}
                        );
                        if (ctx->coll_par_W > 0) {
                            MX_MARK_PERSISTENT(coll_raw[3], owner);
                            if (ctx->keep_scratch) {  // 作業キュー(B*W*cap*8 float)は誰も握らないため、握らないと評価のたびに使い捨てバッファが確保されsyncまで溜まる(ソルバのscratchと同じ対処)
                                auto& ka = ctx->keep_alive;
                                ka.erase(std::remove_if(ka.begin(), ka.end(), [](const mx::array& a) { return a.node()->evaluated; }), ka.end());
                                ka.push_back(mx::fast::kernel_outputs(coll_raw)[3]);
                            }
                        }
                        // shapeはcon_buf_sz(=B*max_con*CONTACT_STRIDE)固定のため永続化(issue #14)。
                        MX_MARK_PERSISTENT(coll_raw[0], owner);
                        MX_MARK_PERSISTENT(coll_raw[1], owner);
                        MX_MARK_PERSISTENT(coll_raw[2], owner);
                        if (SL > 0) MX_MARK_PERSISTENT(coll_raw[ctx->coll_par_W > 0 ? 4 : 3], owner);
                        coll = mx::fast::kernel_outputs(coll_raw);
                        prof_stage("collision", coll);
                        ovf_coll = coll[2];
                        if (SL > 0) sleep_wake = coll[ctx->coll_par_W > 0 ? 4 : 3];
                        have_ovf = true;
                    }

                    mx::array flex_fcon = mx::zeros({1});
                    if (ctx->flex_coll_kernel) {  // rigidの接触の後ろへflex x geomの接触を足す
                        auto ovf_in = ctx->uses_gpu_collision ? coll[2] : mx::zeros({B});
                        auto fc = (*ctx->flex_coll_kernel)(
                            mx::fast::kernel_inputs({geom_xpos_flat, geom_xmat_flat, mx::flatten(qpos_batch), ctx->flex_data, coll[0], coll[1], ovf_in}),
                            mx::fast::kernel_shapes({{con_buf_sz}, {B}, {B}, {B * ctx->limits.max_con * mkx_kernels::FlexHost::CON_X}}),
                            std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "FLEXC", 32u), 1, 1});
                        // MX_MARK_PERSISTENTは行番号で確保先を決めるので1行に1つ
                        MX_MARK_PERSISTENT(fc[0], owner);
                        MX_MARK_PERSISTENT(fc[1], owner);
                        MX_MARK_PERSISTENT(fc[2], owner);
                        MX_MARK_PERSISTENT(fc[3], owner);
                        coll = mx::fast::kernel_outputs(fc);
                        flex_fcon = coll[3];
                        ovf_coll = coll[2];
                        have_ovf = true;
                    }

                    if (ctx->uses_gpu_solver) {
                        int scratch_sz = ctx->solver_scratch_size;
                        std::vector<mx::array> solver;
                        {
                            std::vector<mx::array> solver_in = {qM_flat, qfrc_smooth_flat, cdof_flat,
                                 mx::flatten(fwd[2]),
                                 mx::astype(mx::flatten(qvel_batch), mx::float32),
                                 coll[0], coll[1],
                                 ctx->solver_pair_props, ctx->solver_body_dof_masks,
                                 ctx->solver_body_rootid,
                                 mx::astype(mx::flatten(qpos_batch), mx::float32),
                                 ctx->solver_limit_tab, ctx->solver_fric_tab, ctx->solver_eq_tab};
                            if (ctx->solver_ntlim + ctx->solver_ntfl + ctx->solver_nteq > 0) { solver_in.push_back(fwd[8]); solver_in.push_back(ctx->ten_lim_tab); solver_in.push_back(ctx->ten_fric_tab); }
                            if (!ctx->solver_cw.empty()) { solver_in.push_back(ctx->solver_cw_tab); solver_in.push_back(mx::flatten(kin[0])); solver_in.push_back(mx::flatten(kin[2])); solver_in.push_back(mx::flatten(kin[1])); }
                            if (ctx->eq_toggle_in_kernel) solver_in.push_back(ctx->et->act_a);
                            if (ctx->er) {
                                const int rf = ctx->er->flags;
                                if (rf & mkx_kernels::DR_BASE) solver_in.push_back(ctx->er->fric_a);
                                if (rf & mkx_kernels::DR_CONTACT) solver_in.push_back(ctx->er->csr_a);
                                if (rf & mkx_kernels::DR_JOINT_LIMIT) solver_in.push_back(ctx->er->jlsr_a);
                                if (rf & mkx_kernels::DR_INVWEIGHT) { solver_in.push_back(ctx->er->body_iw); solver_in.push_back(ctx->er->mass_a); }
                            }
                            if (ctx->solver_warmstart) solver_in.push_back(mx::astype(mx::flatten(state[3]), mx::float32));  // 前stepのqacc(SoA)
                            if (ctx->block_m_size > 0) solver_in.push_back(ctx->block_m_dof_tab);
                            if (ctx->solver_sparse) solver_in.push_back(ctx->solver_pair_dofs);
                            if (ctx->solver_island) solver_in.push_back(ctx->island_tab);
                            if (ctx->flex_coll_kernel) solver_in.push_back(flex_fcon);
                            if (ctx->flex_fe_rows > 0) solver_in.push_back(ctx->flex_edge_tab);
                            auto solver_raw = (*ctx->solver_kernel)(
                                mx::fast::kernel_inputs(solver_in),
                                mx::fast::kernel_shapes({{B * nv}, {B * scratch_sz}, {B * ctx->limits.max_con * (ctx->cfrc_wrench ? 6 : 1)}, {B * nv}, {B}}),
                                ctx->solver_island ? std::array<uint32_t, 3>{static_cast<uint32_t>(B * ctx->island_W), 1, 1} : std::array<uint32_t, 3>{static_cast<uint32_t>(B * nv), 1, 1}, ctx->solver_island ? std::array<uint32_t, 3>{static_cast<uint32_t>(ctx->island_W), 1, 1} : std::array<uint32_t, 3>{static_cast<uint32_t>(nv), 1, 1}
                            );
                            // shapeは毎step固定のため永続化(issue #14)。
                            MX_MARK_PERSISTENT(solver_raw[0], owner);
                            MX_MARK_PERSISTENT(solver_raw[1], owner);
                            MX_MARK_PERSISTENT(solver_raw[2], owner);
                            MX_MARK_PERSISTENT(solver_raw[3], owner);
                            MX_MARK_PERSISTENT(solver_raw[4], owner);
                            solver = mx::fast::kernel_outputs(solver_raw);
                            if (ctx->keep_scratch) {  // 評価済みの分は手放し、まだ評価前(syncまで溜まっている)stepの出力だけ握る
                                auto& ka = ctx->keep_alive;
                                ka.erase(std::remove_if(ka.begin(), ka.end(), [](const mx::array& a) { return a.node()->evaluated; }), ka.end());
                                ka.push_back(solver[1]);
                            }
                            solver_qacc = solver[3];
                            ovf_solver = solver[4];
                            have_solver_qacc = true;
                        }
                        qfrc_constraint_flat = solver[0];
                        prof_stage("solver", solver);
                        if (ctx->uses_gpu_collision || ctx->flex_coll_kernel) {
                        std::vector<mx::array> cfrc_in = {coll[0], coll[1], solver[2], ctx->solver_pair_props};
                        if (ctx->cfrc_wrench) { cfrc_in.push_back(mx::flatten(subtree_com_out)); cfrc_in.push_back(ctx->solver_body_rootid); }
                        if (want_con) { con_data_o = coll[0]; con_cnt_o = coll[1]; con_fn_o = solver[2]; }
                        auto cfrc_raw = (*ctx->cfrc_ext_kernel)(
                            mx::fast::kernel_inputs(cfrc_in),
                            mx::fast::kernel_shapes({{B * nb * 6}}),
                            std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "CFRC", 64u), 1, 1});
                        MX_MARK_PERSISTENT(cfrc_raw[0], owner);
                        cfrc_ext_flat = mx::fast::kernel_outputs(cfrc_raw)[0];
                        prof_stage("cfrc", {cfrc_ext_flat});
                        }
                    } else {
                        qfrc_constraint_flat = mx::zeros({B * nv});
                    }
                } else {
                    qfrc_constraint_flat = mx::zeros({B * nv});
                }
            } else {
                // ── Phase 2b: vmap(forward) (hybrid path for nv ≤ 80) ──
                auto xquat = kin_view(1, nb * 4, {B, nb, 4}, false);
                auto xmat  = kin_view(2, nb * 9, {B, nb, 3, 3}, false);
                auto gxpos = (ng > 0) ? kin_view(7, ng * 3, {B, ng, 3}, false) : mx::zeros({B, 1});
                auto gxmat = (ng > 0) ? kin_view(8, ng * 9, {B, ng, 3, 3}, false) : mx::zeros({B, 1});

                auto mid = vmapped_fwd({
                    qpos_batch, qvel_batch, ctrl_batch,
                    xpos, xquat, xmat, xipos, ximat,
                    xanchor, xaxis, gxpos, gxmat
                });
                // eulerはSoA(成分*B+env)で読むので、vmap経路のAoS出力を転置する
                qM_flat = mx::flatten(mx::transpose(mx::reshape(mid[0], {B, nv * nv})));
                qfrc_smooth_flat = mx::flatten(mx::transpose(mx::reshape(mid[1], {B, nv})));
                qfrc_constraint_flat = mx::flatten(mid[2]);
                subtree_com_out = mx::reshape(mid[4], {B, nb, 3});
                cinert_out = mx::reshape(mid[5], {B, nb, 10});
                cvel_out = mx::reshape(mid[6], {B, nb, 6});
                qfrc_actuator_out = mid[7];
                if (inv) return inverse_from_fwd(qM_flat, qfrc_smooth_flat, qfrc_actuator_out);
            }

            // ── Phase 3: GPU Euler ──
            std::vector<mx::array> euler_inputs = {
                mx::astype(qM_flat, mx::float32),
                mx::astype(qfrc_smooth_flat, mx::float32),
                mx::astype(qfrc_constraint_flat, mx::float32),
                mx::astype(mx::flatten(qvel_batch), mx::float32),
                mx::astype(mx::flatten(qpos_batch), mx::float32)
            };
            if (ctx->er && (ctx->er->flags & mkx_kernels::DR_DAMPING)) euler_inputs.push_back(ctx->er->dscale_a);
            if (ctx->euler_uses_ten) euler_inputs.push_back(ten_flat);
            if (ctx->euler_uses_ctrl) euler_inputs.push_back(mx::astype(mx::flatten(ctrl_batch), mx::float32));
            std::vector<mx::array> euler;
            auto grid = std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1};
            auto tgroup = std::array<uint32_t, 3>{env_threadgroup(B), 1, 1};
            // shapeは毎step固定のため全出力永続化(issue #14)。
            if (ctx->euler_acc_kernel.has_value() && have_solver_qacc) {
                auto raw = (*ctx->euler_acc_kernel)(mx::fast::kernel_inputs({solver_qacc, mx::astype(mx::flatten(qvel_batch), mx::float32), mx::astype(mx::flatten(qpos_batch), mx::float32)}), mx::fast::kernel_shapes({{B * nq}, {B * nv}, {B * nv}}), grid, tgroup);
                MX_MARK_PERSISTENT(raw[0], owner);
                MX_MARK_PERSISTENT(raw[1], owner);
                MX_MARK_PERSISTENT(raw[2], owner);
                euler = mx::fast::kernel_outputs(raw);
            } else if (ctx->euler_kernel.has_value()) {
                auto raw = (*ctx->euler_kernel)(mx::fast::kernel_inputs(euler_inputs), mx::fast::kernel_shapes({{B * nq}, {B * nv}, {B * nv}}), grid, tgroup);
                MX_MARK_PERSISTENT(raw[0], owner);
                MX_MARK_PERSISTENT(raw[1], owner);
                MX_MARK_PERSISTENT(raw[2], owner);
                euler = mx::fast::kernel_outputs(raw);
            } else if (ctx->euler_tree_T > 0) {
                euler_inputs.push_back(ctx->euler_tree_tab);
                if (ctx->skip.on) { euler_inputs.push_back(skip_sleep); euler_inputs.push_back(sleep_wake ? *sleep_wake : mx::ones({std::max(ctx->skip.S, 1) * B})); }  // 起こす印が無い経路では全部起こされた扱い(飛ばさない)
                auto raw = (*ctx->euler_devmem_kernel)(mx::fast::kernel_inputs(euler_inputs), mx::fast::kernel_shapes({{B * nq}, {B * nv}, {B * nv}}),
                    std::array<uint32_t, 3>{static_cast<uint32_t>(B * mkx_kernels::tree_fwd_ty(ctx->euler_tree_T)), 1, 1}, std::array<uint32_t, 3>{static_cast<uint32_t>(mkx_kernels::tree_fwd_ty(ctx->euler_tree_T) * mkx_kernels::tree_euler_ln(ctx->euler_tree_T, B)), 1, 1});
                MX_MARK_PERSISTENT(raw[0], owner);
                MX_MARK_PERSISTENT(raw[1], owner);
                MX_MARK_PERSISTENT(raw[2], owner);
                euler = mx::fast::kernel_outputs(raw);
            } else {
                auto raw = (*ctx->euler_devmem_kernel)(mx::fast::kernel_inputs(euler_inputs), mx::fast::kernel_shapes({{B * nq}, {B * nv}, {B * nv}, {B * nv * nv}}), grid, tgroup);
                MX_MARK_PERSISTENT(raw[0], owner);
                MX_MARK_PERSISTENT(raw[1], owner);
                MX_MARK_PERSISTENT(raw[2], owner);
                MX_MARK_PERSISTENT(raw[3], owner);
                euler = mx::fast::kernel_outputs(raw);
            }

            prof_stage("euler", euler);
            auto new_qpos = mx::reshape(euler[0], {B, nq});
            auto new_qvel = mx::reshape(euler[1], {B, nv});
            std::optional<mx::array> sleep_next;
            if (ctx->sleep_slots > 0 && sleep_wake) {
                // sleep: 眠っていて起こされなかった物体は積分結果を捨てて元に戻し、速さがしきい値未満のstepが続いたら眠らせる(1回のdispatch)
                auto raw = (*ctx->sleep_kernel)(
                    mx::fast::kernel_inputs({mx::astype(mx::flatten(qpos_batch), mx::float32), mx::flatten(new_qpos), mx::flatten(new_qvel), sleep_in, *sleep_wake}),
                    mx::fast::kernel_shapes({{B * nq}, {B * nv}, {2 * ctx->sleep_slots * B}}), std::array<uint32_t, 3>{static_cast<uint32_t>(B) * 64u, 1, 1}, std::array<uint32_t, 3>{64u, 1, 1});
                MX_MARK_PERSISTENT(raw[0], owner);
                MX_MARK_PERSISTENT(raw[1], owner);
                MX_MARK_PERSISTENT(raw[2], owner);
                auto so = mx::fast::kernel_outputs(raw);
                new_qpos = mx::reshape(so[0], {B, nq});
                new_qvel = mx::reshape(so[1], {B, nv});
                sleep_next = so[2];
            }
            auto xpos_out = kin_view(0, nb * 3, {B, nb, 3}, false);
            auto xquat_out = kin_view(1, nb * 4, {B, nb, 4}, false);
            if (cfrc_ext_flat.size() != static_cast<int64_t>(B) * nb * 6) cfrc_ext_flat = mx::zeros({B * nb * 6});
            auto cfrc_ext_out = mx::reshape(cfrc_ext_flat, {B, nb, 6});

            std::vector<mx::array> out = {new_qpos, new_qvel, xpos_out, xquat_out,
                    subtree_com_out, cinert_out, cvel_out,
                    qfrc_actuator_out, cfrc_ext_out};
            if constexpr (kRk4) out.push_back(euler[2]);  // この状態のqacc(AoS、B*nv)。RK4は[9]を固定で読むので超過カウンタより前
            if (have_ovf || want_con) { out.push_back(ovf_coll); out.push_back(ovf_solver); }  // touch用の接触配列が続くときは位置固定のため常に出す(超過経路が無ければsize 1のダミー)
            if (want_con) {  // 接触が無いモデルは空配列(size 0)を返す
                out.push_back(con_data_o ? *con_data_o : mx::zeros({0}));
                out.push_back(con_cnt_o ? *con_cnt_o : mx::zeros({0}));
                out.push_back(con_fn_o ? *con_fn_o : mx::zeros({0}));
            }
            if (ctx->solver_warmstart) out.push_back(have_solver_qacc ? solver_qacc : mx::zeros({B * nv}));  // 次stepのqacc_prev(位置固定のため必ず末尾)
            if (ctx->sleep_slots > 0) out.push_back(sleep_next ? *sleep_next : sleep_in);  // 次stepのsleep状態(sleepの印を出せない経路では今の状態のまま)
            return out;
        };
        };
        StepFn pipeline = make_pipeline(std::false_type{}, owner);
        if (!ctx->rk4_advance.empty()) {
            if (!use_gpu_fwd) throw std::runtime_error("RK4 needs the GPU forward kernel");
            pipeline = make_rk4_step(ctx, B, nq, nv, [&](int k) { return make_pipeline(std::true_type{}, static_cast<const char*>(owner) + k); });
        }

        // mx::compile fuses ops (reshape, astype, etc.) in the computation graph.
        // For nv≤80 (vmap path), this provides significant speedup by fusing many
        // small ops. For nv>80 (all-GPU path), custom kernels already do bulk work
        // per dispatch and mx::compile can deadlock with the large solver kernel.
        if (!use_gpu_fwd) {
            auto compiled = mx::compile(pipeline);
            return compiled;
        }
        return pipeline;
    }

    // GPU kernels could not be built for this model.
    throw std::runtime_error(
        "GPU kernels not available for this model (nv=" + std::to_string(nv) +
        ", nbody=" + std::to_string(nb) + "). "
        "Device-memory Euler requires nv <= " + std::to_string(EULER_DEVMEM_MAX_NV) +
        ". Use CPU batched mode instead.");
}

} // namespace mjmlx

// ── CPU batched helpers (used by C API and Python bindings) ──────────────────

// CPU batched: gather state from N mjData* into BatchedSim mx::array fields.
MJMLX_API void cpu_gather_state(MjmlxBatchedSim* handle) {
    auto& s = handle->sim;
    int B = s.num_envs;
    const mjModel* m = handle->cpu_model;
    int nq = m->nq, nv = m->nv, nb = m->nbody;

    std::vector<float> qp(B * nq), qv(B * nv);
    std::vector<float> xp(B * nb * 3), sc(B * nb * 3);
    std::vector<float> xq(B * nb * 4);
    std::vector<float> ci(B * nb * 10), cv(B * nb * 6);
    std::vector<float> qa(B * nv), ce(B * nb * 6);

    for (int i = 0; i < B; i++) {
        const mjData* d = handle->cpu_datas[i];
        for (int j = 0; j < nq; j++) qp[i*nq + j] = (float)d->qpos[j];
        for (int j = 0; j < nv; j++) qv[i*nv + j] = (float)d->qvel[j];
        for (int j = 0; j < nb*3; j++) xp[i*nb*3 + j] = (float)d->xpos[j];
        for (int j = 0; j < nb*4; j++) xq[i*nb*4 + j] = (float)d->xquat[j];
        for (int j = 0; j < nb*3; j++) sc[i*nb*3 + j] = (float)d->subtree_com[j];
        for (int j = 0; j < nb*10; j++) ci[i*nb*10 + j] = (float)d->cinert[j];
        for (int j = 0; j < nb*6; j++) cv[i*nb*6 + j] = (float)d->cvel[j];
        for (int j = 0; j < nv; j++) qa[i*nv + j] = (float)d->qfrc_actuator[j];
        for (int j = 0; j < nb*6; j++) ce[i*nb*6 + j] = (float)d->cfrc_ext[j];
    }

    s.qpos = mx::reshape(mx::array(qp.data(), {B*nq}, mx::float32), {B, nq});
    s.qvel = mx::reshape(mx::array(qv.data(), {B*nv}, mx::float32), {B, nv});
    s.xpos = mx::reshape(mx::array(xp.data(), {B*nb*3}, mx::float32), {B, nb, 3});
    s.xquat = mx::reshape(mx::array(xq.data(), {B*nb*4}, mx::float32), {B, nb, 4});
    s.subtree_com = mx::reshape(mx::array(sc.data(), {B*nb*3}, mx::float32), {B, nb, 3});
    s.cinert = mx::reshape(mx::array(ci.data(), {B*nb*10}, mx::float32), {B, nb, 10});
    s.cvel = mx::reshape(mx::array(cv.data(), {B*nb*6}, mx::float32), {B, nb, 6});
    s.qfrc_actuator = mx::reshape(mx::array(qa.data(), {B*nv}, mx::float32), {B, nv});
    s.cfrc_ext = mx::reshape(mx::array(ce.data(), {B*nb*6}, mx::float32), {B, nb, 6});
}

// CPU batched: sync qpos/qvel mx::arrays back to mjData instances.
MJMLX_API void cpu_sync_state(MjmlxBatchedSim* handle) {
    auto& s = handle->sim;
    int B = s.num_envs;
    const mjModel* m = handle->cpu_model;
    int nq = m->nq, nv = m->nv;

    mx::eval(s.qpos, s.qvel);
    const float* qp = s.qpos.data<float>();
    const float* qv = s.qvel.data<float>();

    for (int i = 0; i < B; i++) {
        mjData* d = handle->cpu_datas[i];
        for (int j = 0; j < nq; j++) d->qpos[j] = (double)qp[i*nq + j];
        for (int j = 0; j < nv; j++) d->qvel[j] = (double)qv[i*nv + j];
    }
}

// CPU batched: step all environments in parallel (GCD dispatch_apply on Apple, std::thread elsewhere).
MJMLX_API void cpu_batched_step(MjmlxBatchedSim* handle, const float* ctrl_flat, int frame_skip) {
    int B = handle->sim.num_envs;
    mjModel* m = handle->cpu_model;
    int nu = m->nu;

    auto step_one = [&](size_t i) {
        mjData* d = handle->cpu_datas[i];
        if (ctrl_flat && nu > 0) {
            for (int j = 0; j < nu; j++)
                d->ctrl[j] = (double)ctrl_flat[i * nu + j];
        }
        for (int fs = 0; fs < frame_skip; fs++)
            mj_step(m, d);
    };

#if defined(__APPLE__)
    dispatch_apply((size_t)B,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
        ^(size_t i) { step_one(i); }
    );
#else
    unsigned n_threads = std::min<unsigned>(std::thread::hardware_concurrency(), (unsigned)B);
    if (n_threads <= 1) {
        for (size_t i = 0; i < (size_t)B; i++) step_one(i);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; t++) {
            pool.emplace_back([&, t]() {
                for (size_t i = t; i < (size_t)B; i += n_threads) step_one(i);
            });
        }
        for (auto& th : pool) th.join();
    }
#endif
}

// ホストのenv主配列をカーネルが読むSoA(成分*B+env)へ転置してGPUへ上げる。
namespace mjmlx {
void EnvRand::upload() {
    auto soa = [&](const std::vector<float>& h, int per) {
        std::vector<float> t(h.size());
        for (int e = 0; e < B; e++) for (int k = 0; k < per; k++) t[(size_t)k * B + e] = h[(size_t)e * per + k];
        return mx::array(t.data(), {(int)t.size()}, mx::float32);
    };
    std::vector<mx::array> ev;
    if (flags & mkx_kernels::DR_BASE) {
        mass_a = soa(mass, nb);
        com_a = soa(com, nb * 3);
        fric_a = mx::array(fric.data(), {B}, mx::float32);
        gain_a = soa(gain, std::max(nu, 1));
        ev.insert(ev.end(), {mass_a, com_a, fric_a, gain_a});
        if (nfree > 0) { drag_a = soa(drag, nfree); ev.push_back(drag_a); }
    }
    if (flags & mkx_kernels::DR_DAMPING) { dscale_a = soa(dscale, nv); ev.push_back(dscale_a); }
    if (flags & mkx_kernels::DR_ARMATURE) { ascale_a = soa(ascale, nv); ev.push_back(ascale_a); }
    if (flags & mkx_kernels::DR_STIFFNESS) { kscale_a = soa(kscale, nv); ev.push_back(kscale_a); }
    if (flags & mkx_kernels::DR_GRAVITY) { grav_a = soa(grav, 3); ev.push_back(grav_a); }
    if (flags & mkx_kernels::DR_GEOM_SIZE) { gsize_a = soa(gsize, ng * 3); ev.push_back(gsize_a); }
    if (flags & mkx_kernels::DR_TENDON_DAMPING) { tdscale_a = soa(tdscale, std::max(nten, 1)); ev.push_back(tdscale_a); }
    if (flags & mkx_kernels::DR_ACT_DAMPING) { adscale_a = soa(adscale, std::max(nu, 1)); ev.push_back(adscale_a); }
    if (flags & mkx_kernels::DR_JOINT_LIMIT) { jlsr_a = mx::array(jlsr.data(), {(int)jlsr.size()}, mx::float32); ev.push_back(jlsr_a); }
    if (flags & mkx_kernels::DR_CONTACT) { csr_a = mx::array(csr.data(), {(int)csr.size()}, mx::float32); ev.push_back(csr_a); }
    for (auto& a : ev) mx::eval(a);
}

void EqToggle::upload() {
    std::vector<float> t(act.size());
    for (int e = 0; e < B; e++) for (int k = 0; k < neq; k++) t[(size_t)k * B + e] = act[(size_t)e * neq + k];
    act_a = mx::array(t.data(), {(int)std::max<size_t>(t.size(), 1)}, mx::float32);
    mx::eval(act_a);
}

// FILTER/FILTEREXACT/INTEGRATORのactuatorがあればactivationカーネルを作ってsim.act/act_stepを設定する。無ければ何もしない(追加コスト0)。
static void setup_activation(BatchedSim& sim, const Model& m) {
    if (m.nu == 0 || m.na == 0 || m.actuator_dyntype.size() == 0 || m.actuator_actadr.size() == 0) return;
    if (m.opt.disableflags & DisableBit::ACTUATION) return;  // MuJoCoはmj_fwdActuationを丸ごとスキップ(act_dot=0、actは進まない)
    mx::eval(m.actuator_dyntype, m.actuator_dynprm, m.actuator_actadr, m.actuator_actlimited, m.actuator_actearly, m.actuator_actrange, m.actuator_ctrllimited, m.actuator_ctrlrange);
    const int* dyn = m.actuator_dyntype.data<int>();
    const float* prm = m.actuator_dynprm.data<float>();
    const int* adr = m.actuator_actadr.data<int>();
    const int* alim = m.actuator_actlimited.data<int>();
    const float* arange = m.actuator_actrange.data<float>();
    const int* early = m.actuator_actearly.data<int>();
    const int* clim = m.actuator_ctrllimited.data<int>();
    const float* crange = m.actuator_ctrlrange.data<float>();
    const bool clamp_ctrl = !(m.opt.disableflags & DisableBit::CLAMPCTRL);
    std::vector<mkx_kernels::ActuatorDyn> acts(m.nu);
    bool any = false;
    for (int i = 0; i < m.nu; i++) {
        auto& a = acts[i];
        a.dyntype = dyn[i]; a.adr = adr[i]; a.tau = prm[i * 10]; a.tau_deact = prm[i * 10 + 1]; a.smoothing = prm[i * 10 + 2];
        a.ctrllimited = clamp_ctrl && clim[i]; a.actlimited = alim[i] != 0; a.actearly = early[i] != 0;
        a.ctrlrange[0] = crange[i * 2]; a.ctrlrange[1] = crange[i * 2 + 1];
        a.actrange[0] = arange[i * 2]; a.actrange[1] = arange[i * 2 + 1];
        if (a.adr >= 0 && a.dyntype >= 1 && a.dyntype <= 4) any = true;
    }
    if (!any) return;
    const int B = sim.num_envs, nu = m.nu, na = m.na;
    auto kernel = std::make_shared<KernelFn>(mkx_kernels::make_activation_kernel(nu, na, m.opt.timestep, acts));
    sim.act = mx::zeros({B, na});
    sim.act_step = [kernel, B, nu, na](const mx::array& ctrl, const mx::array& act) {
        auto raw = (*kernel)(mx::fast::kernel_inputs({mx::flatten(ctrl), mx::flatten(act)}),
            mx::fast::kernel_shapes({mx::Shape{B * nu}, mx::Shape{B * na}}),
            std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B, "ACT", 64u), 1, 1});
        return mx::fast::kernel_outputs(raw);
    };
}
} // namespace mjmlx

// ── C API ────────────────────────────────────────────────────────────────────

extern "C" {

MJMLX_API MjmlxBatchedSim* mjmlx_batched_create(
    const MjmlxModel* model, const MjmlxBatchedConfig* config)
{
    if (!model || !config) return nullptr;
    try {
        auto* handle = new MjmlxBatchedSim();
        handle->sim.model = &model->model;
        handle->sim.num_envs = config->num_envs;
        handle->sim.config = *config;

        int B = config->num_envs;
        int nq = model->model.nq, nv = model->model.nv;

        if (config->use_gpu == 0 && model->mj_model) {
            // CPU path: N independent mjData* with dispatch_apply stepping
            handle->cpu_mode = true;
            handle->cpu_model = model->mj_model;
            handle->cpu_datas.resize(B);
            for (int i = 0; i < B; i++) {
                handle->cpu_datas[i] = mj_makeData(model->mj_model);
                if (!handle->cpu_datas[i]) {
                    delete handle;
                    return nullptr;
                }
            }
            if (config->solver_iterations > 0)
                handle->cpu_model->opt.iterations = config->solver_iterations;

            // Initialize mx::array state from default qpos0/zero qvel
            std::vector<mx::array> qpos_list, qvel_list;
            for (int i = 0; i < B; i++) {
                qpos_list.push_back(model->model.qpos0);
                qvel_list.push_back(mx::zeros({nv}));
            }
            handle->sim.qpos = mx::stack(qpos_list);
            handle->sim.qvel = mx::stack(qvel_list);
            {
                // fix_mjmlx_batched_init_derived: 未初期化mx::array({})読み出し対策でゼロ/恒等クォータニオン初期化。
                int nb = model->model.nbody;
                std::vector<float> xq0(static_cast<size_t>(B) * nb * 4, 0.0f);
                for (size_t i = 0; i < xq0.size(); i += 4) xq0[i] = 1.0f;  // wxyz恒等クォータニオン
                handle->sim.xpos = mx::zeros({B, nb, 3});
                handle->sim.xquat = mx::reshape(mx::array(xq0.data(), {static_cast<int>(xq0.size())}, mx::float32), {B, nb, 4});
                handle->sim.subtree_com = mx::zeros({B, nb, 3});
                handle->sim.cinert = mx::zeros({B, nb, 10});
                handle->sim.cvel = mx::zeros({B, nb, 6});
                handle->sim.qfrc_actuator = mx::zeros({B, nv});
                handle->sim.cfrc_ext = mx::zeros({B, nb, 6});
            }
        } else {
            // GPU path: compiled + vmapped MLX step function
            // 全envが同一のqpos0/zero qvelなのでstack()のO(B)回concatenateループを避け、ホスト側でB個複製した1本の配列を直接作る(初期化がO(B)dispatchからO(1)になる)。
            mx::eval(model->model.qpos0);
            const float* q0 = model->model.qpos0.data<float>();
            std::vector<float> qp0(static_cast<size_t>(B) * nq);
            for (int i = 0; i < B; i++) std::copy(q0, q0 + nq, qp0.begin() + static_cast<size_t>(i) * nq);
            handle->sim.qpos = mx::reshape(mx::array(qp0.data(), {B * nq}, mx::float32), {B, nq});
            handle->sim.qvel = mx::zeros({B, nv});
            {
                // fix_mjmlx_batched_init_derived: 未初期化mx::array({})読み出し対策でゼロ/恒等クォータニオン初期化。
                int nb = model->model.nbody;
                std::vector<float> xq0(static_cast<size_t>(B) * nb * 4, 0.0f);
                for (size_t i = 0; i < xq0.size(); i += 4) xq0[i] = 1.0f;  // wxyz恒等クォータニオン
                handle->sim.xpos = mx::zeros({B, nb, 3});
                handle->sim.xquat = mx::reshape(mx::array(xq0.data(), {static_cast<int>(xq0.size())}, mx::float32), {B, nb, 4});
                handle->sim.subtree_com = mx::zeros({B, nb, 3});
                handle->sim.cinert = mx::zeros({B, nb, 10});
                handle->sim.cvel = mx::zeros({B, nb, 6});
                handle->sim.qfrc_actuator = mx::zeros({B, nv});
                handle->sim.cfrc_ext = mx::zeros({B, nb, 6});
            }

            if (config->domain_rand) {
                namespace dr = mjmlx::mkx_kernels;
                static_assert(MJMLX_DR_BASE == dr::DR_BASE && MJMLX_DR_DAMPING == dr::DR_DAMPING && MJMLX_DR_ARMATURE == dr::DR_ARMATURE && MJMLX_DR_STIFFNESS == dr::DR_STIFFNESS &&
                              MJMLX_DR_GRAVITY == dr::DR_GRAVITY && MJMLX_DR_CONTACT == dr::DR_CONTACT && MJMLX_DR_GEOM_SIZE == dr::DR_GEOM_SIZE && MJMLX_DR_INVWEIGHT == dr::DR_INVWEIGHT && MJMLX_DR_JOINT_LIMIT == dr::DR_JOINT_LIMIT && MJMLX_DR_TENDON_DAMPING == dr::DR_TENDON_DAMPING && MJMLX_DR_ACT_DAMPING == dr::DR_ACT_DAMPING, "MJMLX_DR_*とカーネル側のビットがずれている");
                const int flags = config->domain_rand;
                if ((flags & dr::DR_INVWEIGHT) && !(flags & dr::DR_BASE)) {
                    fprintf(stderr, "mjmlx_batched_create error: MJMLX_DR_INVWEIGHT needs MJMLX_DR_BASE (mass scale)\n");
                    delete handle;
                    return nullptr;
                }
                if ((flags & (dr::DR_TENDON_DAMPING | dr::DR_ACT_DAMPING)) && (model->model.opt.integrator == mjmlx::IntegratorType::IMPLICIT || model->model.opt.integrator == mjmlx::IntegratorType::IMPLICITFAST)) {
                    fprintf(stderr, "mjmlx_batched_create error: MJMLX_DR_TENDON_DAMPING / MJMLX_DR_ACT_DAMPING do not support implicit integrators (the dense D uses nominal damping)\n");
                    delete handle;
                    return nullptr;
                }
                auto er = std::make_shared<mjmlx::EnvRand>();
                er->flags = flags;
                er->B = B; er->ng = model->model.ngeom; er->nb = model->model.nbody; er->nu = model->model.nu; er->nv = nv;
                er->mass.assign((size_t)B * er->nb, 1.0f);
                er->com.assign((size_t)B * er->nb * 3, 0.0f);
                er->fric.assign((size_t)B, 1.0f);
                er->gain.assign((size_t)B * std::max(er->nu, 1), 1.0f);
                if ((flags & dr::DR_BASE) && model->mj_model) {
                    for (int j = 0; j < model->mj_model->njnt; j++)
                        if (model->mj_model->jnt_type[j] == mjJNT_FREE) er->free_dof.push_back(model->mj_model->jnt_dofadr[j]);
                }
                er->nfree = (int)er->free_dof.size();
                er->drag.assign((size_t)B * er->nfree, 0.0f);
                er->nten = model->model.ntendon;
                er->tdscale.assign((size_t)B * std::max(er->nten, 1), 1.0f);
                er->adscale.assign((size_t)B * std::max(er->nu, 1), 1.0f);
                er->dscale.assign((size_t)B * nv, 1.0f);
                er->ascale.assign((size_t)B * nv, 1.0f);
                er->kscale.assign((size_t)B * nv, 1.0f);
                er->grav.resize((size_t)B * 3);
                for (int e = 0; e < B; e++) for (int k = 0; k < 3; k++) er->grav[e * 3 + k] = (model->model.opt.gravity.size() > 0 && !(model->model.opt.disableflags & mjmlx::DisableBit::GRAVITY)) ? (mx::eval(model->model.opt.gravity), model->model.opt.gravity.data<float>()[k]) : 0.0f;
                // 接触solref/solimpの初期値: 最初の接触ペアの値(ペアが無ければMuJoCo既定)
                float c0[7] = {0.02f, 1.0f, 0.9f, 0.95f, 0.001f, 0.5f, 2.0f};
                model->model.init_cache();
                if (!model->model.cache.collision_pairs.empty()) {
                    const auto& cp = model->model.cache.collision_pairs[0];
                    c0[0] = cp.solref[0]; c0[1] = cp.solref[1];
                    for (int k = 0; k < 5; k++) c0[2 + k] = cp.solimp[k];
                }
                if (flags & dr::DR_GEOM_SIZE) {
                    if (!model->mj_model) { fprintf(stderr, "mjmlx_batched_create error: DR_GEOM_SIZE needs the mjModel\n"); delete handle; return nullptr; }
                    er->gsize.resize((size_t)B * er->ng * 3);
                    for (int e = 0; e < B; e++) for (int k = 0; k < er->ng * 3; k++) er->gsize[(size_t)e * er->ng * 3 + k] = (float)model->mj_model->geom_size[k];
                }
                if (flags & dr::DR_JOINT_LIMIT) {
                    int nl = 0, nbl = 0;
                    const auto lt = build_solver_limit_table(model->model, nl, nbl);  // solverが読む行(hinge/slide→ball)と同じ並び。5..11列がsolref(2)+solimp(5)
                    er->nlimj = nl + nbl;
                    er->jlsr.resize((size_t)B * er->nlimj * 7);
                    for (int e = 0; e < B; e++) for (int l = 0; l < er->nlimj; l++) std::copy(lt.begin() + l * 13 + 5, lt.begin() + l * 13 + 12, er->jlsr.begin() + ((size_t)e * er->nlimj + l) * 7);
                    if (er->jlsr.empty()) er->jlsr.push_back(0.0f);
                }
                er->csr.resize((size_t)B * 7);
                for (int e = 0; e < B; e++) std::copy(c0, c0 + 7, er->csr.begin() + e * 7);
                er->upload();
                handle->sim.env_rand = er;
            }
            if (config->eq_toggle) {
                auto et = std::make_shared<mjmlx::EqToggle>();
                et->B = B; et->neq = model->model.neq;
                et->act.resize((size_t)B * et->neq);
                for (int e = 0; e < B; e++)
                    for (int k = 0; k < et->neq; k++)
                        et->act[(size_t)e * et->neq + k] = (model->model.eq_active0.empty() || model->model.eq_active0[k]) ? 1.0f : 0.0f;
                et->upload();
                handle->sim.eq_toggle = et;
            }
            if (model->mj_model && model->mj_model->nmocap > 0) {
                const mjModel* mm = model->mj_model;
                auto mc = std::make_shared<mjmlx::MocapBuf>();
                mc->B = B; mc->nmocap = (int)mm->nmocap;
                mc->body.assign(mc->nmocap, 0);
                mc->init.assign((size_t)mc->nmocap * 7, 0.f);
                for (int b = 0; b < mm->nbody; b++) {
                    int k = mm->body_mocapid[b];
                    if (k < 0) continue;
                    mc->body[k] = b;
                    for (int i = 0; i < 3; i++) mc->init[k * 7 + i] = (float)mm->body_pos[b * 3 + i];
                    for (int i = 0; i < 4; i++) mc->init[k * 7 + 3 + i] = (float)mm->body_quat[b * 4 + i];
                }
                mc->host.resize((size_t)B * mc->nmocap * 7);
                for (int e = 0; e < B; e++) std::copy(mc->init.begin(), mc->init.end(), mc->host.begin() + (size_t)e * mc->nmocap * 7);
                mc->upload();
                handle->sim.mocap = mc;
            }
            model->model.init_cache();
            const bool flex_con = !model->model.flex.cpairs.empty();  // flexの接触は1要素ごとに出るため既定の上限(128/256)では足りない
            const auto limits = mjmlx::mkx_kernels::solver_limits(nv, (int)model->model.cache.free_joints.size(), config->max_contacts > 0 ? config->max_contacts : (flex_con ? 512 : 0), config->max_constraints > 0 ? config->max_constraints : (flex_con ? 1024 : 0), config->cg_iterations);
            handle->sim.max_contacts = limits.max_con;
            const float sleep_tol_cfg = model->model.opt.sleep_enable ? model->model.opt.sleep_tolerance : config->sleep_tolerance;  // MJCFの<flag sleep="enable"/>を優先し、無いときだけConfigの値
            handle->sim.compiled_step = mjmlx::make_batched_step(
                model->model, B, config->use_gpu, config->solver_iterations, &handle->sim, &handle->sim.kinematics, handle->sim.env_rand, handle->sim.mocap, config->cfrc_wrench != 0, handle->sim.eq_toggle, &handle->sim.solver_warmstart, limits.max_con, limits.max_efc, limits.cg_iters,
                sleep_tol_cfg,
                config->sleep_steps > 0 ? config->sleep_steps : 25, &handle->sim.sleep_slots, config->legacy != 0);
            if (handle->sim.sleep_slots > 0) handle->sim.sleep_state = mx::zeros({2 * handle->sim.sleep_slots * B});
            if (handle->sim.solver_warmstart) handle->sim.qacc_prev = mx::zeros({B * model->model.nv});
            handle->mj_model = model->mj_model;
            handle->sim.sensor = mjmlx::make_sensor_ctx(model->mj_model, B);
            mjmlx::setup_activation(handle->sim, model->model);
        }

        return handle;
    } catch (const std::exception& e) {
        fprintf(stderr, "mjmlx_batched_create error: %s\n", e.what());
        return nullptr;
    }
}

// MJMLX_WARN_OVERFLOW=1のときだけ、step毎に超過カウンタをevalして(同期あり)初回超過で1回だけstderrに警告する。既定では何もしない。
static bool warn_overflow_on() { static const bool on = getenv("MJMLX_WARN_OVERFLOW") && atoi(getenv("MJMLX_WARN_OVERFLOW")) != 0; return on; }
static void check_overflow_warn(const mjmlx::BatchedSim& s) {
    static bool warned = false;
    if (warned || s.overflow_coll.size() != s.num_envs || s.overflow_solver.size() != s.num_envs) return;
    mx::array c = s.overflow_coll, v = s.overflow_solver;
    mx::eval(c, v);
    double tc = 0, tv = 0; int ne = 0;
    for (int e = 0; e < s.num_envs; e++) { tc += c.data<float>()[e]; tv += v.data<float>()[e]; if (c.data<float>()[e] + v.data<float>()[e] > 0) ne++; }
    if (tc + tv > 0) {
        warned = true;
        fprintf(stderr, "[mjmlx WARNING] contact overflow: %d env(s), %.0f contact(s) dropped by collision buffer (max %d/env), %.0f by solver rows (shallowest penetrations dropped first). Raise max_contacts/max_constraints (env: MJMLX_MAX_CON/MJMLX_MAX_EFC) or reduce contacts. See mjmlx_batched_get_contact_overflow.\n", ne, tc, s.max_contacts, tv);
    }
}

static constexpr int kMaxPendingSubsteps = 4;  // 評価せずに溜めるsubstepの上限(高速経路)

MJMLX_API void mjmlx_batched_step_n(MjmlxBatchedSim* sim, const float* ctrl_flat, int n) {
    if (!sim) return;

    if (sim->cpu_mode) {
        for (int i = 0; i < n; i++) {
            cpu_sync_state(sim);
            cpu_batched_step(sim, ctrl_flat, 1);
            cpu_gather_state(sim);
        }
        return;
    }

    auto& s = sim->sim;
    int B = s.num_envs;
    int nu = s.model->nu;
    int ctrl_dim = std::max(1, nu);

    // 同じctrlをn回使うので配列は1つだけ作る(substepごとに作るとホスト->GPU転送のたびにキューの完了待ちが入る)
    mx::array ctrl = (ctrl_flat && nu > 0)
        ? mx::reshape(mx::array(ctrl_flat, {B * nu}, mx::float32), {B, nu})
        : (s.ctrl_held.size() > 0 ? s.ctrl_held : mx::zeros({B, ctrl_dim}));

    for (int i = 0; i < n; i++) {
        if (s.sensor) mjmlx::sensor_before_step(*s.sensor, s);
        mx::array ctrl_eff = ctrl;
        if (s.act_step) {
            auto ar = s.act_step(ctrl, s.act);
            ctrl_eff = ar[0];
            s.act = ar[1];
        }
        std::vector<mx::array> step_in = {s.qpos, s.qvel, ctrl_eff};
        if (s.solver_warmstart) step_in.push_back(s.qacc_prev);
        if (s.sleep_slots > 0) step_in.push_back(s.sleep_state);
        auto results = s.compiled_step(step_in);
        if (s.sleep_slots > 0) { s.sleep_state = results.back(); results.pop_back(); }  // sleep有効時のみ、次のsleep状態が出力の末尾(qacc_prevの後ろ)に付く
        s.qpos = results[0];
        s.qvel = results[1];
        if (results.size() > 2) s.xpos = results[2];
        if (results.size() > 3) s.xquat = results[3];
        if (results.size() > 4) s.subtree_com = results[4];
        if (results.size() > 5) s.cinert = results[5];
        if (results.size() > 6) s.cvel = results[6];
        if (results.size() > 7) s.qfrc_actuator = results[7];
        if (results.size() > 8) s.cfrc_ext = results[8];
        if (results.size() > 10) { s.overflow_coll = results[9]; s.overflow_solver = results[10]; }
        if (results.size() > 13) { s.con_data = results[11]; s.con_cnt = results[12]; s.con_fn = results[13]; }
        if (s.solver_warmstart) s.qacc_prev = results.back();  // warmstart時のみ、次のqacc_prevを(sleep状態の手前に)持つ
        if (warn_overflow_on()) check_overflow_warn(s);
    }
    // stepは遅延評価で、syncしないと全stepの中間バッファ(接触・ソルバのscratch等)がグラフに残りVRAMがstep数に比例して増える。
    // 高速経路のsimは一定substep溜まるごとに評価して履歴を切る(GPUはevalでしか走らないので、待ってもCPUと重なる処理は無く、むしろ速い)。
    s.pending_substeps += n;
    if (mjmlx::g_vram_fix_any && s.pending_substeps >= kMaxPendingSubsteps) mjmlx_batched_eval_state(sim);
}

MJMLX_API void mjmlx_batched_step(MjmlxBatchedSim* sim, const float* ctrl_flat) { mjmlx_batched_step_n(sim, ctrl_flat, 1); }

// inverse dynamics。現在のqpos/qvelと与えたqaccから qfrc_inverse(=M*qacc + qfrc_bias - qfrc_passive)を各envで出す。
// GPUは接触/limit/等式/frictionloss等の拘束力を含まない自由空間のみ(拘束がある状態ではMuJoCoのmj_inverseと一致しない)。CPUモードはmj_inverse(拘束込み)。
MJMLX_API void mjmlx_batched_inverse(MjmlxBatchedSim* sim, const float* qacc_in, float* qfrc_out) {
    if (!sim || !qacc_in || !qfrc_out) return;
    const int nv = sim->sim.model->nv, B = sim->sim.num_envs;
    if (nv == 0) return;
    if (sim->cpu_mode) {
        cpu_sync_state(sim);
        for (int i = 0; i < B; i++) {
            mjData* d = sim->cpu_datas[i];
            mj_forward(sim->cpu_model, d);
            for (int j = 0; j < nv; j++) d->qacc[j] = (double)qacc_in[i * nv + j];
            mj_inverse(sim->cpu_model, d);
            for (int j = 0; j < nv; j++) qfrc_out[i * nv + j] = (float)d->qfrc_inverse[j];
        }
        return;
    }
    auto& s = sim->sim;
    mx::eval(s.qpos, s.qvel);
    auto qacc = mx::reshape(mx::array(qacc_in, {B * nv}, mx::float32), {B, nv});
    std::vector<mx::array> inv_in = {s.qpos, s.qvel, mx::zeros({B, std::max(1, s.model->nu)}), qacc};
    if (s.solver_warmstart) inv_in.push_back(mx::zeros({1}));  // warmstart時はinverseを5入力で区別する
    if (s.sleep_slots > 0) inv_in.push_back(mx::zeros({1}));
    auto r = s.compiled_step(inv_in);
    mx::eval(r[0]);
    std::copy(r[0].data<float>(), r[0].data<float>() + (size_t)B * nv, qfrc_out);
}

MJMLX_API int mjmlx_batched_set_env_params(MjmlxBatchedSim* sim, const int* env_idx, int n, const float* mass_scale, const float* com_delta, const float* friction_scale, const float* gain_scale) {
    if (!sim || sim->cpu_mode || !sim->sim.env_rand || n < 0 || !(sim->sim.env_rand->flags & mjmlx::mkx_kernels::DR_BASE)) return -1;
    auto& er = *sim->sim.env_rand;
    if (!env_idx && n != er.B) return -1;
    for (int i = 0; i < n; i++) if (env_idx && (env_idx[i] < 0 || env_idx[i] >= er.B)) return -2;
    int nug = std::max(er.nu, 1);
    for (int i = 0; i < n; i++) {
        size_t e = env_idx ? (size_t)env_idx[i] : (size_t)i;
        if (mass_scale) std::copy(mass_scale + (size_t)i * er.nb, mass_scale + (size_t)(i + 1) * er.nb, er.mass.begin() + e * er.nb);
        if (com_delta) std::copy(com_delta + (size_t)i * er.nb * 3, com_delta + (size_t)(i + 1) * er.nb * 3, er.com.begin() + e * er.nb * 3);
        if (friction_scale) er.fric[e] = friction_scale[i];
        if (gain_scale && er.nu > 0) std::copy(gain_scale + (size_t)i * er.nu, gain_scale + (size_t)(i + 1) * er.nu, er.gain.begin() + e * nug);
    }
    er.upload();
    return 0;
}

MJMLX_API int mjmlx_batched_set_env_params_ex(MjmlxBatchedSim* sim, const int* env_idx, int n, const MjmlxEnvParamsEx* p) {
    namespace dr = mjmlx::mkx_kernels;
    if (!sim || sim->cpu_mode || !sim->sim.env_rand || n < 0 || !p) return -1;
    auto& er = *sim->sim.env_rand;
    if (!env_idx && n != er.B) return -1;
    for (int i = 0; i < n; i++) if (env_idx && (env_idx[i] < 0 || env_idx[i] >= er.B)) return -2;
    if ((p->dof_damping_scale && !(er.flags & dr::DR_DAMPING)) || (p->dof_armature_scale && !(er.flags & dr::DR_ARMATURE)) || (p->dof_stiffness_scale && !(er.flags & dr::DR_STIFFNESS)) ||
        ((p->joint_limit_solref || p->joint_limit_solimp) && !(er.flags & dr::DR_JOINT_LIMIT)) ||
        (p->tendon_damping_scale && !(er.flags & dr::DR_TENDON_DAMPING)) || (p->actuator_damping_scale && !(er.flags & dr::DR_ACT_DAMPING)) ||
        (p->gravity && !(er.flags & dr::DR_GRAVITY)) || (p->geom_size && !(er.flags & dr::DR_GEOM_SIZE)) || ((p->contact_solref || p->contact_solimp) && !(er.flags & dr::DR_CONTACT))) return -1;
    for (int i = 0; i < n; i++) {
        size_t e = env_idx ? (size_t)env_idx[i] : (size_t)i;
        auto cp = [&](const float* src, int per, std::vector<float>& dst) { if (src) std::copy(src + (size_t)i * per, src + (size_t)(i + 1) * per, dst.begin() + e * per); };
        cp(p->dof_damping_scale, er.nv, er.dscale);
        cp(p->dof_armature_scale, er.nv, er.ascale);
        cp(p->dof_stiffness_scale, er.nv, er.kscale);
        cp(p->gravity, 3, er.grav);
        cp(p->tendon_damping_scale, std::max(er.nten, 1), er.tdscale);
        cp(p->actuator_damping_scale, std::max(er.nu, 1), er.adscale);
        cp(p->geom_size, er.ng * 3, er.gsize);
        for (int l = 0; l < er.nlimj; l++) {
            if (p->joint_limit_solref) std::copy(p->joint_limit_solref + ((size_t)i * er.nlimj + l) * 2, p->joint_limit_solref + ((size_t)i * er.nlimj + l + 1) * 2, er.jlsr.begin() + (e * er.nlimj + l) * 7);
            if (p->joint_limit_solimp) std::copy(p->joint_limit_solimp + ((size_t)i * er.nlimj + l) * 5, p->joint_limit_solimp + ((size_t)i * er.nlimj + l + 1) * 5, er.jlsr.begin() + (e * er.nlimj + l) * 7 + 2);
        }
        if (p->contact_solref) std::copy(p->contact_solref + (size_t)i * 2, p->contact_solref + (size_t)(i + 1) * 2, er.csr.begin() + e * 7);
        if (p->contact_solimp) std::copy(p->contact_solimp + (size_t)i * 5, p->contact_solimp + (size_t)(i + 1) * 5, er.csr.begin() + e * 7 + 2);
    }
    er.upload();
    return 0;
}

// 自由関節ごとの二乗空気抵抗係数k[N s^2/m^2](F=-k|v|v)をenv別に設定する。drag_kは(n, nfree)。domain_rand=1のGPUシムのみ。戻り値: 0=成功, 負=失敗。
MJMLX_API int mjmlx_batched_set_free_drag(MjmlxBatchedSim* sim, const int* env_idx, int n, const float* drag_k) {
    if (!sim || sim->cpu_mode || !sim->sim.env_rand || n < 0 || !drag_k) return -1;
    auto& er = *sim->sim.env_rand;
    if (er.nfree == 0) return -3;
    if (!env_idx && n != er.B) return -1;
    for (int i = 0; i < n; i++) if (env_idx && (env_idx[i] < 0 || env_idx[i] >= er.B)) return -2;
    for (int i = 0; i < n; i++) {
        size_t e = env_idx ? (size_t)env_idx[i] : (size_t)i;
        std::copy(drag_k + (size_t)i * er.nfree, drag_k + (size_t)(i + 1) * er.nfree, er.drag.begin() + e * er.nfree);
    }
    er.upload();
    return 0;
}

// 等式拘束のenv別on/off。env_idx<0で全env。eq_toggle=1で作ったGPUシムのみ。戻り値: 0=OK, -1=無効/CPUモード, -2=env_idxかeq_idが範囲外。
MJMLX_API int mjmlx_batched_set_eq_active(MjmlxBatchedSim* sim, int env_idx, int eq_id, int active) {
    if (!sim || sim->cpu_mode || !sim->sim.eq_toggle) return -1;
    auto& et = *sim->sim.eq_toggle;
    if (env_idx >= et.B || eq_id < 0 || eq_id >= et.neq) return -2;
    for (int e = (env_idx < 0 ? 0 : env_idx); e < (env_idx < 0 ? et.B : env_idx + 1); e++) et.act[(size_t)e * et.neq + eq_id] = active ? 1.0f : 0.0f;
    et.upload();
    return 0;
}

MJMLX_API int mjmlx_batched_get_eq_active(const MjmlxBatchedSim* sim, int env_idx, int eq_id) {
    if (!sim || sim->cpu_mode || !sim->sim.eq_toggle) return -1;
    auto& et = *sim->sim.eq_toggle;
    if (env_idx < 0 || env_idx >= et.B || eq_id < 0 || eq_id >= et.neq) return -2;
    return et.act[(size_t)env_idx * et.neq + eq_id] > 0.5f ? 1 : 0;
}

MJMLX_API int mjmlx_batched_num_eq(const MjmlxBatchedSim* sim) { return (sim && sim->sim.eq_toggle) ? sim->sim.eq_toggle->neq : 0; }

MJMLX_API int mjmlx_batched_sleep_state(MjmlxBatchedSim* sim, float* out, int out_len) {
    if (!sim || sim->cpu_mode || sim->sim.sleep_slots <= 0) return 0;
    const int B = sim->sim.num_envs, S = sim->sim.sleep_slots;
    if (out && out_len >= B * S) {
        auto asl = mx::flatten(mx::transpose(mx::slice(mx::reshape(sim->sim.sleep_state, {2 * S, B}), {S, 0}, {2 * S, B})));  // [B,S]
        mx::eval(asl);
        std::copy(asl.data<float>(), asl.data<float>() + (size_t)B * S, out);
    }
    return S;
}

MJMLX_API int mjmlx_batched_num_free_joints(const MjmlxBatchedSim* sim) {
    return (sim && sim->sim.env_rand) ? sim->sim.env_rand->nfree : 0;
}

MJMLX_API void mjmlx_batched_get_state(
    const MjmlxBatchedSim* sim, float* qpos_out, float* qvel_out,
    int* nq_out, int* nv_out)
{
    if (!sim) return;
    auto& s = sim->sim;
    // cfrc_ext(接触力)も同じevalで一緒に評価する(別evalにするとsubmit+同期がもう1回要る)。envは毎stepで両方読む。
    if (s.cfrc_ext.size() > 0) mx::eval(s.qpos, s.qvel, s.cfrc_ext);
    else mx::eval(s.qpos, s.qvel);

    if (nq_out) *nq_out = s.model->nq;
    if (nv_out) *nv_out = s.model->nv;

    if (qpos_out) {
        auto p = s.qpos.data<float>();
        std::memcpy(qpos_out, p, s.num_envs * s.model->nq * sizeof(float));
    }
    if (qvel_out) {
        auto v = s.qvel.data<float>();
        std::memcpy(qvel_out, v, s.num_envs * s.model->nv * sizeof(float));
    }
}

// sleep状態の該当env(mask[i]!=0)を起こす(カウンタと眠りの印を0に戻す)。外から状態を書き換えたら必ず呼ぶ
static void sleep_wake_envs(mjmlx::BatchedSim& s, const int* mask) {
    if (s.sleep_slots <= 0) return;
    const int B = s.num_envs, S = s.sleep_slots;
    std::vector<float> keep(B);
    for (int i = 0; i < B; i++) keep[i] = mask[i] ? 0.0f : 1.0f;
    auto k = mx::reshape(mx::array(keep.data(), {B}, mx::float32), {1, B});
    s.sleep_state = mx::flatten(mx::multiply(mx::reshape(s.sleep_state, {2 * S, B}), k));
}
static void sleep_wake_all(mjmlx::BatchedSim& s) { if (s.sleep_slots > 0) s.sleep_state = mx::zeros({2 * s.sleep_slots * s.num_envs}); }

MJMLX_API void mjmlx_batched_set_state(MjmlxBatchedSim* sim, const float* qpos, const float* qvel) {
    if (!sim) return;

    if (sim->cpu_mode) {
        int nq = sim->cpu_model->nq, nv = sim->cpu_model->nv;
        for (int i = 0; i < sim->sim.num_envs; i++) {
            mjData* d = sim->cpu_datas[i];
            if (qpos) for (int j = 0; j < nq; j++) d->qpos[j] = (double)qpos[i * nq + j];
            if (qvel) for (int j = 0; j < nv; j++) d->qvel[j] = (double)qvel[i * nv + j];
        }
        cpu_gather_state(sim);
        return;
    }

    auto& s = sim->sim;
    int B = s.num_envs;
    if (qpos) s.qpos = mx::reshape(mx::array(qpos, {B * s.model->nq}, mx::float32), {B, s.model->nq});
    if (qvel) s.qvel = mx::reshape(mx::array(qvel, {B * s.model->nv}, mx::float32), {B, s.model->nv});
    sleep_wake_all(s);
}

MJMLX_API const float* mjmlx_batched_get_qpos(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.qpos);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nq;
    return sim->sim.qpos.data<float>();
}

MJMLX_API const float* mjmlx_batched_get_qvel(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.qvel);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nv;
    return sim->sim.qvel.data<float>();
}

MJMLX_API const float* mjmlx_batched_get_xpos(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.xpos);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 3;
    return sim->sim.xpos.data<float>();
}

MJMLX_API const float* mjmlx_batched_get_xquat(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.xquat);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 4;
    return sim->sim.xquat.data<float>();
}

MJMLX_API const float* mjmlx_batched_get_subtree_com(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.subtree_com);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 3;
    return (sim->sim.subtree_com.size() > 0) ? sim->sim.subtree_com.data<float>() : nullptr;
}

MJMLX_API const float* mjmlx_batched_get_cinert(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.cinert);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 10;
    return (sim->sim.cinert.size() > 0) ? sim->sim.cinert.data<float>() : nullptr;
}

MJMLX_API int mjmlx_batched_nsensordata(const MjmlxBatchedSim* sim) {
    if (!sim) return 0;
    if (sim->cpu_mode) return sim->cpu_model->nsensordata;
    return sim->sim.sensor ? mjmlx::sensor_nsensordata(*sim->sim.sensor) : 0;
}

MJMLX_API const float* mjmlx_batched_get_sensordata(const MjmlxBatchedSim* sim, int* n_out) {
    if (n_out) *n_out = 0;
    if (!sim) return nullptr;
    int nsd = mjmlx_batched_nsensordata(sim);
    if (nsd == 0) return nullptr;
    int B = sim->sim.num_envs;
    if (n_out) *n_out = B * nsd;

    if (sim->cpu_mode) {
        sim->sensordata_buf.resize((size_t)B * nsd);
        for (int i = 0; i < B; i++)
            for (int j = 0; j < nsd; j++) sim->sensordata_buf[(size_t)i * nsd + j] = (float)sim->cpu_datas[i]->sensordata[j];
        return sim->sensordata_buf.data();
    }

    mjmlx::sensor_compute(*sim->sim.sensor, sim->sim, sim->sensordata_buf);
    return sim->sensordata_buf.data();
}

MJMLX_API const float* mjmlx_batched_get_cvel(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.cvel);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 6;
    return (sim->sim.cvel.size() > 0) ? sim->sim.cvel.data<float>() : nullptr;
}

MJMLX_API const float* mjmlx_batched_get_qfrc_actuator(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.qfrc_actuator);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nv;
    return (sim->sim.qfrc_actuator.size() > 0) ? sim->sim.qfrc_actuator.data<float>() : nullptr;
}

// 直近のstepで上限超過のため落とした接触数をenv別に返す。coll_out: 衝突カーネルのバッファ(max_contacts/env)あふれ、solver_out: ソルバの拘束行(max_constraints)あふれ(各B要素、不要ならNULL)。
// 呼ぶとevalして同期するので毎stepは呼ばないこと。戻り値: 0=成功, -1=無効(CPUモード/GPU衝突+ソルバ経路でない)。
MJMLX_API int mjmlx_batched_get_contact_overflow(const MjmlxBatchedSim* sim, float* coll_out, float* solver_out) {
    if (!sim || sim->cpu_mode) return -1;
    const auto& s = sim->sim;
    if (s.overflow_coll.size() != s.num_envs || s.overflow_solver.size() != s.num_envs) return -1;
    mx::array c = s.overflow_coll, v = s.overflow_solver;
    mx::eval(c, v);
    if (coll_out) std::copy(c.data<float>(), c.data<float>() + s.num_envs, coll_out);
    if (solver_out) std::copy(v.data<float>(), v.data<float>() + s.num_envs, solver_out);
    return 0;
}

MJMLX_API const float* mjmlx_batched_get_cfrc_ext(const MjmlxBatchedSim* sim, int* n_out) {
    if (!sim) return nullptr;
    mx::eval(sim->sim.cfrc_ext);
    if (n_out) *n_out = sim->sim.num_envs * sim->sim.model->nbody * 6;
    return (sim->sim.cfrc_ext.size() > 0) ? sim->sim.cfrc_ext.data<float>() : nullptr;
}

// ── 学習env用のまとめ読み出し(GPUで詰めて1回だけ転送) ──
namespace {
struct PackSpec {
    std::optional<mkx::fast::Kernel<>> kernel;
    int stride = 0;
};
}

MJMLX_API int mjmlx_batched_set_pack_spec(MjmlxBatchedSim* sim, const int* body_ids, int nbody_sel, int dof_lo, int ndof) {
    if (!sim || sim->cpu_mode || nbody_sel < 0 || ndof < 0) return -1;
    const auto& m = *sim->sim.model;
    for (int i = 0; i < nbody_sel; i++) if (body_ids[i] < 0 || body_ids[i] >= m.nbody) return -1;
    if (dof_lo < 0 || dof_lo + ndof > m.nv) return -1;
    int nq = m.nq, nv = m.nv, nb = m.nbody;
    int stride = nq + nv + nbody_sel + 2;  // 最後の2つは範囲内のqfrc_actuatorの二乗和と絶対値和(個別の値は転送しない)
    std::ostringstream ss;
    ss << "uint e = gl_GlobalInvocationID.x;\n"
       << "if (e >= uint(" << sim->sim.num_envs << ")) return;\n"
       << "uint o = e * " << stride << "u;\n"
       << "for (int i = 0; i < " << nq << "; i++) pack_out[o + uint(i)] = qpos_in[e * " << nq << "u + uint(i)];\n"
       << "for (int i = 0; i < " << nv << "; i++) pack_out[o + uint(" << nq << " + i)] = qvel_in[e * " << nv << "u + uint(i)];\n";
    for (int k = 0; k < nbody_sel; k++) {
        uint32_t c = static_cast<uint32_t>(body_ids[k]) * 6u + 3u;
        ss << "{ uint c = e * " << nb * 6 << "u + " << c << "u; vec3 f = vec3(cfrc_in[c], cfrc_in[c+1u], cfrc_in[c+2u]); pack_out[o + " << (nq + nv + k) << "u] = length(f); }\n";
    }
    ss << "{ float sq = 0.0, ab = 0.0;\n";
    for (int k = 0; k < ndof; k++) ss << "{ float t = qfa_in[e * " << nv << "u + " << (dof_lo + k) << "u]; sq += t*t; ab += abs(t); }\n";
    ss << "pack_out[o + " << (nq + nv + nbody_sel) << "u] = sq; pack_out[o + " << (nq + nv + nbody_sel + 1) << "u] = ab; }\n";
    auto spec = std::make_shared<PackSpec>();
    spec->kernel = mkx::fast::compute_kernel("mjmlx_pack", {"qpos_in", "qvel_in", "cfrc_in", "qfa_in"}, {"pack_out"}, ss.str(), "");
    spec->stride = stride;
    sim->pack = spec;
    return stride;
}

MJMLX_API int mjmlx_batched_get_pack(MjmlxBatchedSim* sim, float* out) {
    if (!sim || sim->cpu_mode || !sim->pack || !out) return -1;
    auto& spec = *static_cast<PackSpec*>(sim->pack.get());
    auto& s = sim->sim;
    int B = s.num_envs;
    auto raw = (*spec.kernel)(
        mx::fast::kernel_inputs({mx::flatten(s.qpos), mx::flatten(s.qvel), mx::flatten(s.cfrc_ext), mx::flatten(s.qfrc_actuator)}),
        mx::fast::kernel_shapes({{B * spec.stride}}),
        std::array<uint32_t, 3>{static_cast<uint32_t>(B), 1, 1}, std::array<uint32_t, 3>{env_threadgroup(B), 1, 1});
    MX_MARK_PERSISTENT(raw[0], &s);
    auto packed = mx::fast::kernel_outputs(raw)[0];
    // data<float>()/to_vector()は変換や余分なコピーを挟むので、評価後の永続バッファからステージング経由で直接outへ読む
    auto proxy = mx::to_raw(packed);
    mkx::eval<mx::Backend>(proxy);
    const size_t nbytes = static_cast<size_t>(B) * spec.stride * sizeof(float);
    mx::Backend::download(mx::Backend::get_or_allocate(packed.node().get(), nbytes), out, nbytes);
    return 0;
}

// ── レイキャスト(mj_ray相当): 全env x 全rayを1回のGPU dispatchで解く ──
// 対応形状は plane / sphere / capsule / ellipsoid / cylinder / box。mesh / hfield / sdf は当たらない(ray対象外)。
// 1スレッド=1(env,ray)。geomの姿勢はcamera.cppと同じく運動学カーネル(kinematics)をqposから再実行して得るので、stepの直後に呼べば最新の姿勢に対する結果になる。
namespace {
struct RaySpec {
    std::optional<mkx::fast::Kernel<>> kernel;
    int ng = 0;
};

const char* kRayGlsl = R"GLSL(
float ray_quad(float a, float b, float c) {
    float det = b * b - a * c;
    if (det < 1e-12 || abs(a) < 1e-12) return -1.0;
    det = sqrt(det);
    float x0 = (-b - det) / a, x1 = (-b + det) / a;
    if (x0 >= 0.0) return x0;
    if (x1 >= 0.0) return x1;
    return -1.0;
}
float ray_min(float best, float t) { return (t >= 0.0 && (best < 0.0 || t < best)) ? t : best; }
float ray_geom(int type, vec3 sz, vec3 p, vec3 v) {
    float best = -1.0;
    if (type == 0) {  // plane: 表(+z)側から来るrayだけ。size>0なら有限の矩形
        if (v.z > -1e-9) return -1.0;
        float t = -p.z / v.z;
        if (t < 0.0) return -1.0;
        vec2 h = p.xy + t * v.xy;
        if ((sz.x > 0.0 && abs(h.x) > sz.x) || (sz.y > 0.0 && abs(h.y) > sz.y)) return -1.0;
        return t;
    } else if (type == 2) {  // sphere
        return ray_quad(dot(v, v), dot(p, v), dot(p, p) - sz.x * sz.x);
    } else if (type == 4) {  // ellipsoid
        vec3 ps = p / sz, vs = v / sz;
        return ray_quad(dot(vs, vs), dot(ps, vs), dot(ps, ps) - 1.0);
    } else if (type == 5 || type == 3) {  // cylinder / capsule: 軸はz、sz.x=半径、sz.y=半長
        float r = sz.x, h = sz.y;
        float a = dot(v.xy, v.xy), b = dot(p.xy, v.xy), c = dot(p.xy, p.xy) - r * r;
        float det = b * b - a * c;
        if (a > 1e-12 && det >= 0.0) {
            float sd = sqrt(det);
            float t0 = (-b - sd) / a, t1 = (-b + sd) / a;
            if (abs(p.z + t0 * v.z) <= h) best = ray_min(best, t0);
            if (abs(p.z + t1 * v.z) <= h) best = ray_min(best, t1);
        }
        if (type == 5) {  // 両端の円盤
            if (abs(v.z) > 1e-12) {
                for (int s = -1; s <= 1; s += 2) {
                    float t = (float(s) * h - p.z) / v.z;
                    vec2 q = p.xy + t * v.xy;
                    if (t >= 0.0 && dot(q, q) <= r * r) best = ray_min(best, t);
                }
            }
        } else {  // 両端の半球
            for (int s = -1; s <= 1; s += 2) {
                vec3 pc = p - vec3(0.0, 0.0, float(s) * h);
                float a2 = dot(v, v), b2 = dot(pc, v), c2 = dot(pc, pc) - r * r;
                float d2 = b2 * b2 - a2 * c2;
                if (d2 >= 0.0) {
                    float sd = sqrt(d2);
                    float u0 = (-b2 - sd) / a2, u1 = (-b2 + sd) / a2;
                    if (float(s) * (p.z + u0 * v.z - float(s) * h) >= 0.0) best = ray_min(best, u0);
                    if (float(s) * (p.z + u1 * v.z - float(s) * h) >= 0.0) best = ray_min(best, u1);
                }
            }
        }
        return best;
    } else if (type == 6) {  // box: slab法。内側から出すと出口の面を返す
        float tn = -1e30, tf = 1e30;
        for (int i = 0; i < 3; i++) {
            if (abs(v[i]) < 1e-12) {
                if (abs(p[i]) > sz[i]) return -1.0;
            } else {
                float t0 = (-sz[i] - p[i]) / v[i], t1 = (sz[i] - p[i]) / v[i];
                tn = max(tn, min(t0, t1));
                tf = min(tf, max(t0, t1));
            }
        }
        if (tn > tf || tf < 0.0) return -1.0;
        return tn >= 0.0 ? tn : tf;
    }
    return -1.0;
}
)GLSL";

RaySpec& ray_spec(MjmlxBatchedSim* sim) {
    if (!sim->ray) {
        auto spec = std::make_shared<RaySpec>();
        spec->ng = sim->sim.model->ngeom;
        std::ostringstream ss;
        ss << "uint gid = gl_GlobalInvocationID.x;\n"
           << "uint NB = uint(" << sim->sim.num_envs << ");\n"
           << "uint NR = uint(rays_in[0]);\n"                // ray数(meta)。rays_in[1..]がray本体
           << "if (gid >= NB * NR) return;\n"
           << "uint e = gid % NB, r = gid / NB;\n"           // env方向を連続にして、geomの姿勢(SoA)の読みをコアレスさせる
           << "uint ro = 1u + (e * NR + r) * 6u;\n"
           << "vec3 po = vec3(rays_in[ro], rays_in[ro+1u], rays_in[ro+2u]);\n"
           << "vec3 pv = vec3(rays_in[ro+3u], rays_in[ro+4u], rays_in[ro+5u]);\n"
           << "float best = -1.0; float bestg = -1.0;\n"
           << "for (uint g = 0u; g < " << spec->ng << "u; g++) {\n"
           << "  uint gi = g * 8u;\n"
           << "  if (ginfo_in[gi + 7u] < 0.5) continue;\n"   // 除外(bodyexclude/geomgroup/static)
           << "  vec3 gp = vec3(gxp_in[(g*3u+0u)*NB+e], gxp_in[(g*3u+1u)*NB+e], gxp_in[(g*3u+2u)*NB+e]);\n"
           << "  float m[9];\n"
           << "  for (uint k = 0u; k < 9u; k++) m[k] = gxm_in[(g*9u+k)*NB+e];\n"
           << "  vec3 d = po - gp;\n"
           << "  vec3 lp = vec3(m[0]*d.x+m[3]*d.y+m[6]*d.z, m[1]*d.x+m[4]*d.y+m[7]*d.z, m[2]*d.x+m[5]*d.y+m[8]*d.z);\n"  // R^T
           << "  vec3 lv = vec3(m[0]*pv.x+m[3]*pv.y+m[6]*pv.z, m[1]*pv.x+m[4]*pv.y+m[7]*pv.z, m[2]*pv.x+m[5]*pv.y+m[8]*pv.z);\n"
           << "  float t = ray_geom(int(round(ginfo_in[gi])), vec3(ginfo_in[gi+1u], ginfo_in[gi+2u], ginfo_in[gi+3u]), lp, lv);\n"
           << "  if (t >= 0.0 && (best < 0.0 || t < best)) { best = t; bestg = float(g); }\n"
           << "}\n"
           << "uint oi = (e * NR + r) * 2u;\n"
           << "res_out[oi] = best; res_out[oi + 1u] = bestg;\n";
        spec->kernel = mkx::fast::compute_kernel("mjmlx_raycast", {"gxp_in", "gxm_in", "ginfo_in", "rays_in"}, {"res_out"}, ss.str(), kRayGlsl);
        sim->ray = spec;
    }
    return *static_cast<RaySpec*>(sim->ray.get());
}
}  // namespace

MJMLX_API int mjmlx_batched_raycast(MjmlxBatchedSim* sim, const float* pnt, const float* vec, int nray, int bodyexclude, const unsigned char* geomgroup, int flg_static, float* dist_out, int* geomid_out) {
    if (!sim || sim->cpu_mode || !sim->sim.kinematics || !sim->mj_model || !pnt || !vec || !dist_out || !geomid_out || nray <= 0) return -1;
    auto& s = sim->sim;
    const int B = s.num_envs;
    const size_t total = static_cast<size_t>(B) * nray;
    const mjModel* m = sim->mj_model;
    if (m->ngeom == 0) {
        std::fill(dist_out, dist_out + total, -1.0f);
        std::fill(geomid_out, geomid_out + total, -1);
        return 0;
    }
    auto& spec = ray_spec(sim);
    std::vector<float> ginfo(static_cast<size_t>(m->ngeom) * 8, 0.0f);
    for (int g = 0; g < m->ngeom; g++) {
        float* gi = &ginfo[static_cast<size_t>(g) * 8];
        gi[0] = static_cast<float>(m->geom_type[g]);
        for (int k = 0; k < 3; k++) gi[1 + k] = static_cast<float>(m->geom_size[3 * g + k]);
        const int body = m->geom_bodyid[g];
        const int group = m->geom_group[g];
        const bool group_ok = !geomgroup || (group >= 0 && group < 6 && geomgroup[group]);
        const bool static_ok = flg_static || m->body_weldid[body] != 0;
        const int type = m->geom_type[g];
        const bool supported = type == mjGEOM_PLANE || type == mjGEOM_SPHERE || type == mjGEOM_CAPSULE || type == mjGEOM_ELLIPSOID || type == mjGEOM_CYLINDER || type == mjGEOM_BOX;
        gi[7] = (body != bodyexclude && group_ok && static_ok && supported) ? 1.0f : 0.0f;
    }
    std::vector<float> rays(1 + total * 6);
    rays[0] = static_cast<float>(nray);
    for (size_t i = 0; i < total; i++) {
        for (int k = 0; k < 3; k++) { rays[1 + i * 6 + k] = pnt[i * 3 + k]; rays[1 + i * 6 + 3 + k] = vec[i * 3 + k]; }
    }
    auto kin = s.kinematics(s.qpos);
    auto raw = (*spec.kernel)(
        mx::fast::kernel_inputs({kin[7], kin[8], mx::array(ginfo.data(), {(int)ginfo.size()}, mx::float32), mx::array(rays.data(), {(int)rays.size()}, mx::float32)}),
        mx::fast::kernel_shapes({{static_cast<int>(total * 2)}}),
        std::array<uint32_t, 3>{static_cast<uint32_t>(total), 1, 1}, std::array<uint32_t, 3>{64u, 1, 1});
    auto res = mx::fast::kernel_outputs(raw)[0];
    auto proxy = mx::to_raw(res);
    mkx::eval<mx::Backend>(proxy);
    std::vector<float> out(total * 2);
    mx::Backend::download(mx::Backend::get_or_allocate(res.node().get(), out.size() * sizeof(float)), out.data(), out.size() * sizeof(float));
    for (size_t i = 0; i < total; i++) {
        dist_out[i] = out[i * 2];
        geomid_out[i] = static_cast<int>(std::lround(out[i * 2 + 1]));
    }
    return 0;
}

MJMLX_API void mjmlx_batched_eval_state(const MjmlxBatchedSim* sim) {
    if (!sim || sim->cpu_mode) return;
    mjmlx::BatchedSim& s = const_cast<mjmlx::BatchedSim&>(sim->sim);
    mx::eval({s.qpos, s.qvel});
    s.pending_substeps = 0;
    if (mjmlx::g_vram_fix_any) {  // 状態配列が全stepの履歴を保持し続けないよう、評価済みの入力参照を切る
        mx::cut_history(s.qpos);
        mx::cut_history(s.qvel);
        if (s.sleep_slots > 0) mx::cut_history(s.sleep_state);
        if (s.solver_warmstart) mx::cut_history(s.qacc_prev);
    }
}

// mj_resetData/mj_resetDataKeyframe と同じく、リセットするenvのqacc_warmstartを0に戻す(qacc_prevはSoA: i*B+env)
static void ws_reset(mjmlx::BatchedSim& s, const int* mask) {
    sleep_wake_envs(s, mask);
    if (!s.solver_warmstart) return;
    const int B = s.num_envs, nv = s.model->nv;
    std::vector<float> keep(B);
    for (int i = 0; i < B; i++) keep[i] = mask[i] ? 0.0f : 1.0f;
    auto k = mx::reshape(mx::array(keep.data(), {B}, mx::float32), {1, B});
    s.qacc_prev = mx::flatten(mx::where(mx::greater(k, mx::array(0.5f)), mx::reshape(s.qacc_prev, {nv, B}), mx::array(0.0f)));
}

MJMLX_API void mjmlx_batched_reset(MjmlxBatchedSim* sim, const int* reset_mask) {
    if (!sim || !reset_mask) return;

    if (sim->cpu_mode) {
        mjModel* m = sim->cpu_model;
        for (int i = 0; i < sim->sim.num_envs; i++) {
            if (reset_mask[i])
                mj_resetData(m, sim->cpu_datas[i]);
        }
        cpu_gather_state(sim);
        return;
    }

    auto& s = sim->sim;
    int B = s.num_envs;
    int nq = s.model->nq, nv = s.model->nv;
    if (s.sensor) mjmlx::sensor_mark_reset(*s.sensor, reset_mask, B);
    ws_reset(s, reset_mask);

    mx::eval(s.qpos, s.qvel);
    std::vector<float> qp(s.qpos.data<float>(), s.qpos.data<float>() + B * nq);
    std::vector<float> qv(s.qvel.data<float>(), s.qvel.data<float>() + B * nv);

    mx::eval(s.model->qpos0);
    auto q0 = s.model->qpos0.data<float>();

    for (int i = 0; i < B; i++) {
        if (reset_mask[i]) {
            std::memcpy(&qp[i * nq], q0, nq * sizeof(float));
            std::memset(&qv[i * nv], 0, nv * sizeof(float));
        }
    }

    s.qpos = mx::reshape(mx::array(qp.data(), {B * nq}, mx::float32), {B, nq});
    s.qvel = mx::reshape(mx::array(qv.data(), {B * nv}, mx::float32), {B, nv});
    if (s.mocap) {  // mj_resetDataと同じく、mocapはbody_pos/body_quatに戻る
        auto& mc = *s.mocap;
        size_t n = (size_t)mc.nmocap * 7;
        for (int i = 0; i < B; i++) if (reset_mask[i]) std::copy(mc.init.begin(), mc.init.end(), mc.host.begin() + i * n);
        mc.upload();
    }
    if (s.act_step) {
        int na = s.model->na;
        mx::eval(s.act);
        std::vector<float> ac(s.act.data<float>(), s.act.data<float>() + B * na);
        for (int i = 0; i < B; i++)
            if (reset_mask[i]) std::fill(ac.begin() + i * na, ac.begin() + (i + 1) * na, 0.0f);
        s.act = mx::reshape(mx::array(ac.data(), {B * na}, mx::float32), {B, na});
    }
}

MJMLX_API int mjmlx_batched_num_mocap(const MjmlxBatchedSim* sim) {
    if (!sim) return 0;
    return sim->cpu_mode ? sim->cpu_model->nmocap : (sim->sim.mocap ? sim->sim.mocap->nmocap : 0);
}

// env_idx>=0: そのenvの nmocap*3 / nmocap*4。env_idx<0: 全env分(env主: [env][nmocap][3 or 4])。
MJMLX_API int mjmlx_batched_set_mocap(MjmlxBatchedSim* sim, int env_idx, const float* pos, const float* quat) {
    if (!sim) return -1;
    const int nm = mjmlx_batched_num_mocap(sim), B = sim->cpu_mode ? (int)sim->cpu_datas.size() : sim->sim.num_envs;
    if (nm == 0 || env_idx >= B) return -1;
    const int e0 = env_idx < 0 ? 0 : env_idx, e1 = env_idx < 0 ? B : env_idx + 1;
    for (int e = e0; e < e1; e++) {
        const size_t o = (size_t)(e - e0);
        if (sim->cpu_mode) {
            mjData* d = sim->cpu_datas[e];
            if (pos) for (int i = 0; i < nm * 3; i++) d->mocap_pos[i] = pos[o * nm * 3 + i];
            if (quat) for (int i = 0; i < nm * 4; i++) d->mocap_quat[i] = quat[o * nm * 4 + i];
        } else {
            auto& h = sim->sim.mocap->host;
            for (int k = 0; k < nm; k++) {
                if (pos) for (int i = 0; i < 3; i++) h[((size_t)e * nm + k) * 7 + i] = pos[(o * nm + k) * 3 + i];
                if (quat) for (int i = 0; i < 4; i++) h[((size_t)e * nm + k) * 7 + 3 + i] = quat[(o * nm + k) * 4 + i];
            }
        }
    }
    if (!sim->cpu_mode) sim->sim.mocap->upload();
    return 0;
}

MJMLX_API int mjmlx_batched_get_mocap(const MjmlxBatchedSim* sim, int env_idx, float* pos, float* quat) {
    if (!sim) return -1;
    const int nm = mjmlx_batched_num_mocap(sim), B = sim->cpu_mode ? (int)sim->cpu_datas.size() : sim->sim.num_envs;
    if (nm == 0 || env_idx >= B) return -1;
    const int e0 = env_idx < 0 ? 0 : env_idx, e1 = env_idx < 0 ? B : env_idx + 1;
    for (int e = e0; e < e1; e++) {
        const size_t o = (size_t)(e - e0);
        for (int k = 0; k < nm; k++) {
            if (sim->cpu_mode) {
                const mjData* d = sim->cpu_datas[e];
                if (pos) for (int i = 0; i < 3; i++) pos[(o * nm + k) * 3 + i] = (float)d->mocap_pos[k * 3 + i];
                if (quat) for (int i = 0; i < 4; i++) quat[(o * nm + k) * 4 + i] = (float)d->mocap_quat[k * 4 + i];
            } else {
                const auto& h = sim->sim.mocap->host;
                if (pos) for (int i = 0; i < 3; i++) pos[(o * nm + k) * 3 + i] = h[((size_t)e * nm + k) * 7 + i];
                if (quat) for (int i = 0; i < 4; i++) quat[(o * nm + k) * 4 + i] = h[((size_t)e * nm + k) * 7 + 3 + i];
            }
        }
    }
    return 0;
}

MJMLX_API int mjmlx_batched_num_keyframes(const MjmlxBatchedSim* sim) {
    if (!sim) return 0;
    const mjModel* m = sim->cpu_mode ? sim->cpu_model : sim->mj_model;
    return m ? (int)m->nkey : 0;
}

// mj_resetDataKeyframeのbatched版。key_ids[env]が0以上のenvだけ、そのkeyframeのqpos/qvel/act/mocap/ctrlをコピーする(負のenvは変更しない)。
// ctrlはstepにctrl=NULLを渡したときに使われる(stepがctrlを引数で受ける設計のため)。戻り値: 0=OK, -1=不正, -2=key idが範囲外。
MJMLX_API int mjmlx_batched_reset_keyframe(MjmlxBatchedSim* sim, const int* key_ids) {
    if (!sim || !key_ids) return -1;
    const mjModel* mm = sim->cpu_mode ? sim->cpu_model : sim->mj_model;
    if (!mm) return -1;
    const int B = sim->cpu_mode ? (int)sim->cpu_datas.size() : sim->sim.num_envs;
    for (int e = 0; e < B; e++) if (key_ids[e] >= mm->nkey) return -2;
    if (sim->cpu_mode) {
        for (int e = 0; e < B; e++) if (key_ids[e] >= 0) mj_resetDataKeyframe(mm, sim->cpu_datas[e], key_ids[e]);
        cpu_gather_state(sim);
        return 0;
    }
    auto& s = sim->sim;
    const int nq = mm->nq, nv = mm->nv, nu = mm->nu, na = mm->na, nm = (int)mm->nmocap, ncd = std::max(nu, 1);
    mx::eval(s.qpos, s.qvel);
    std::vector<float> qp(s.qpos.data<float>(), s.qpos.data<float>() + (size_t)B * nq);
    std::vector<float> qv(s.qvel.data<float>(), s.qvel.data<float>() + (size_t)B * nv);
    std::vector<float> ac, ct;
    const bool has_act = s.act_step && na > 0;
    if (has_act) { mx::eval(s.act); ac.assign(s.act.data<float>(), s.act.data<float>() + (size_t)B * na); }
    const bool has_ctrl = nu > 0;
    if (has_ctrl) {
        if (s.ctrl_held.size() > 0) { mx::eval(s.ctrl_held); ct.assign(s.ctrl_held.data<float>(), s.ctrl_held.data<float>() + (size_t)B * ncd); }
        else ct.assign((size_t)B * ncd, 0.f);
    }
    std::vector<int> reset_one(B, 0);
    for (int e = 0; e < B; e++) {
        const int k = key_ids[e];
        if (k < 0) continue;
        reset_one[e] = 1;
        for (int i = 0; i < nq; i++) qp[(size_t)e * nq + i] = (float)mm->key_qpos[(size_t)k * nq + i];
        for (int i = 0; i < nv; i++) qv[(size_t)e * nv + i] = (float)mm->key_qvel[(size_t)k * nv + i];
        if (has_act) for (int i = 0; i < na; i++) ac[(size_t)e * na + i] = (float)mm->key_act[(size_t)k * na + i];
        if (has_ctrl) for (int i = 0; i < nu; i++) ct[(size_t)e * ncd + i] = (float)mm->key_ctrl[(size_t)k * nu + i];
        if (s.mocap) {
            for (int j = 0; j < nm; j++) {
                for (int i = 0; i < 3; i++) s.mocap->host[((size_t)e * nm + j) * 7 + i] = (float)mm->key_mpos[((size_t)k * nm + j) * 3 + i];
                for (int i = 0; i < 4; i++) s.mocap->host[((size_t)e * nm + j) * 7 + 3 + i] = (float)mm->key_mquat[((size_t)k * nm + j) * 4 + i];
            }
        }
    }
    if (s.sensor) mjmlx::sensor_mark_reset(*s.sensor, reset_one.data(), B);
    ws_reset(s, reset_one.data());
    s.qpos = mx::reshape(mx::array(qp.data(), {B * nq}, mx::float32), {B, nq});
    s.qvel = mx::reshape(mx::array(qv.data(), {B * nv}, mx::float32), {B, nv});
    if (has_act) s.act = mx::reshape(mx::array(ac.data(), {B * na}, mx::float32), {B, na});
    if (has_ctrl) s.ctrl_held = mx::reshape(mx::array(ct.data(), {B * ncd}, mx::float32), {B, ncd});
    if (s.mocap) s.mocap->upload();
    return 0;
}

MJMLX_API int mjmlx_batched_num_act(const MjmlxBatchedSim* sim) {
    if (!sim) return 0;
    return sim->cpu_mode ? sim->cpu_model->na : (sim->sim.act_step ? sim->sim.model->na : 0);
}

MJMLX_API void mjmlx_batched_get_act(const MjmlxBatchedSim* sim, float* act_out) {
    int na = mjmlx_batched_num_act(sim);
    if (na == 0 || !act_out) return;
    int B = sim->sim.num_envs;
    if (sim->cpu_mode) {
        for (int i = 0; i < B; i++)
            for (int j = 0; j < na; j++) act_out[i * na + j] = (float)sim->cpu_datas[i]->act[j];
        return;
    }
    mx::eval(sim->sim.act);
    std::memcpy(act_out, sim->sim.act.data<float>(), (size_t)B * na * sizeof(float));
}

MJMLX_API void mjmlx_batched_set_act(MjmlxBatchedSim* sim, const float* act) {
    int na = mjmlx_batched_num_act(sim);
    if (na == 0 || !act) return;
    int B = sim->sim.num_envs;
    if (sim->cpu_mode) {
        for (int i = 0; i < B; i++)
            for (int j = 0; j < na; j++) sim->cpu_datas[i]->act[j] = (double)act[i * na + j];
        return;
    }
    sim->sim.act = mx::reshape(mx::array(act, {B * na}, mx::float32), {B, na});
}

MJMLX_API void mjmlx_batched_set_env_qpos(MjmlxBatchedSim* sim, int env_idx,
                                           const float* qpos, int nq) {
    if (!sim || !qpos || env_idx < 0 || env_idx >= sim->sim.num_envs) return;

    if (sim->cpu_mode) {
        int model_nq = sim->cpu_model->nq;
        if (nq != model_nq) return;
        mjData* d = sim->cpu_datas[env_idx];
        for (int j = 0; j < model_nq; j++) d->qpos[j] = (double)qpos[j];
        return;
    }

    auto& s = sim->sim;
    int B = s.num_envs;
    int model_nq = s.model->nq;
    if (nq != model_nq) return;

    mx::eval(s.qpos);
    std::vector<float> qp(s.qpos.data<float>(), s.qpos.data<float>() + B * model_nq);
    std::memcpy(&qp[env_idx * model_nq], qpos, model_nq * sizeof(float));
    s.qpos = mx::reshape(mx::array(qp.data(), {B * model_nq}, mx::float32), {B, model_nq});
    sleep_wake_all(s);
}

MJMLX_API void mjmlx_batched_set_env_qvel(MjmlxBatchedSim* sim, int env_idx,
                                           const float* qvel, int nv) {
    if (!sim || !qvel || env_idx < 0 || env_idx >= sim->sim.num_envs) return;

    if (sim->cpu_mode) {
        int model_nv = sim->cpu_model->nv;
        if (nv != model_nv) return;
        mjData* d = sim->cpu_datas[env_idx];
        for (int j = 0; j < model_nv; j++) d->qvel[j] = (double)qvel[j];
        return;
    }

    auto& s = sim->sim;
    int B = s.num_envs;
    int model_nv = s.model->nv;
    if (nv != model_nv) return;

    mx::eval(s.qvel);
    std::vector<float> qv(s.qvel.data<float>(), s.qvel.data<float>() + B * model_nv);
    std::memcpy(&qv[env_idx * model_nv], qvel, model_nv * sizeof(float));
    s.qvel = mx::reshape(mx::array(qv.data(), {B * model_nv}, mx::float32), {B, model_nv});
    sleep_wake_all(s);
}

MJMLX_API void mjmlx_batched_free(MjmlxBatchedSim* sim) {
    if (sim) mx::release_persistent_for_owner(&sim->sim);
    delete sim;
}

} // extern "C"
