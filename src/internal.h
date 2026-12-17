// Copyright 2026 Arghya Sur
// Licensed under the Apache License, Version 2.0

// Internal C++ header -- not part of public API.
// Defines the actual structs behind opaque C handles.

#pragma once

#include <mujoco/mujoco.h>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compat/mkx_kernels/flex.hpp"
#include "compat/mx_compat.h"
#include "mjmlx/mjmlx_types.h"

namespace mjmlx {

// ── Enums (matching Python types.py) ──────────────────────────

enum class JointType : int { FREE = 0, BALL = 1, SLIDE = 2, HINGE = 3 };
enum class GeomType : int {
    PLANE = 0, HFIELD = 1, SPHERE = 2, CAPSULE = 3,
    ELLIPSOID = 4, CYLINDER = 5, BOX = 6, MESH = 7, SDF = 8
};
enum class IntegratorType : int { EULER = 0, RK4 = 1, IMPLICIT = 2, IMPLICITFAST = 3 };
enum class SolverType : int { PGS = 0, CG = 1, NEWTON = 2 };
enum class ConeType : int { PYRAMIDAL = 0, ELLIPTIC = 1 };
enum class GainType : int { FIXED = 0, AFFINE = 1, MUSCLE = 2 };
enum class BiasType : int { NONE = 0, AFFINE = 1, MUSCLE = 2 };

// Disable bit flags (matching MuJoCo C mjDisableBit)
namespace DisableBit {
    constexpr int CONSTRAINT   = (1 << 0);
    constexpr int EQUALITY     = (1 << 1);
    constexpr int FRICTIONLOSS = (1 << 2);
    constexpr int LIMIT        = (1 << 3);
    constexpr int CONTACT      = (1 << 4);
    constexpr int SPRING       = (1 << 5);
    constexpr int PASSIVE      = (1 << 5);  // alias for SPRING
    constexpr int DAMPER       = (1 << 6);
    constexpr int GRAVITY      = (1 << 7);
    constexpr int CLAMPCTRL    = (1 << 8);
    constexpr int WARMSTART    = (1 << 9);
    constexpr int FILTERPARENT = (1 << 10);
    constexpr int ACTUATION    = (1 << 11);
    constexpr int REFSAFE      = (1 << 12);
    constexpr int EULERDAMP    = (1 << 15);
}

// ── Option ───────────────────────────────────────────────────

struct Option {
    float timestep = 0.002f;
    float tolerance = 1e-8f;
    float ls_tolerance = 0.01f;
    int iterations = 100;
    int ls_iterations = 50;
    mx::array gravity = mx::array({0.0f, 0.0f, -9.81f});
    IntegratorType integrator = IntegratorType::EULER;
    SolverType solver = SolverType::NEWTON;
    ConeType cone = ConeType::PYRAMIDAL;
    int disableflags = 0;
    float impratio = 1.0f;
    mx::array wind = mx::zeros({3});
    float viscosity = 0.0f;
    float density = 0.0f;
    int sdf_initpoints = 40;  // mjOption.sdf_initpoints
    int sdf_iterations = 10;  // mjOption.sdf_iterations
    bool sleep_enable = false;  // mjENBL_SLEEP(<flag sleep="enable"/>)
    float sleep_tolerance = 1e-4f;  // mjOption.sleep_tolerance
};

// ── Statistic ────────────────────────────────────────────────

struct Statistic {
    float meaninertia = 1.0f;
    float meanmass = 1.0f;
    float meansize = 0.1f;
    float extent = 1.0f;
    mx::array center = mx::zeros({3});
};

// ── Contact ──────────────────────────────────────────────────

struct Contact {
    mx::array dist = mx::array({});          // (ncon,)
    mx::array pos = mx::array({});           // (ncon, 3)
    mx::array frame = mx::array({});         // (ncon, 3, 3)
    mx::array dim = mx::array({}, mx::int32);
    mx::array friction = mx::array({});
    mx::array solref = mx::array({});        // (ncon, 2)
    mx::array solimp = mx::array({});        // (ncon, 5)
    mx::array includemargin = mx::array({});
    mx::array solreffriction = mx::array({});
    mx::array geom = mx::array({});          // (ncon, 2)
    mx::array efc_address = mx::array({}, mx::int32);
};

// ── Model ────────────────────────────────────────────────────

struct Model {
    // Counts
    int nq = 0, nv = 0, nu = 0, na = 0;
    int nbody = 0, njnt = 0, ngeom = 0, nsite = 0;
    int ncam = 0, nmesh = 0, nmocap = 0, ntendon = 0, nwrap = 0;
    int neq = 0, ncon = 0, ngravcomp = 0, npair = 0, nexclude = 0;

    Option opt;
    Statistic stat;

    // Reference configuration
    mx::array qpos0 = mx::array({});
    mx::array qpos_spring = mx::array({});

    // Body properties
    mx::array body_parentid = mx::array({});
    mx::array body_rootid = mx::array({});
    mx::array body_weldid = mx::array({});
    mx::array body_jntadr = mx::array({});
    mx::array body_jntnum = mx::array({});
    mx::array body_dofadr = mx::array({});
    mx::array body_dofnum = mx::array({});
    mx::array body_geomadr = mx::array({});
    mx::array body_geomnum = mx::array({});
    mx::array body_pos = mx::array({});
    mx::array body_quat = mx::array({});
    mx::array body_mass = mx::array({});
    mx::array body_subtreemass = mx::array({});
    mx::array body_inertia = mx::array({});
    mx::array body_ipos = mx::array({});
    mx::array body_iquat = mx::array({});
    mx::array body_invweight0 = mx::array({});
    mx::array body_gravcomp = mx::array({});
    mx::array body_mocapid = mx::array({});

    // Joint properties
    mx::array jnt_type = mx::array({});
    mx::array jnt_bodyid = mx::array({});
    mx::array jnt_qposadr = mx::array({});
    mx::array jnt_dofadr = mx::array({});
    mx::array jnt_range = mx::array({});
    mx::array jnt_limited = mx::array({});
    mx::array jnt_actfrclimited = mx::array({});  // 関節に作用するアクチュエータ力の合計のクランプ(mj_fwdActuation)
    mx::array jnt_actfrcrange = mx::array({});
    mx::array jnt_axis = mx::array({});
    mx::array jnt_pos = mx::array({});
    mx::array jnt_stiffness = mx::array({});
    mx::array jnt_margin = mx::array({});
    mx::array jnt_solref = mx::array({});
    mx::array jnt_solimp = mx::array({});

    // DOF properties
    mx::array dof_bodyid = mx::array({});
    mx::array dof_jntid = mx::array({});
    mx::array dof_parentid = mx::array({});
    mx::array dof_Madr = mx::array({});
    mx::array dof_armature = mx::array({});
    mx::array dof_damping = mx::array({});
    mx::array dof_invweight0 = mx::array({});
    mx::array dof_frictionloss = mx::array({});
    mx::array dof_solref = mx::array({});   // (nv, 2) solver reference params for friction loss
    mx::array dof_solimp = mx::array({});   // (nv, 5) solver impedance params for friction loss

    // Site properties
    mx::array site_bodyid = mx::array({});
    mx::array site_pos = mx::array({});
    mx::array site_quat = mx::array({});

    // Actuator properties
    mx::array actuator_trntype = mx::array({});
    mx::array actuator_trnid = mx::array({});
    mx::array actuator_cranklength = mx::array({});  // SLIDERCRANK transmissionのロッド長
    mx::array actuator_gaintype = mx::array({});
    mx::array actuator_gainprm = mx::array({});
    mx::array actuator_biastype = mx::array({});
    mx::array actuator_biasprm = mx::array({});
    mx::array actuator_dyntype = mx::array({});
    mx::array actuator_dynprm = mx::array({});
    mx::array actuator_gear = mx::array({});
    mx::array actuator_ctrllimited = mx::array({});
    mx::array actuator_ctrlrange = mx::array({});
    mx::array actuator_forcelimited = mx::array({});
    mx::array actuator_forcerange = mx::array({});
    mx::array actuator_actadr = mx::array({});      // (nu,) int: first activation address (-1 = stateless)
    mx::array actuator_actnum = mx::array({});      // (nu,) int: number of activation variables
    mx::array actuator_lengthrange = mx::array({});  // (nu,2) MUSCLE gain/biasで使う
    mx::array actuator_acc0 = mx::array({});         // (nu,)
    mx::array actuator_actearly = mx::array({});    // (nu,) byte: force uses the next activation (actearly)
    mx::array actuator_actlimited = mx::array({});  // (nu,) byte: has activation limits
    mx::array actuator_actrange = mx::array({});    // (nu, 2) float: activation limits

    // Tendon properties
    mx::array tendon_adr = mx::array({});        // (ntendon,) int: start index in wrap arrays
    mx::array tendon_num = mx::array({});        // (ntendon,) int: number of wrap objects
    mx::array tendon_limited = mx::array({});    // (ntendon,) byte: has length limits
    mx::array tendon_range = mx::array({});      // (ntendon, 2) float: length limits
    mx::array tendon_stiffness = mx::array({});  // (ntendon,) float: spring stiffness
    mx::array tendon_damping = mx::array({});    // (ntendon,) float: damping
    mx::array tendon_frictionloss = mx::array({}); // (ntendon,) float: friction loss
    mx::array tendon_lengthspring = mx::array({}); // (ntendon, 2) float: spring rest length range
    mx::array tendon_length0 = mx::array({});    // (ntendon,) float: length at qpos0
    mx::array tendon_invweight0 = mx::array({});  // (ntendon,) float: inverse weight at qpos0
    mx::array tendon_margin = mx::array({});       // (ntendon,) float: min distance for limit detection
    mx::array tendon_solref_lim = mx::array({});   // (ntendon, 2) float: solver reference for limits
    mx::array tendon_solimp_lim = mx::array({});   // (ntendon, 5) float: solver impedance for limits
    mx::array tendon_solref_fri = mx::array({});   // (ntendon, 2) float: solver reference for friction
    mx::array tendon_solimp_fri = mx::array({});   // (ntendon, 5) float: solver impedance for friction

    // Wrap object properties
    mx::array wrap_type = mx::array({});         // (nwrap,) int: wrap object type
    mx::array wrap_objid = mx::array({});        // (nwrap,) int: object id (joint/geom/site)
    mx::array wrap_prm = mx::array({});          // (nwrap,) float: coefficient/parameter

    // Geom properties (for collision)
    mx::array geom_type = mx::array({});
    mx::array geom_bodyid = mx::array({});
    mx::array geom_pos = mx::array({});
    mx::array geom_quat = mx::array({});
    mx::array geom_size = mx::array({});
    mx::array geom_friction = mx::array({});
    mx::array geom_solmix = mx::array({});
    mx::array geom_solref = mx::array({});
    mx::array geom_solimp = mx::array({});
    mx::array geom_priority = mx::array({});  // MuJoCo C: geom_priority (contact param mixing rule)
    mx::array geom_fluid = mx::array({});     // (ngeom, 12) 流体力係数(mjNFLUID)
    mx::array geom_margin = mx::array({});
    mx::array geom_gap = mx::array({});
    mx::array geom_contype = mx::array({});
    mx::array geom_conaffinity = mx::array({});
    mx::array geom_condim = mx::array({});

    // Mesh data (for GJK/EPA convex collision)
    mx::array geom_dataid = mx::array({});     // (ngeom,) int: mesh/hfield id for mesh/hfield geoms, -1 otherwise
    mx::array mesh_vertadr = mx::array({});    // (nmesh,) int: start index of vertices for each mesh
    mx::array mesh_vertnum = mx::array({});    // (nmesh,) int: number of vertices for each mesh
    mx::array mesh_vert = mx::array({});       // (total_verts, 3) float: all mesh vertices

    // SDF geom: プラグインSDFをgeomローカルのボクセル格子にベイクしたもの(GPU衝突カーネルがtrilinearでサンプルする)
    // geom_sdf_info: (ngeom, SDF_INFO_STRIDE) = [格子先頭, aabb中心(3), aabb半幅(3), 格子半幅(3), rbound, 軸ごとのセル数(3), 種別(0=格子,1=gearを解析評価), gear属性(5)]。SDFでないgeomは先頭が-1
    static constexpr int SDF_INFO_STRIDE = 20;
    bool has_sdf = false;
    mkx_kernels::FlexHost flex;  // flexを持たないモデルでは on=false
    mx::array geom_sdf_info = mx::array({});
    mx::array sdf_grid = mx::array({});         // (全SDFのセル数合計,) float: 符号付き距離

    // Hfield data (for height field collision)
    int nhfield = 0;
    mx::array hfield_nrow = mx::array({});     // (nhfield,) int: grid rows
    mx::array hfield_ncol = mx::array({});     // (nhfield,) int: grid columns
    mx::array hfield_size = mx::array({});     // (nhfield, 4) float: (x_half, y_half, z_top, z_bottom)
    mx::array hfield_adr = mx::array({});      // (nhfield,) int: start index in hfield_data
    mx::array hfield_data = mx::array({});     // (nhfielddata,) float: normalized elevation [0,1]

    // Pair properties
    mx::array pair_geom1 = mx::array({});
    mx::array pair_geom2 = mx::array({});
    mx::array pair_dim = mx::array({});
    mx::array pair_margin = mx::array({});
    mx::array pair_gap = mx::array({});
    mx::array pair_friction = mx::array({});
    mx::array pair_solref = mx::array({});
    mx::array pair_solimp = mx::array({});

    // Equality constraint properties
    std::vector<int> eq_active0;  // MJCF <equality active=...>の初期値(neq個)。実行中の切替はGPUバッチ版の MjmlxBatchedConfig::eq_toggle=1 + mjmlx_batched_set_eq_active
    mx::array eq_type = mx::array({});
    mx::array eq_obj1id = mx::array({});
    mx::array eq_obj2id = mx::array({});
    mx::array eq_data = mx::array({});
    mx::array eq_solref = mx::array({});
    mx::array eq_solimp = mx::array({});

    // Exclude
    mx::array exclude_signature = mx::array({});

    // ── Precomputed cache (for vmap-compatible pipeline) ─────
    // Populated once at load time. All data is read eagerly so
    // the vmap-traced path never calls eval()/data<>().

    struct ModelCache {
        bool initialized = false;

        // Tree topology: bodies grouped by tree depth (for level-parallel scatter-add)
        // tree_levels[0] = {0} (world), tree_levels[1] = {children of world}, etc.
        std::vector<std::vector<int>> tree_levels;

        // Collision pairs: precomputed (g1, g2) with properties
        struct CollisionPair {
            int g1, g2;
            int type1, type2;
            int body1, body2;
            float margin, gap;
            float friction[5];
            float solref[2];
            float solimp[5];
            float size1[3], size2[3];
            int condim;
            int dataid1 = -1, dataid2 = -1;
            mx::array mesh_verts1 = mx::zeros({0});
            mx::array mesh_verts2 = mx::zeros({0});
            int hf_nrow = 0, hf_ncol = 0;
            float hf_size[4] = {0,0,0,0};
            mx::array hf_data = mx::zeros({0});
            float invweight_t = 0.0f;  // precomputed translational body invweight
            float invweight_r = 0.0f;  // precomputed rotational body invweight
        };
        std::vector<CollisionPair> collision_pairs;
        int max_ncon = 0;

        // Joint limit plan: which joints are limited (HINGE/SLIDE)
        struct LimitInfo {
            int jnt_idx;
            int dof_adr;
            float range_low, range_high;
            float solref[2];
            float solimp[5];
            float margin;
            float invweight;
            mx::array J_row = mx::zeros({0});  // (nv,) one-hot Jacobian row
        };
        std::vector<LimitInfo> limits;

        // Tendon limit plan
        struct TendonLimitInfo {
            int tendon_idx;
            float range_low, range_high;
            float solref[2];
            float solimp[5];
            float margin;
            float invweight;
            std::vector<float> tenJ_row;  // (nv,) raw data (used by scalar path)
            mx::array J_row_arr = mx::zeros({0});  // (nv,) prebuilt mx::array for vmap
        };
        std::vector<TendonLimitInfo> tendon_limits;

        // Tendon friction plan
        struct TendonFrictionInfo {
            int tendon_idx;
            float frictionloss;
            float solref[2];
            float solimp[5];
            float invweight;
            std::vector<float> tenJ_row;  // (nv,) raw data (used by scalar path)
            mx::array J_row_arr = mx::zeros({0});  // (nv,) prebuilt mx::array for vmap
        };
        std::vector<TendonFrictionInfo> tendon_frictions;

        int max_nl = 0;  // = limits.size() + tendon_limits.size()
        int max_nefc = 0; // = max_nl + max_ncon (fixed constraint budget)

        // DOF info: precomputed for vectorized cdof
        struct DofInfo {
            int dof_idx;
            int body_id;
            int jnt_type;  // JointType enum
            int jnt_idx;
            int qpos_adr;
        };
        std::vector<DofInfo> dof_info;

        // Body-DOF mapping: for each body, list of its DOF indices
        std::vector<std::vector<int>> body_dofs;

        // Joint integration plan (for Euler / GPU euler)
        std::vector<int> simple_qa, simple_da;  // HINGE/SLIDE
        std::vector<std::pair<int,int>> free_joints;   // (qa, da) for FREE
        std::vector<std::pair<int,int>> ball_joints;    // (qa, da) for BALL
        std::vector<float> dof_damping_vals;

        // Actuator plan
        struct ActuatorInfo {
            int act_idx;
            int jnt_idx;   // target joint
            int dof_adr;   // target DOF address
            int qpos_adr;  // qpos address for length
            float gain;
        };
        std::vector<ActuatorInfo> actuator_info;
        mx::array act_moment_const = mx::array(0.0f);
        mx::array act_qpos_idxs = mx::array(0.0f);
        mx::array act_gear = mx::array(0.0f);

        // Activation dynamics cache (vmap-compatible, precomputed at model load)
        mx::array act_is_stateful = mx::array(0.0f);   // (nu,) float: 1.0 if actuator has activation state
        mx::array act_adr_safe = mx::array(0.0f);       // (nu,) int: max(actadr, 0) for safe gather
        mx::array act_tau = mx::array(0.0f);             // (nu,) float: dynprm[0] clamped to MIN_TAU
        mx::array act_is_filter = mx::array(0.0f);       // (nu,) float: 1.0 if FILTER or FILTEREXACT
        mx::array act_is_integrator = mx::array(0.0f);   // (nu,) float: 1.0 if INTEGRATOR
        mx::array act_is_filterexact = mx::array(0.0f);  // (nu,) float: 1.0 if FILTEREXACT
        mx::array act_is_limited = mx::array(0.0f);      // (nu,) float: 1.0 if activation limited
        mx::array act_range_lo = mx::array(0.0f);         // (nu,) float: actrange lower
        mx::array act_range_hi = mx::array(0.0f);         // (nu,) float: actrange upper

        // Tendon cache (for zero-eval vmap tendon computation)
        mx::array ten_J_const = mx::array(0.0f);        // (ntendon, nv) constant Jacobian
        mx::array ten_qpos_idxs = mx::array(0.0f);      // (nwrap_joints,) int: qpos indices
        mx::array ten_qpos_coefs = mx::array(0.0f);     // (nwrap_joints,) float: coefficients
        mx::array ten_scatter_mat = mx::array(0.0f);    // (nwrap_joints, ntendon) one-hot scatter
        bool ten_has_wraps = false;

        // Tendon-actuator cache (for zero-eval vmap transmission)
        bool ten_has_tendon_actuator = false;
        mx::array ten_act_is_tendon = mx::array(0.0f);      // (nu,) float: 1.0 if tendon transmission
        mx::array ten_act_tendon_idx = mx::array(0.0f);     // (nu,) int: tendon index (0 for non-tendon)
        mx::array ten_act_tendon_gear = mx::array(0.0f);    // (nu,) float: gear for tendon actuators

        // Precomputed passive force arrays
        mx::array passive_stiffness = mx::array(0.0f);
        mx::array passive_qpos_idxs = mx::array(0.0f);  

        // Plain C++ vectors for loop indexing (no eval needed)
        std::vector<int> body_parentid_vec;
        std::vector<int> body_rootid_vec;
        std::vector<int> dof_bodyid_vec;

        // CDoF plan (for vectorized cdof computation)
        struct CdofPlan {
            mx::array bids = mx::zeros({1}, mx::int32);
            mx::array jidxs = mx::zeros({1}, mx::int32);
            mx::array root_bids = mx::zeros({1}, mx::int32);  // rootid[bids]
            mx::array is_hinge = mx::zeros({1});
            mx::array is_slide = mx::zeros({1});
            mx::array is_free_trans = mx::zeros({1});
            mx::array is_free_rot = mx::zeros({1});
            mx::array is_ball = mx::zeros({1});
            mx::array free_trans_unit = mx::zeros({1});
            mx::array rot_col0_mask = mx::zeros({1});
            mx::array rot_col1_mask = mx::zeros({1});
            mx::array rot_col2_mask = mx::zeros({1});
        };
        CdofPlan cdof_plan;

        // Body DOF ancestor masks: for Jacobian computation in constraints
        // body_dof_masks[body_id] = (nv,) float where 1.0 if DOF i is ancestor of body
        std::vector<mx::array> body_dof_masks;

        // Dense mass matrix tree mask: (nv, nv) float
        mx::array make_m_mask = mx::zeros({1});

        // Tree scatter cache (zero-alloc backward accumulation in vmap_com_pos/crb/rne)
        struct ScatterLevel {
            mx::array child_ids = mx::zeros({0}, mx::int32);
            mx::array scatter_mat = mx::zeros({0});
        };
        std::vector<ScatterLevel> tree_scatter_levels;

        // Precomputed body/dof index arrays (avoid raw pointer mx::array construction per step)
        mx::array body_rootid_arr = mx::zeros({0}, mx::int32);
        mx::array dof_bodyid_arr = mx::zeros({0}, mx::int32);

        // DOF friction cache (for zero-eval vmap constraint)
        struct DofFrictionCache {
            int dof_idx;
            float invweight;
            float solref[2];
            float solimp[5];
            float frictionloss;
            mx::array J_row = mx::zeros({0});  // (nv,) one-hot
        };
        std::vector<DofFrictionCache> dof_frictions;

        // Equality constraint cache (for zero-eval vmap constraint)
        struct EqualityCache {
            int eq_id = 0;        // mjModelでの等式番号
            bool active0 = true;  // MJCF active属性の初期値。eq_toggle無効のGPU/vmap経路ではfalseの等式を行ごと作らない
            int type;     // mjEQ_CONNECT=0, mjEQ_WELD=1, mjEQ_JOINT=2
            int id1, id2; // body IDs (CONNECT/WELD) or joint IDs (JOINT)
            float data[11];
            float solref[2];
            float solimp[5];
            float invweight;
            int da1 = -1, da2 = -1;  // DOF addresses for JOINT type
            float qpos0_ref1 = 0, qpos0_ref2 = 0;
            mx::array J_row = mx::zeros({0});   // (nv,) one-hot at da1
            mx::array J2_row = mx::zeros({0});  // (nv,) one-hot at da2
        };
        std::vector<EqualityCache> equality_cache;

        // Precomputed MLX arrays (model constants in the vmap graph)
        mx::array gravity_6d = mx::zeros({6});
    };

    mutable ModelCache cache;

    // Populate cache (called once after loading)
    MJMLX_API void init_cache() const;
};

// ── Data ─────────────────────────────────────────────────────

struct Data {
    // State
    mx::array qpos = mx::array({});
    mx::array qvel = mx::array({});
    mx::array qacc = mx::array({});
    mx::array ctrl = mx::array({});
    mx::array act = mx::array({});

    // Derived quantities (computed by forward/step)
    mx::array xpos = mx::array({});       // (nbody, 3) body positions
    mx::array xquat = mx::array({});      // (nbody, 4) body quaternions
    mx::array xmat = mx::array({});       // (nbody, 3, 3) body rotation matrices
    mx::array xipos = mx::array({});      // (nbody, 3) body COM positions
    mx::array ximat = mx::array({});      // (nbody, 3, 3) body COM rotations
    mx::array geom_xpos = mx::array({});  // (ngeom, 3) geom positions
    mx::array geom_xmat = mx::array({});  // (ngeom, 3, 3) geom rotations
    mx::array site_xpos = mx::array({});  // (nsite, 3) site positions
    mx::array site_xmat = mx::array({});  // (nsite, 3, 3) site rotations

    // Joint anchors/axes (computed by kinematics)
    mx::array xanchor = mx::array({});    // (njnt, 3) joint anchors
    mx::array xaxis = mx::array({});      // (njnt, 3) joint axes

    // Applied forces
    mx::array xfrc_applied = mx::array({});  // (nbody, 6) external forces
    mx::array qfrc_applied = mx::array({});  // (nv,) applied joint forces

    // Tendon
    mx::array ten_length = mx::array({});     // (ntendon,) tendon lengths
    mx::array ten_velocity = mx::array({});   // (ntendon,) tendon velocities
    mx::array ten_J = mx::array({});          // (ntendon, nv) tendon Jacobian

    // Actuator
    mx::array actuator_length = mx::array({});    // (nu,)
    mx::array actuator_moment = mx::array({});    // (nu, nv)
    mx::array actuator_velocity = mx::array({});  // (nu,)
    mx::array actuator_force = mx::array({});     // (nu,)
    mx::array act_dot = mx::array({});            // (na,)

    // Dynamics
    mx::array subtree_com = mx::array({});    // (nbody, 3)
    mx::array cinert = mx::array({});         // (nbody, 10)
    mx::array crb = mx::array({});            // (nbody, 10)
    mx::array cdof = mx::array({});           // (nv, 6)
    mx::array cvel = mx::array({});           // (nbody, 6)
    mx::array cdof_dot = mx::array({});       // (nv, 6)
    mx::array qM = mx::array({});             // (nv, nv) or sparse
    mx::array qLD = mx::array({});            // factored mass matrix
    mx::array qM_inv = mx::array({});         // precomputed M^{-1} for GPU solves
    mx::array qLDiagInv = mx::array({});      // inverse diagonal
    mx::array qfrc_bias = mx::array({});      // (nv,) Coriolis + gravity
    mx::array qfrc_passive = mx::array({});   // (nv,) spring/damper
    mx::array qfrc_actuator = mx::array({});  // (nv,) actuator forces
    mx::array qfrc_gravcomp = mx::array({});   // (nv,) gravity compensation
    mx::array qfrc_smooth = mx::array({});    // (nv,) smooth forces (bias+passive+actuator)
    mx::array qacc_smooth = mx::array({});    // (nv,) acceleration from smooth forces

    // Solver
    mx::array qfrc_constraint = mx::array({});  // (nv,) constraint forces
    mx::array qacc_warmstart = mx::array({});   // (nv,) warmstart acceleration

    // Constraint
    mx::array efc_J = mx::array({});
    mx::array efc_D = mx::array({});
    mx::array efc_aref = mx::array({});
    mx::array efc_force = mx::array({});
    mx::array efc_frictionloss = mx::array({});
    int nefc = 0;
    int ne = 0, nf = 0, nl = 0;  // equality, friction, limit counts
    int ncon = 0;

    // Contact
    Contact contact;

    // Contact forces (per-body external forces from constraints)
    mx::array cfrc_ext = mx::array({});   // (nbody, 6)

    // Time
    mx::array time = mx::array(0.0f);
};

// ── BatchedSim ───────────────────────────────────────────────

struct SensorCtx;  // sensor.cpp。モデルにsensorがあるときだけ確保する

// env別の物理ランダム化(MjmlxBatchedConfig::domain_rand=1の時だけ作る)。ホスト側はenv主(AoS)、GPU側はカーネルが読むSoA(成分*B+env)。
struct EnvRand {
    int flags = 0;  // MJMLX_DR_*。有効な項目のバッファだけ作ってカーネルに渡す
    int B = 0, nb = 0, nu = 0, nv = 0, ng = 0;
    std::vector<float> gsize;  // DR_GEOM_SIZE: (B,ng,3) env別のgeom_size。GPUはSoA gsize_a[(g*3+k)*B+env]
    mx::array gsize_a = mx::array({});
    // 拡張項目(dofごとの倍率はdamping/armature/stiffness、重力、接触のsolref(2)+solimp(5))。ホストはenv主、GPUはdof/重力がSoA、接触はenv主(solverがworkgroup=envで読む)。
    std::vector<float> dscale, ascale, kscale, grav, csr;
    mx::array dscale_a = mx::array({}), ascale_a = mx::array({}), kscale_a = mx::array({}), grav_a = mx::array({}), csr_a = mx::array({});
    int nten = 0;
    std::vector<float> tdscale, adscale;  // DR_TENDON_DAMPING (B,nten) / DR_ACT_DAMPING (B,nu)。GPUはSoA
    mx::array tdscale_a = mx::array({}), adscale_a = mx::array({});
    int nlimj = 0;  // DR_JOINT_LIMIT: limited関節の数(hinge/slide→ballの順)
    std::vector<float> jlsr;  // (B,nlimj,7) solref(2)+solimp(5)。solverがworkgroup=envで読む
    mx::array jlsr_a = mx::array({});
    mx::array body_iw = mx::array({});  // DR_INVWEIGHT: 名目のbody_invweight0(並進)
    // 自由関節ボール等の二乗空気抵抗: F=-k|v|v を自由関節の並進DOFへ掛ける。drag(B,nfree)は[N s^2/m^2]で既定0(抵抗なし)。free_dofは各自由関節の先頭DOF。
    int nfree = 0;
    std::vector<int> free_dof;
    std::vector<float> drag;
    mx::array drag_a = mx::array({});
    std::vector<float> mass, com, fric, gain;  // (B,nb) 質量スケール / (B,nb,3) body座標系のCOMずれ[m] / (B) 摩擦スケール / (B,nu) アクチュエータ出力スケール
    mx::array mass_a = mx::array({}), com_a = mx::array({}), fric_a = mx::array({}), gain_a = mx::array({});
    void upload();
};

// 等式拘束のenv別on/off(MjmlxBatchedConfig::eq_toggle=1の時だけ作る)。ホスト側はenv主、GPU側はカーネルが読むSoA(eq*B+env)。値は0/1。
struct EqToggle {
    int B = 0, neq = 0;
    std::vector<float> act;
    mx::array act_a = mx::array({});
    void upload();
};

// mocap body(nmocap>0のモデルだけ作る)。host主(env主AoS: [env][mocapid][pos3,quat4])で、upload()がGPUへ上げる配列arrを作り直す。運動学カーネルが読む。
struct MocapBuf {
    int B = 0, nmocap = 0;
    std::vector<int> body;       // mocapid -> body id
    std::vector<float> init;     // 初期値(1env分 nmocap*7: body_pos/body_quat。mj_resetDataと同じ)
    std::vector<float> host;     // B*nmocap*7
    mx::array arr = mx::array({});
    void upload() { arr = mx::array(host.data(), {B * nmocap * 7}, mx::float32); mx::eval(arr); }
};

struct BatchedSim {
    const Model* model;
    int num_envs;
    MjmlxBatchedConfig config;

    // Batched state: [num_envs, ...] arrays
    mx::array qpos = mx::array({});
    mx::array qvel = mx::array({});
    mx::array xpos = mx::array({});
    mx::array xquat = mx::array({});

    // Observation fields: [num_envs, ...] arrays
    mx::array subtree_com = mx::array({});   // (B, nbody, 3)
    mx::array cinert = mx::array({});        // (B, nbody, 10)
    mx::array cvel = mx::array({});          // (B, nbody, 6)
    mx::array qfrc_actuator = mx::array({}); // (B, nv)
    // warmstart(MuJoCoのqacc_warmstart): 前stepのsolver qacc(SoA、B*nv)。solver_warmstartのときだけstepの入出力に使う。reset系で該当envを0に戻す
    bool solver_warmstart = false;
    int max_contacts = 128;  // 1envあたりの接触数の上限(GPU)
    mx::array qacc_prev = mx::zeros({1});
    // sleep: 眠れる物体(free jointが1つだけの木)の数と、その状態(SoA: [カウンタnslp本, 眠っているか nslp本] x B)。sleep_slots>0のときだけstepの入出力に使う
    int sleep_slots = 0;
    int pending_substeps = 0;  // 未評価のまま積んだsubstep数(mjmlx_batched_step_nが数え、evalで0に戻す)
    mx::array sleep_state = mx::zeros({1});
    mx::array cfrc_ext = mx::array({});      // (B, nbody, 6)
    mx::array overflow_coll = mx::array({}), overflow_solver = mx::array({});  // 直近stepで上限超過により落とした接触数(B)。GPU衝突+ソルバ経路のみ

    // Compiled+vmapped step function
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_step;

    // カメラ描画用: qpos(B*nq)からGPU運動学カーネルだけを再実行する(stepには含めない)。出力はkernelの9出力(SoA: 要素(成分,env)は成分*B+env)。
    std::function<std::vector<mx::array>(const mx::array&)> kinematics;

    // sensor (MJCF <sensor>)。nsensor==0なら空で、stepに追加コストはない
    std::shared_ptr<SensorCtx> sensor;

    // 直近substepの接触(touchセンサがあるときだけstepが出力する): contact_data(B*MAX_CON*8: pos3,normal3,dist,pair)、接触数(B)、接触ごとの法線力(B*MAX_CON)
    mx::array con_data = mx::array({});
    mx::array con_cnt = mx::array({});
    mx::array con_fn = mx::array({});

    // env別の物理ランダム化。nullptrならカーネルにバッファを足さない(従来と同一のシェーダ)
    std::shared_ptr<EnvRand> env_rand;

    // 等式拘束のenv別on/off。nullptrならカーネルにバッファを足さない(従来と同一のシェーダ)
    std::shared_ptr<EqToggle> eq_toggle;

    // actuatorのactivation(B, na)。act_stepはna>0かつ動力学ありのactuatorがある時だけ設定され、{ctrl, act}から{forwardに渡すctrl, 次のact}を返す
    mx::array act = mx::array({});
    std::function<std::vector<mx::array>(const mx::array&, const mx::array&)> act_step;

    // mocap body(nmocap>0のときだけ非null)
    std::shared_ptr<MocapBuf> mocap;
    // mjmlx_batched_reset_keyframeが設定するctrl(B, max(nu,1))。stepにctrl=NULLを渡したときに使う(空ならゼロ)。
    mx::array ctrl_held = mx::array({});
};

// sensor.cpp
std::shared_ptr<SensorCtx> make_sensor_ctx(const mjModel* m, int num_envs);
void sensor_before_step(SensorCtx& ctx, const BatchedSim& sim);  // step前の出力(xpos/cvel等)を保存(accelerometerの差分用)
void sensor_mark_reset(SensorCtx& ctx, const int* reset_mask, int num_envs);
void sensor_compute(SensorCtx& ctx, const BatchedSim& sim, std::vector<float>& out);  // (B, nsensordata)をhostで計算
int sensor_nsensordata(const SensorCtx& ctx);
bool sensor_needs_contacts(const SensorCtx& ctx);  // touchセンサがあるとき、stepが接触配列(con_*)を出力する

// ── Module functions (internal C++ API) ──────────────────────

// camera.cpp / camera_stub.cpp: mkxの初期化前にgraphics+compute queueとindirect描画featureを持つデバイスを注入する(不可なら何もしない)
void camera_prepare_device();

// io.cpp
Model load_model(const char* xml_path);
Model load_model_from_string(const char* xml_string);
struct ModelLoadOptions { bool self_collision = true; int max_condim = 0; };
std::pair<Model, mjModel*> load_model_pair(const char* xml_path, const ModelLoadOptions& opts = {});
std::pair<Model, mjModel*> load_model_from_string_pair(const char* xml_string, const ModelLoadOptions& opts = {});
Data make_data(const Model& model);

// math.cpp
mx::array cross(const mx::array& a, const mx::array& b);
mx::array norm(const mx::array& x);
mx::array normalize(const mx::array& x);
mx::array quat_mul(const mx::array& q1, const mx::array& q2);
mx::array quat_inv(const mx::array& q);
mx::array quat_to_mat(const mx::array& q);
mx::array rotate(const mx::array& vec, const mx::array& quat);
mx::array quat_integrate(const mx::array& q, const mx::array& v, float dt);
mx::array axis_angle_to_quat(const mx::array& axis, const mx::array& angle);
mx::array inert_mul(const mx::array& inert, const mx::array& vel);
mx::array motion_cross(const mx::array& u, const mx::array& v);
mx::array motion_cross_force(const mx::array& v, const mx::array& f);
std::pair<mx::array, mx::array> orthogonals(const mx::array& n);
mx::array closest_segment_point(const mx::array& a, const mx::array& b, const mx::array& pt);
std::pair<mx::array, mx::array> closest_segment_to_segment_points(
    const mx::array& a0, const mx::array& a1,
    const mx::array& b0, const mx::array& b1);

// support.cpp
bool is_sparse(const Model& m);
std::pair<mx::array, mx::array> local_to_global(
    const mx::array& world_pos, const mx::array& world_quat,
    const mx::array& local_pos, const mx::array& local_quat);
mx::array make_m(const Model& m, const mx::array& a, const mx::array& b,
                 const mx::array& d_diag = mx::array({}));
mx::array full_m(const Model& m, const Data& d);
mx::array mul_m(const Model& m, const Data& d, const mx::array& vec);
mx::array xfrc_accumulate(const Model& m, const Data& d);
std::pair<mx::array, mx::array> jac(const Model& m, const Data& d,
                                     const mx::array& point, int body_id);

// batched.cpp
std::function<std::vector<mx::array>(const std::vector<mx::array>&)>
make_batched_step(const Model& m, int num_envs, bool use_gpu, int solver_iterations_override = 0, const void* owner = nullptr,
                  std::function<std::vector<mx::array>(const mx::array&)>* kinematics_out = nullptr,
                  std::shared_ptr<EnvRand> env_rand = nullptr, std::shared_ptr<MocapBuf> mocap = nullptr, bool cfrc_wrench = false, std::shared_ptr<EqToggle> eq_toggle = nullptr,
                  bool* warmstart_out = nullptr, int max_con = 128, int max_efc = 256, int cg_iters = 30, float sleep_tol = 0.0f, int sleep_steps = 25, int* sleep_slots_out = nullptr, bool legacy = false);  // sleep_slots_out: sleepが有効なら眠れる物体の数(stepは入力の末尾にsleep状態、出力の末尾に次の状態を持つ)  // warmstart_out: solverがwarmstartを使うなら true(stepは入力[3]にqacc_prev、出力の末尾に次のqacc_prevを持つ)

// ── Vmap-compatible functions (pure MLX graph, no eval/data) ──

// gpu_linalg (smooth_vmap.cpp) — vmap-compatible Cholesky for Newton solver
mx::array cholesky_gpu(const mx::array& A, int n);
mx::array cholesky_solve_gpu(const mx::array& L, const mx::array& b, int n);

// smooth_vmap.cpp
Data vmap_com_pos(const Model& m, Data d);
Data vmap_crb(const Model& m, Data d);
Data vmap_factor_m(const Model& m, Data d);
mx::array vmap_solve_m(const Model& m, const Data& d, const mx::array& rhs);
Data vmap_com_vel(const Model& m, Data d);
Data vmap_rne(const Model& m, Data d);
Data vmap_tendon(const Model& m, Data d);
Data vmap_transmission(const Model& m, Data d);

// constraint_vmap.cpp
Data vmap_collision(const Model& m, Data d);
Data vmap_make_constraint(const Model& m, Data d);

// solver_vmap.cpp
Data vmap_solve(const Model& m, Data d);

// forward_vmap.cpp
MJMLX_API Data vmap_forward(const Model& m, Data d, bool skip_contacts = false);

// Batched math helpers (math.cpp)
mx::array batched_cross(const mx::array& a, const mx::array& b);
mx::array batched_inert_mul(const mx::array& inert, const mx::array& vel);
mx::array batched_motion_cross_force(const mx::array& v, const mx::array& f);

} // namespace mjmlx

// Expose internal types as the opaque C handles
struct MjmlxModel {
    mjmlx::Model model;
    mjModel* mj_model = nullptr;  // kept alive for name2id / field accessors
    ~MjmlxModel() { if (mj_model) mj_deleteModel(mj_model); }
};
struct MjmlxData { mjmlx::Data data; const mjmlx::Model* model_ref; };
struct MjmlxBatchedSim {
    mjmlx::BatchedSim sim;

    // CPU batched path: dispatch_apply over N mjData* (fast C MuJoCo)
    bool cpu_mode = false;
    mjModel* mj_model = nullptr;            // GPUパスでカメラ描画が参照する(borrowed, レンダラ作成時にコピーするので作成後は不要)
    mjModel* cpu_model = nullptr;           // borrowed from MjmlxModel, not owned
    std::vector<mjData*> cpu_datas;
    mutable std::vector<float> sensordata_buf;  // get_sensordataの返却用
    std::shared_ptr<void> pack;                 // mjmlx_batched_set_pack_specのGPUカーネルと配置(batched.cpp内のPackSpec)
    std::shared_ptr<void> ray;                  // mjmlx_batched_raycastのGPUカーネル(batched.cpp内のRaySpec)

    ~MjmlxBatchedSim() {
        for (auto* d : cpu_datas) if (d) mj_deleteData(d);
    }
};

// CPU batched helper functions (defined in batched.cpp, used by bindings.cpp)
MJMLX_API void cpu_gather_state(MjmlxBatchedSim* handle);
MJMLX_API void cpu_sync_state(MjmlxBatchedSim* handle);
MJMLX_API void cpu_batched_step(MjmlxBatchedSim* handle, const float* ctrl_flat, int frame_skip);
