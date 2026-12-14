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

// Public type definitions for MuJoCo-MLX C API.
// All types are opaque handles -- internal state lives in C++.

#ifndef MJMLX_TYPES_H
#define MJMLX_TYPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define MJMLX_API __declspec(dllexport)
#else
#define MJMLX_API __attribute__((visibility("default")))
#endif

// Opaque handles
typedef struct MjmlxModel MjmlxModel;
typedef struct MjmlxData MjmlxData;
typedef struct MjmlxBatchedSim MjmlxBatchedSim;
typedef struct MjmlxCameraRenderer MjmlxCameraRenderer;

// Integrator types (matches MuJoCo mjtIntegrator)
typedef enum {
    MJMLX_INTEGRATOR_EULER = 0,
    MJMLX_INTEGRATOR_RK4 = 1,
    MJMLX_INTEGRATOR_IMPLICIT = 2,
    MJMLX_INTEGRATOR_IMPLICITFAST = 3,
} MjmlxIntegrator;

// Solver types (matches MuJoCo mjtSolver)
typedef enum {
    MJMLX_SOLVER_PGS = 0,
    MJMLX_SOLVER_CG = 1,
    MJMLX_SOLVER_NEWTON = 2,
} MjmlxSolver;

// Disable flags (MuJoCo mjtDisableBit と同じ値)。以前の値は mjtDisableBit とずれていた(PASSIVE=1<<5, GRAVITY=1<<6 など)ため修正した。
// 旧 MJMLX_DISABLE_PASSIVE は MuJoCo 3.x の SPRING+DAMPER に相当するため、互換のため両方のビットを立てた値で残す。
typedef enum {
    MJMLX_DISABLE_CONSTRAINT = 1 << 0,
    MJMLX_DISABLE_EQUALITY = 1 << 1,
    MJMLX_DISABLE_FRICTIONLOSS = 1 << 2,
    MJMLX_DISABLE_LIMIT = 1 << 3,
    MJMLX_DISABLE_CONTACT = 1 << 4,
    MJMLX_DISABLE_SPRING = 1 << 5,
    MJMLX_DISABLE_DAMPER = 1 << 6,
    MJMLX_DISABLE_PASSIVE = (1 << 5) | (1 << 6),
    MJMLX_DISABLE_GRAVITY = 1 << 7,
    MJMLX_DISABLE_CLAMPCTRL = 1 << 8,
    MJMLX_DISABLE_WARMSTART = 1 << 9,
    MJMLX_DISABLE_FILTERPARENT = 1 << 10,
    MJMLX_DISABLE_ACTUATION = 1 << 11,
    MJMLX_DISABLE_REFSAFE = 1 << 12,
    MJMLX_DISABLE_SENSOR = 1 << 13,
    MJMLX_DISABLE_EULERDAMP = 1 << 15,
} MjmlxDisableFlag;

// Model dimensions (returned by mjmlx_model_info)
typedef struct {
    int nq;       // generalized coordinates
    int nv;       // degrees of freedom
    int nu;       // actuators
    int na;       // activations
    int nbody;    // bodies
    int njnt;     // joints
    int ngeom;    // geoms
    int nsite;    // sites
    int ncon;     // max contacts
} MjmlxModelInfo;

// MjmlxBatchedConfig::domain_rand のビット。項目の設定はmjmlx_batched_set_env_params(BASE)とmjmlx_batched_set_env_params_ex(その他)。
enum {
    MJMLX_DR_BASE = 1,        // 質量/慣性スケール・COMずれ・摩擦スケール・アクチュエータゲイン
    MJMLX_DR_DAMPING = 2,     // dofごとのdampingスケール
    MJMLX_DR_ARMATURE = 4,    // dofごとのarmatureスケール
    MJMLX_DR_STIFFNESS = 8,   // dofごとのstiffnessスケール
    MJMLX_DR_GRAVITY = 16,    // 重力ベクトル
    MJMLX_DR_CONTACT = 32,    // 接触のsolref/solimp(全geom共通の値を設定する)
    MJMLX_DR_GEOM_SIZE = 128, // sphere/capsule/boxのsizeをenv別にする(衝突のみ。質量/慣性は連動しないのでMJMLX_DR_BASEのmass_scaleで別途指定する)
    MJMLX_DR_JOINT_LIMIT = 256, // joint limitのsolref/solimpを関節ごとにenv別にする(hinge/slide/ball。tendon limitは対象外)
    MJMLX_DR_TENDON_DAMPING = 512, // tendonごとのdampingスケール(Euler/RK4のみ。implicit系は未対応)
    MJMLX_DR_ACT_DAMPING = 1024,   // アクチュエータごとの速度項(biasprm[2]=-kv)のスケール(Euler/RK4のみ。gainprm側は変えない)
    MJMLX_DR_INVWEIGHT = 64,  // 質量スケールから接触のinvweightを 1/mass_scale で近似更新する(MJMLX_DR_BASEが必要。mj_setConstの再計算ではない)
};

// Batched simulation config
typedef struct {
    int num_envs;                     // number of parallel environments
    MjmlxIntegrator integrator;       // integration method
    int use_gpu;                      // 1 = use GPU GPU, 0 = CPU
    int solver_iterations;            // 0 = use model default, >0 = override solver iterations
    int domain_rand;                  // env別の物理ランダム化の項目をMJMLX_DR_*のビットで選ぶ(GPUパスのみ)。0 = 従来どおり。1 = 質量/COM/摩擦/ゲイン(mjmlx_batched_set_env_params)。無効な項目はバッファもGLSLも増えない
    int cfrc_wrench;                  // 1 = cfrc_extに摩擦力とトルク(ねじり/転がり)も含める(MuJoCo mj_rnePostConstraint相当。solverが接触ごとの6Dを書くぶん少し重い)。0 = 法線力のみ(従来)
    int eq_toggle;                    // 1 = 等式拘束のenv別on/off(mjmlx_batched_set_eq_active)を有効にする(GPUソルバのみ。拘束行のDにeq_activeを掛けるバッファ読みが増える)。0 = 従来どおり(追加コスト0)
    int max_contacts;                 // 1envあたりの接触数の上限(GPUのみ)。0 = 自動(max(128, 8*free joint数))
    int max_constraints;              // 1envあたりの拘束行数の上限(GPUのみ)。0 = 自動(max(256, 24*free joint数)。nv<=32は72まで)
    float sleep_tolerance;            // >0で物体のsleepを有効にする(GPUのfree jointが1つだけの木のみ)。物体の速さ(m/s相当)がこの値未満の状態がsleep_steps続くと止めて、衝突・拘束の計算から外す。0 = 無効(従来どおり)。MJCFの<flag sleep="enable"/>(+<option sleep_tolerance>)があればそちらを優先する
    int sleep_steps;                  // sleepするまでに速さがしきい値未満でなければならない連続step数。0 = 自動(25)
    int cg_iterations;                // Newton 1反復あたりのCG回数(GPUのnv>32経路)。0 = 自動(free joint 10個以下は30、超えると100)
    int legacy;                       // 0 = 自動(自由関節14個以上でtendon/fluid/muscle/site actuator/env乱択/等式トグルが無いモデルは、木ごと並列forward/euler・ブロックM・islandソルバ・衝突レーン並列を自動で使う)。1 = 常に従来経路
} MjmlxBatchedConfig;


#ifdef __cplusplus
}
#endif

#endif // MJMLX_TYPES_H
