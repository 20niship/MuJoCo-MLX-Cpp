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

// MuJoCo-MLX-Cpp public C API (GPU engine).
//
// GPU-accelerated (Vulkan) batched MuJoCo physics.
// Batched simulation (the single-env pipeline was removed).
//
// All handles are opaque. Data exchange uses float* pointers
// into GPU array storage (host-visible memory).

#ifndef MJMLX_H
#define MJMLX_H

#include "mjmlx_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================
// Library info
// ============================================================

MJMLX_API const char* mjmlx_version(void);

// ============================================================
// Model I/O
// ============================================================

// Load model from MJCF XML file. Returns NULL on error.
MJMLX_API MjmlxModel* mjmlx_load_model(const char* xml_path);

// Load model from MJCF XML string. Returns NULL on error.
MJMLX_API MjmlxModel* mjmlx_load_model_from_string(const char* xml_string);

// 読み込み時に適用するオプション(元のMJCFファイルは変更せず、コンパイル前にメモリ上のモデルを上書きする)。mjmlx_default_model_options()で初期化して使う。
//  self_collision: 0にするとロボット(関節を持つbodyとその子孫)のgeom同士の衝突を切る(各geomのconaffinityを0にする)。関節を持たない静的bodyやworld(地形)のgeomは書き換えず、それらとは衝突する。ロボットのgeomはcontype!=0の前提(MuJoCo既定は1)
//  max_condim: 0以外なら、ロボット(関節を持つbodyとその子孫)のgeomのcondimをこの値以下にする。3にすると足のねじり・転がり摩擦(condim 4/6)が無くなり並進摩擦のみになる(拘束行が減り速い)
// 既定(self_collision=1, max_condim=0)はmjmlx_load_modelと完全に同じ挙動。
typedef struct MjmlxModelOptions {
    int self_collision;
    int max_condim;
} MjmlxModelOptions;
MJMLX_API MjmlxModelOptions mjmlx_default_model_options(void);
MJMLX_API MjmlxModel* mjmlx_load_model_ex(const char* xml_path, const MjmlxModelOptions* options);
MJMLX_API MjmlxModel* mjmlx_load_model_from_string_ex(const char* xml_string, const MjmlxModelOptions* options);

// Free model and all associated memory.
MJMLX_API void mjmlx_free_model(MjmlxModel* model);

// Get model dimensions.
MJMLX_API MjmlxModelInfo mjmlx_model_info(const MjmlxModel* model);

// ============================================================
// Model field accessors (MuJoCo C conformance)
// ============================================================

// Get simulation timestep (model.opt.timestep).
MJMLX_API float mjmlx_model_opt_timestep(const MjmlxModel* model);

// Set simulation timestep.
MJMLX_API void mjmlx_model_set_opt_timestep(MjmlxModel* model, float dt);

// Get body mass for a specific body ID.
MJMLX_API float mjmlx_model_body_mass(const MjmlxModel* model, int body_id);

// Name-to-ID lookup (delegates to MuJoCo C mj_name2id).
// obj_type: MuJoCo object type (e.g., mjOBJ_BODY=1, mjOBJ_JOINT=2, mjOBJ_GEOM=5).
// Returns -1 if not found.
MJMLX_API int mjmlx_name2id(const MjmlxModel* model, int obj_type, const char* name);

// MJCF <sensor>のメタ情報(MuJoCoのsensor_type/sensor_adr/sensor_dim/名前)。
MJMLX_API int mjmlx_model_nsensor(const MjmlxModel* model);
MJMLX_API int mjmlx_model_nsensordata(const MjmlxModel* model);
MJMLX_API const char* mjmlx_model_sensor_name(const MjmlxModel* model, int sensor_id);  // 無名ならNULL
MJMLX_API int mjmlx_model_sensor_type(const MjmlxModel* model, int sensor_id);  // mjtSensor
MJMLX_API int mjmlx_model_sensor_adr(const MjmlxModel* model, int sensor_id);
MJMLX_API int mjmlx_model_sensor_dim(const MjmlxModel* model, int sensor_id);

// Access the underlying MuJoCo C mjModel pointer (for model field accessors).
// Returns a const mjModel* cast to void*. Valid for the lifetime of the MjmlxModel.
MJMLX_API const void* mjmlx_get_mj_model(const MjmlxModel* model);

// ============================================================
// Single-environment data container (state only; no single-env step/forward -- use mjmlx_batched_*)
// ============================================================

// Create simulation data for a single environment.
MJMLX_API MjmlxData* mjmlx_make_data(const MjmlxModel* model);

// Free simulation data.
MJMLX_API void mjmlx_free_data(MjmlxData* data);

// Reset data to initial state (qpos0, zero velocities). Analogous to mj_resetData.
MJMLX_API void mjmlx_reset_data(const MjmlxModel* model, MjmlxData* data);

// Set generalized coordinates. qpos must have model.nq elements.
MJMLX_API void mjmlx_set_qpos(MjmlxData* data, const float* qpos, int n);

// Set generalized velocities. qvel must have model.nv elements.
MJMLX_API void mjmlx_set_qvel(MjmlxData* data, const float* qvel, int n);

// Set actuator controls. ctrl must have model.nu elements.
MJMLX_API void mjmlx_set_ctrl(MjmlxData* data, const float* ctrl, int n);

// Get state pointers (zero-copy unified memory on Apple Silicon).
// These point into GPU array storage -- valid until next step/forward.
MJMLX_API const float* mjmlx_get_qpos(const MjmlxData* data, int* n_out);
MJMLX_API const float* mjmlx_get_qvel(const MjmlxData* data, int* n_out);
MJMLX_API const float* mjmlx_get_ctrl(const MjmlxData* data, int* n_out);

// Get derived quantities (zero-initialized by make_data; there is no single-env forward/step).
MJMLX_API const float* mjmlx_get_xpos(const MjmlxData* data, int* n_out);   // body positions [nbody*3]
MJMLX_API const float* mjmlx_get_xquat(const MjmlxData* data, int* n_out);  // body quaternions [nbody*4]
MJMLX_API const float* mjmlx_get_xipos(const MjmlxData* data, int* n_out);  // body COM positions [nbody*3]
MJMLX_API const float* mjmlx_get_cvel(const MjmlxData* data, int* n_out);   // body COM velocities [nbody*6]
MJMLX_API const float* mjmlx_get_qfrc_bias(const MjmlxData* data, int* n_out); // Coriolis+gravity [nv]
MJMLX_API const float* mjmlx_get_qacc(const MjmlxData* data, int* n_out);     // acceleration [nv]
MJMLX_API const float* mjmlx_get_qfrc_constraint(const MjmlxData* data, int* n_out); // constraint forces [nv]
MJMLX_API const float* mjmlx_get_qfrc_actuator(const MjmlxData* data, int* n_out);   // actuator forces [nv]
MJMLX_API const float* mjmlx_get_qfrc_passive(const MjmlxData* data, int* n_out);    // passive forces [nv]
MJMLX_API const float* mjmlx_get_qfrc_gravcomp(const MjmlxData* data, int* n_out);  // gravity compensation [nv]
MJMLX_API const float* mjmlx_get_qfrc_smooth(const MjmlxData* data, int* n_out);     // smooth forces [nv]
MJMLX_API const float* mjmlx_get_qacc_smooth(const MjmlxData* data, int* n_out);     // smooth acceleration [nv]
MJMLX_API const float* mjmlx_get_subtree_com(const MjmlxData* data, int* n_out);     // subtree COM [nbody*3]
MJMLX_API const float* mjmlx_get_cinert(const MjmlxData* data, int* n_out);          // body inertias [nbody*10]
MJMLX_API const float* mjmlx_get_cfrc_ext(const MjmlxData* data, int* n_out);        // external contact forces [nbody*6]
MJMLX_API int mjmlx_get_ncon(const MjmlxData* data);                                 // number of contacts
MJMLX_API int mjmlx_get_nefc(const MjmlxData* data);                                 // constraint rows

// ============================================================
// Batched simulation (compile + vmap -- GPU GPU)
// ============================================================

// Create batched simulation. Compiles and vmaps the step function.
MJMLX_API MjmlxBatchedSim* mjmlx_batched_create(
    const MjmlxModel* model,
    const MjmlxBatchedConfig* config);

// Free batched simulation.
MJMLX_API void mjmlx_batched_free(MjmlxBatchedSim* sim);

// Step all environments.
// ctrl: float[num_envs * nu] -- actuator controls for all envs
// After stepping, use mjmlx_batched_get_* to read state.
MJMLX_API void mjmlx_batched_step(
    MjmlxBatchedSim* sim,
    const float* ctrl);

// 同じctrlでn回stepする。GPU実行ではctrlのホスト->GPU転送が1回で済む。
MJMLX_API void mjmlx_batched_step_n(
    MjmlxBatchedSim* sim,
    const float* ctrl,
    int n);

// Reset environments where mask[i] != 0.
// mask: int[num_envs] -- nonzero = reset that env to initial state
MJMLX_API void mjmlx_batched_reset(
    MjmlxBatchedSim* sim,
    const int* reset_mask);

// Copies qpos+qvel out in one eval()/sync; cheaper than get_qpos+get_qvel since each mjmlx_batched_get_* call is its own Vulkan submit+wait on MKX.
MJMLX_API void mjmlx_batched_get_state(
    const MjmlxBatchedSim* sim, float* qpos_out, float* qvel_out,
    int* nq_out, int* nv_out);

// Overwrites the full qpos/qvel batch in one array rebuild each; prefer over looping mjmlx_batched_set_env_qpos/qvel per-env, which rebuilds+re-evals the whole B*nq/B*nv array on every call.
MJMLX_API void mjmlx_batched_set_state(
    MjmlxBatchedSim* sim, const float* qpos, const float* qvel);

// Get batched state pointers (host-visible GPU array storage).
// Returns float[num_envs * dim] for each quantity.
MJMLX_API const float* mjmlx_batched_get_qpos(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_qvel(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_xpos(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_xquat(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_subtree_com(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_cinert(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_cvel(const MjmlxBatchedSim* sim, int* n_out);
MJMLX_API const float* mjmlx_batched_get_qfrc_actuator(const MjmlxBatchedSim* sim, int* n_out);
// 直近のstepで接触数/拘束行の上限(衝突バッファ128/env、ソルバ行72or256)を超えて落とした接触数をenv別(各num_envs要素)に取得する。
// coll_out=衝突バッファあふれ, solver_out=ソルバ行あふれ(不要ならNULL)。落とす際は貫入の浅い接触から。呼ぶとevalして同期するので毎stepは呼ばない。
// 戻り値: 0=成功, -1=非対応(CPUモード等)。環境変数MJMLX_WARN_OVERFLOW=1なら初回超過でstderrに[mjmlx WARNING]を1回出す(step毎に同期するので診断用)。
MJMLX_API int mjmlx_batched_get_contact_overflow(const MjmlxBatchedSim* sim, float* coll_out, float* solver_out);
MJMLX_API const float* mjmlx_batched_get_cfrc_ext(const MjmlxBatchedSim* sim, int* n_out);

// MJCF <sensor>の値。float[num_envs * nsensordata]、各envの並びはMuJoCoのd->sensordata(sensor_adr)と同一。
// batchedの出力はstep開始時点の状態なので、mj_step後のsensordataと対応する。sensorが無いモデルではnsensordata=0・NULLを返す。
MJMLX_API int mjmlx_batched_nsensordata(const MjmlxBatchedSim* sim);
MJMLX_API const float* mjmlx_batched_get_sensordata(const MjmlxBatchedSim* sim, int* n_out);

// actuatorのactivation(mjData.act)。num_actはFILTER/FILTEREXACT/INTEGRATORを持つモデルのna(無ければ0)。
// get/setはfloat[num_envs * num_act]。resetでmask対象envのactは0に戻る。
MJMLX_API int mjmlx_batched_num_act(const MjmlxBatchedSim* sim);
MJMLX_API void mjmlx_batched_get_act(const MjmlxBatchedSim* sim, float* act_out);
MJMLX_API void mjmlx_batched_set_act(MjmlxBatchedSim* sim, const float* act);

// mocap body(MJCF mocap="true")。mocap_pos/mocap_quatからxpos/xquatが決まる(自由度なし)。weld等式拘束のターゲットに使う。nmocap==0のモデルは従来と同じシェーダ・入力。
// set/get: env_idx>=0でそのenv(pos[nmocap*3], quat[nmocap*4])、env_idx<0で全env(env主)。pos/quatはNULL可(その分は変更/取得しない)。resetでmocapはbody_pos/body_quatに戻る(mj_resetData)。戻り値: 0=OK, -1=不正/mocapなし。
MJMLX_API int mjmlx_batched_num_mocap(const MjmlxBatchedSim* sim);
MJMLX_API int mjmlx_batched_set_mocap(MjmlxBatchedSim* sim, int env_idx, const float* pos, const float* quat);
MJMLX_API int mjmlx_batched_get_mocap(const MjmlxBatchedSim* sim, int env_idx, float* pos, float* quat);

// keyframe(MJCF <keyframe>)からの初期化(mj_resetDataKeyframe相当)。key_ids[num_envs]: 0以上のenvだけそのkeyframeのqpos/qvel/act/mocap_pos/mocap_quat/ctrlをコピー(負は変更なし)。
// ctrlはstepにctrl=NULLを渡したときに使われる。戻り値: 0=OK, -1=不正, -2=key idが範囲外。
MJMLX_API int mjmlx_batched_num_keyframes(const MjmlxBatchedSim* sim);
MJMLX_API int mjmlx_batched_reset_keyframe(MjmlxBatchedSim* sim, const int* key_ids);

// Per-env state setters (for custom RSI resets with noise).
MJMLX_API void mjmlx_batched_set_env_qpos(MjmlxBatchedSim* sim, int env_idx, const float* qpos, int nq);
MJMLX_API void mjmlx_batched_set_env_qvel(MjmlxBatchedSim* sim, int env_idx, const float* qvel, int nv);

// inverse dynamics (mj_inverse相当)。現在のqpos/qvelと与えたqacc[B*nv]から、qfrc_inverse[B*nv] = M*qacc + qfrc_bias - qfrc_passive を各envで返す
// (MuJoCoのqfrc_inverseは「qfrc_applied + J'*xfrc_applied + qfrc_actuator」に等しい力)。passiveはバネ/ダンパ/gravcomp/fluidを含む。
// GPUは拘束力(接触/limit/等式/frictionloss/tendon拘束)を含まない自由空間のみ対応。拘束が有効な状態ではmj_inverseと一致しない。CPUモードはmj_inverse(拘束込み)。
MJMLX_API void mjmlx_batched_inverse(MjmlxBatchedSim* sim, const float* qacc_in, float* qfrc_out);

// env別の物理ランダム化(MjmlxBatchedConfig.domain_rand=1の時のみ。初期値は恒等)。env_idx[n]の各envに対し、NULLでない引数だけ更新する(env_idx=NULLならn=num_envsで全env)。
//   mass_scale[n*nbody]: bodyごとの質量と慣性の倍率(MuJoCoでbody_mass/body_inertiaを倍するのと同じ)
//   com_delta[n*nbody*3]: body座標系のCOM位置(body_ipos)に足すずれ[m]
//   friction_scale[n]: 全geomの摩擦係数(滑り/ねじり/転がり)の倍率
//   gain_scale[n*nu]: アクチュエータ出力(gain*ctrl+bias)の倍率(位置アクチュエータのkpとkvを同時に倍する)
// 戻り値: 0=OK, -1=ハンドル不正/domain_randが無効/CPUモード/n不正, -2=env_idxが範囲外。
MJMLX_API int mjmlx_batched_set_env_params(MjmlxBatchedSim* sim, const int* env_idx, int n, const float* mass_scale, const float* com_delta, const float* friction_scale, const float* gain_scale);

// env別ランダム化の拡張項目(対応するMJMLX_DR_*ビットを立てたものだけ設定できる。NULLの項目は更新しない)。env_idx/nはset_env_paramsと同じ。
//   dof_damping_scale / dof_armature_scale / dof_stiffness_scale [n*nv]: MuJoCoでdof_damping/dof_armature/jnt_stiffness相当(dofごと)を倍するのと同じ
//   gravity[n*3]: opt.gravity
//   contact_solref[n*2], contact_solimp[n*5]: 全geomのgeom_solref/geom_solimpをこの値にするのと同じ(接触のみ。joint limit等は対象外)。初期値はモデルの最初の接触ペアの値
// 戻り値: 0=OK, -1=ハンドル不正/CPUモード/n不正/対応ビットが無効, -2=env_idxが範囲外。
typedef struct {
    const float* dof_damping_scale;
    const float* dof_armature_scale;
    const float* dof_stiffness_scale;
    const float* gravity;
    const float* contact_solref;
    const float* contact_solimp;
    const float* joint_limit_solref;  // [n*nlimj*2] MJMLX_DR_JOINT_LIMIT。nlimj=limited関節の数。並びはjoint番号順のhinge/slide、続いてball。MuJoCoのjnt_solrefと同じ意味
    const float* joint_limit_solimp;  // [n*nlimj*5] 同上(jnt_solimp)
    const float* tendon_damping_scale;    // [n*ntendon] MJMLX_DR_TENDON_DAMPING。tendon_dampingを倍するのと同じ
    const float* actuator_damping_scale;  // [n*nu] MJMLX_DR_ACT_DAMPING。actuator_biasprm[2](位置アクチュエータのkv、-kv*速度の項)を倍するのと同じ
    const float* geom_size;  // [n*ngeom*3] MJMLX_DR_GEOM_SIZE。sphere r / capsule (r,半長) / box 半幅。他の型と未使用成分は名目値のままにすること
} MjmlxEnvParamsEx;
MJMLX_API int mjmlx_batched_set_env_params_ex(MjmlxBatchedSim* sim, const int* env_idx, int n, const MjmlxEnvParamsEx* p);

// 自由関節(ボール等)の二乗空気抵抗 F=-k|v|v [N s^2/m^2] をenv別に設定する。drag_kは(n, 自由関節数)で、自由関節はMJCFの出現順。既定は0(抵抗なし)。
// domain_rand=1のGPUシムのみ。戻り値: 0=OK, -1=ハンドル不正/domain_randが無効/CPUモード/n不正, -2=env_idxが範囲外, -3=自由関節が無い。
MJMLX_API int mjmlx_batched_set_free_drag(MjmlxBatchedSim* sim, const int* env_idx, int n, const float* drag_k);
// 等式拘束(connect/weld/joint/tendon)のenv別実行時on/off(MuJoCoのmjData.eq_active相当)。MjmlxBatchedConfig.eq_toggle=1のGPUシムのみ。初期値はMJCFのactive属性。
// env_idx<0で全env。無効の拘束は行のD(重み)を0にして解から外す(MuJoCoは行を作らないのと等価)。戻り値: 0=OK, -1=eq_toggle無効/CPUモード, -2=env_idxかeq_idが範囲外。
MJMLX_API int mjmlx_batched_set_eq_active(MjmlxBatchedSim* sim, int env_idx, int eq_id, int active);
MJMLX_API int mjmlx_batched_get_eq_active(const MjmlxBatchedSim* sim, int env_idx, int eq_id);  // 0/1、負=エラー(set_eq_activeと同じ)
MJMLX_API int mjmlx_batched_num_eq(const MjmlxBatchedSim* sim);  // mjModelのneq(eq_toggle無効なら0)
MJMLX_API int mjmlx_batched_num_free_joints(const MjmlxBatchedSim* sim);
// sleep有効時(sleep_tolerance>0)の、眠っている物体の印を out[env * 物体数 + k] (眠っていれば1、起きていれば0)に書く。out の長さは num_envs * 戻り値。戻り値は眠れる物体の数(sleepが無効なら0)。
MJMLX_API int mjmlx_batched_sleep_state(MjmlxBatchedSim* sim, float* out, int out_len);

// ホスト読み戻しは配列ごとに遅い(ステージングが非キャッシュ)ので、[qpos, qvel, 指定bodyの接触力ノルム, 指定dof範囲のqfrc_actuatorの二乗和と絶対値和]を1転送にまとめる。set_pack_specはstrideを返す(失敗-1)。
MJMLX_API int mjmlx_batched_set_pack_spec(MjmlxBatchedSim* sim, const int* body_ids, int nbody_sel, int dof_lo, int ndof);
MJMLX_API int mjmlx_batched_get_pack(MjmlxBatchedSim* sim, float* out);

// レイキャスト(mj_ray相当)。全env x nray本を1回のGPU dispatchで解く(GPU batchedのみ、stepの直後の姿勢に対する結果)。
// pnt/vec: [B*nray*3](vecは単位ベクトル。distはvec長単位)。dist_out: [B*nray](当たらなければ-1)、geomid_out: [B*nray](当たらなければ-1)。
// bodyexclude: このbodyのgeomは無視(無効は-1)。geomgroup: 6要素のフラグ(NULLで全group)。flg_static=0で静的body(world固定)のgeomを無視。
// 対応形状: plane / sphere / capsule / ellipsoid / cylinder / box。mesh / hfield / sdf は当たらない。成功0、失敗-1。
MJMLX_API int mjmlx_batched_raycast(MjmlxBatchedSim* sim, const float* pnt, const float* vec, int nray, int bodyexclude, const unsigned char* geomgroup, int flg_static, float* dist_out, int* geomid_out);

// Evaluate qpos + qvel in a single GPU fence. Call before get_qpos/get_qvel to
// avoid two sequential GPU syncs.
MJMLX_API void mjmlx_batched_eval_state(const MjmlxBatchedSim* sim);

// ============================================================
// Camera sensor (Vulkan, GPU batched sim only)
// ============================================================

// Creates a renderer for all <camera>s of the model, for every env. Pipelines are built here only; returns NULL on failure (no camera, no GPU, ...).
MJMLX_API MjmlxCameraRenderer* mjmlx_camera_create(MjmlxBatchedSim* sim, int width, int height);
MJMLX_API void mjmlx_camera_free(MjmlxCameraRenderer* r);
MJMLX_API int mjmlx_camera_count(const MjmlxCameraRenderer* r);

// Renders the current state of all envs x cameras with a single vkCmdDrawIndexedIndirect. Returns 0 on success.
MJMLX_API int mjmlx_camera_render(MjmlxCameraRenderer* r);

// Number of draw calls issued by the last render (always 1).
MJMLX_API int mjmlx_camera_draw_call_count(const MjmlxCameraRenderer* r);

// Read back the last render. rgb: uint8[num_envs * ncam * H * W * 3], depth: float[num_envs * ncam * H * W] (metres along the optical axis; background = zfar).
MJMLX_API int mjmlx_camera_get_rgb(MjmlxCameraRenderer* r, uint8_t* out);
MJMLX_API int mjmlx_camera_get_depth(MjmlxCameraRenderer* r, float* out);

// CUDA interop(Linux、VK_KHR_external_memory_fd): CPUを経由せず、描画結果をexport可能なデバイスメモリへコピーしてfdで渡す。非対応環境では supported=0 で、上のCPU読み出しを使う。
MJMLX_API int mjmlx_camera_gpu_supported(const MjmlxCameraRenderer* r);
MJMLX_API int mjmlx_camera_gpu_copy(MjmlxCameraRenderer* r); // render後に呼ぶ。完了待ちして0
// which=0: color(RGBA8, (env,cam,H,W,4)), 1: depth(float32, (env,cam,H,W))。新しいfd(所有権は呼び出し側)を返す。失敗は-1
MJMLX_API int mjmlx_camera_gpu_export_fd(MjmlxCameraRenderer* r, int which, uint64_t* alloc_size);

#ifdef __cplusplus
}
#endif

#endif // MJMLX_H
