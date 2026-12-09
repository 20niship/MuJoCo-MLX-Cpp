#pragma once

// MjmlxBatchedConfig::domain_rand のビット(include/mjmlx/mjmlx_types.h の MJMLX_DR_* と同じ値。batched.cppでstatic_assertする)。
// 有効な項目だけカーネル生成時に#defineとバッファ入力を足すので、無効な項目はGLSLにもバッファにも現れない。
namespace mjmlx::mkx_kernels {
constexpr int DR_BASE = 1;        // 質量/慣性・COM・摩擦・アクチュエータゲイン
constexpr int DR_DAMPING = 2;     // dofごとのdampingスケール
constexpr int DR_ARMATURE = 4;    // dofごとのarmatureスケール
constexpr int DR_STIFFNESS = 8;   // dofごとのstiffnessスケール
constexpr int DR_GRAVITY = 16;    // 重力ベクトル
constexpr int DR_CONTACT = 32;    // 接触のsolref/solimp
constexpr int DR_GEOM_SIZE = 128; // sphere/capsule/boxのsize(衝突)
constexpr int DR_JOINT_LIMIT = 256; // joint limitのsolref/solimp(関節ごと)
constexpr int DR_TENDON_DAMPING = 512; // tendon damping(力 -c*速度)のスケール
constexpr int DR_ACT_DAMPING = 1024;   // アクチュエータの速度項(biasprm[2]、位置アクチュエータのkv)のスケール
constexpr int DR_INVWEIGHT = 64;  // 質量スケールからの接触invweightの近似更新(DR_BASEが必要)
} // namespace mjmlx::mkx_kernels
