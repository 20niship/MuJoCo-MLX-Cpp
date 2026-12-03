# 学習・検証のサンプル

エンジンの上で動くロボット環境、PPO学習、再生、CPU/GPUの比較。ここにあるのはサンプルコード(`libmjmlx`の一部ではない)で、エンジン直結のベンチ/ツールは[`scripts/`](../README_JA.md)に残している。

```
scripts/examples/
  common.py        Go2とG1の共通部分(クォータニオン関数、rsl_rl PPOの基本設定)
  go2/             Unitree Go2: mjmlx_go2_env.py, go2_terrain.py, train_go2_ppo.py, play_go2_cmd_vel.py,
                   compare_cpu_gpu_go2.py, example_go2_camera.py, example_go2_sensors.py
  g1/              Unitree G1: mjmlx_g1_env.py, train_g1_ppo.py, play_g1_cmd_vel.py, eval_g1_forward.py, compare_cpu_gpu_g1.py
  h1/              Unitree H1: mjmlx_h1_env.py, train_h1_ppo.py
  halfcheetah/     train_ppo.py, mjmlx_halfcheetah_vec_env.py(stable-baselines3のサンプル)
```

リポジトリのルートから実行する(例: `PYTHONPATH=<cu126等のtorch> uv run python scripts/examples/go2/train_go2_ppo.py ...`)。各スクリプトは自分のディレクトリ・`scripts/examples/`・`scripts/`を`sys.path`に入れるので、`common`・`mjmlx_sensors`・`mjmlx_camera_cuda`のimportはどこから実行しても通る。先にPythonパッケージをインストールしておく(`uv pip install -e .` または `just build-python`、[トップREADME](../../README_JA.md#ビルド))。スクリプトは`import vkmujoco`する。

ここで参照する動画はGitHubに添付したもので、リポジトリには含めない。

<table>
<tr>
<td align="center"><video src="https://github.com/user-attachments/assets/6b5d210c-da5b-401b-8277-287d5a3b85c3" controls muted width="400"></video><br><b>Go2</b> 平地cmd_vel(途中経過)</td>
<td align="center"><video src="https://github.com/user-attachments/assets/1c79aae8-1332-4f13-b42b-4f6cc9de6615" controls muted width="400"></video><br><b>G1</b> 前進専用、横から</td>
</tr>
</table>

## Go2の学習(PPO、rsl_rl)

```bash
uv sync --group build --group go2

# 平地 + Isaac Lab(UnitreeGo2FlatEnvCfg)準拠の報酬、PPO更新はCUDA
PYTHONPATH=<cu126等のtorch> uv run python scripts/examples/go2/train_go2_ppo.py \
  --flat --reward-preset isaac_flat --device cuda --envs 4096 --max-iterations 1500 --logdir runs/go2_flat

# 階段地形(既定)。チェックポイントは--logdir配下に50 iterationごと
uv run python scripts/examples/go2/train_go2_ppo.py --envs 2048 --logdir runs/go2_stairs

# 学習済み方策で前後左右のcmd_velを与え、タイル動画(runs/video/)と追従誤差を出す
uv run python scripts/examples/go2/play_go2_cmd_vel.py --logdir runs/go2_flat --reward-preset isaac_flat --speed 0.5

tensorboard --logdir runs/
```

主なオプション: `--reward-preset {relaxed,isaac_flat}`、`--device cuda`、`--no-self-collision --max-condim 3`(高速モード)、`--use-sensors`(batchedのIMU/接触センサ経由の観測)、`--cpu`(GPUエンジンの代わりにMuJoCo C)。`MJMLX_GO2_INTEGRATOR=implicitfast`でPDアクチュエータを陰的に積分する。

地形カリキュラム(`MjmlxGo2Env(terrain_curriculum=True, num_levels=4)` / `train_go2_ppo.py --terrain-curriculum`、既定オフ): Isaac Labの`TerrainImporter` + `terrain_levels_vel`相当。MuJoCoモデルは全envで共有なので、`StairsCurriculumTerrain`が段差の高さの違う上り階段の通路を`num_levels`本y方向に並べ(通路k: 段差 U(0.02 + 0.035k, +0.02)m、6段、段の奥行きは全通路共通)、各envは自分のレベルの通路の入口の平坦部にスポーンする(初期レベルは`0..num_levels//2`の一様乱数)。エピソード終了時にIsaacと同じ基準でレベルを更新する: スポーンからの移動距離が通路長の半分を超えたら+1、`||cmd_xy|| x 20秒 x 0.5`に満たなければ(上がった場合を除き)-1、最大を超えたらランダムなレベルに振り直し、最小は0。平均レベルは`Curriculum/terrain_level`にログされる。箱geomの総数は小さく保つこと: 64 envsで1ステップあたり既定の階段(22箱)で8ms、4通路(32箱)で9ms、40箱で64ms、60箱で240msと急に遅くなるので、`num_levels`は4を超えると遅い。バッチエンジンは高さ場(hfield)の接触に未対応(貫通する)なので通路は箱で作る。スモークテストのみ(256 envs x 40 iterationで有限、レベルが更新される)で、長時間学習は未実施。

アクチュエータモデル(`scripts/mjmlx_actuators.py`、numpy/torch対応): Isaac Labの`ActuatorBase`系に相当する`IdealPDActuator`、`DCMotor`(速度-トルクの直線飽和: スタールトルクと無負荷速度)、`DelayedPDActuator`(指令遅延のランダム化)、`ActuatorNetMLP`(位置誤差・速度の履歴から学習済みMLPでトルクを推定)。`MjmlxGo2Env(actuator_model="ideal"|"dc"|"net", actuator_net=...)`、学習は`train_go2_ppo.py --actuator-model {ideal,dc,net} [--actuator-net net.pt]`。既定の`ideal`はXMLのpositionアクチュエータのまま(従来と同一結果)。`dc`/`net`はXMLのアクチュエータをトルク直接入力にし、物理stepごとに`qpos/qvel`からトルクを計算する(`step(ctrl, 1)`をdecimation回呼ぶので`ideal`より遅い)。`dc`はkp 50 / kd 0.5、Isaac LabのGo2の飽和トルク23.5Nm・無負荷速度30rad/sを使う。学習済みactuator netは同梱しない(自作のtorchscriptを渡す)。

height scan(`MjmlxGo2Env(height_scan=True)` / `train_go2_ppo.py --height-scan`、既定オフ): Isaac Labの`Isaac-Velocity-Rough-Unitree-Go2-v0`のheight scannerに相当。1.6 x 1.0mを0.1m間隔(17 x 11 = 187本、yaw整列)のグリッドで、baseの20m上から下向きに`scripts/mjmlx_sensors.RayCaster`で撃ち(当たるのは地形geom=`geomgroup` 0のみ)、`clip(base_z - 命中点z - 0.5, -1, 1)`(地形に当たらないレイは-1)を観測の末尾に足す。観測は48次元から235次元になる。base姿勢は(リセット直後に古い)`xpos`ではなく`qpos`から取るので、リセットしたenvのscanも正しい。他の観測と同様、一様センサノイズ(+-0.1)は付けない。値は`tests/test_go2_height_scan.py`(`ctest -R go2_height_scan`)で地形の解析的な期待値と比較している。スモークのみで、scan付きの長時間学習は未実施。

Isaac Lab版からの簡略化: 既定ではheight_scannerなし(盲目方策。`--height-scan`で追加)、env別ドメインランダマイズは`--domain-rand`のみ(起動時に1回サンプル)、地形カリキュラムは`--terrain-curriculum`のときのみ(既定は固定難度)、`cmd_vel`はheading方式でなく`||cmd_vel||`範囲の直接サンプリング。

学習済み方策の再生(Go2、平地、`isaac_flat`、500 iteration、前後左右に0.5 m/sで指令。後退・左・右は追従するが前進だけ静止するので途中経過):

HalfCheetah-v4のPPOサンプル(stable-baselines3)は`scripts/examples/halfcheetah/train_ppo.py`(`just train-ppo`)。

## G1の学習(PPO、rsl_rl。Isaac Lab `Isaac-Velocity-Flat-G1-v0` の再現)

```bash
uv sync --group build --group go2 && just fetch-models        # menagerieのunitree_g1(29DoF)
PYTHONPATH=<cu126等のtorch> uv run python scripts/examples/g1/train_g1_ppo.py --device cuda --envs 4096 --max-iterations 1500 --logdir runs/g1_flat
uv run python scripts/examples/g1/play_g1_cmd_vel.py --logdir runs/g1_flat           # 前進/前進1.0/横/旋回のタイル動画 -> runs/video/g1_cmd_vel.mp4
uv run python scripts/examples/g1/compare_cpu_gpu_g1.py                              # MuJoCo Cとの1 step差
```

**再現元とその理由。** Isaac Lab v2.3.2の`Isaac-Velocity-Flat-G1-v0`を再現する: [`flat_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/flat_env_cfg.py)、[`rough_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py)(報酬を継承)、[`rsl_rl_ppo_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/agents/rsl_rl_ppo_cfg.py)(`G1FlatPPORunnerCfg`)、[`velocity_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py)、[`mdp/rewards.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/rewards.py)、[`isaaclab_assets/robots/unitree.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)の`G1_CFG`(アクチュエータ・初期姿勢)。理由: コードが実在し数値を全て読める、学習ライブラリ(rsl_rl PPO)がGo2環境と同じ、**平地(flat)cfgはheight scanner・質量/COMのランダム化・押しを使わない**(摩擦は0.8固定)ので本エンジンの制約(レイキャスト無し・1バッチ1モデル・地形カリキュラム無し)が影響しない、ローカルのIsaac Lab 2.3.2で同条件の学習曲線を比較できる。

検討して採用しなかったもの:
- [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)(`legged_gym/envs/g1/g1_config.py`): 12DoFのG1 URDF、隠れ層32のリカレントactor-critic、歩容位相寄りの報酬(`feet_swing_height`、`contact`など)でlegged_gym系。ライブラリもロボット定義も異なり、rsl_rlの学習と曲線を比較できない。
- MuJoCo Playground G1 joystick([`rss2025/.../locomotion/g1/joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py)): MJX/Warp + Brax PPO、制御0.02s・物理0.002s、`feet_phase`/`pose`報酬、押しとenv別のドメインランダマイズ(`randomize.py`、env別モデルパラメータが必要で本エンジンには無い)。
- HumanoidVerse / humanoid-gym / Genesisのlocomotion例: 未調査(Genesisの例はGo2)。

**Isaac Labと一致させたもの:** dt 0.005 x decimation 4、20秒エピソード、action=既定姿勢+0.5 x action、観測(99次元=胴体の線/角速度・重力投影・指令・関節角/速度・前回action)とIsaacと同じ一様観測ノイズ、heading方式のyaw指令・静止env 2%・10秒ごとの再サンプル(vx 0..1、vy -0.5..0.5)、平地の報酬一式(termination -200、track_lin 1.0、track_ang 1.0、lin_vel_z -0.2、ang_vel_xy -0.05、hip+kneeのtorque/acc、action_rate -0.005、二足のfeet_air_time 0.75 / 0.4s、feet_slide -0.1、flat_orientation -1.0、足首のリミット、hip/腕/腰の偏差。Isaacの`RewardManager`と同じく制御stepを掛ける)、胴体接触で終了、`G1_CFG`のPDゲイン(脚150-200/5、足首20/2、腕40/10)、既定姿勢、自己衝突なし、既定姿勢とランダムyawでリセット、PPO設定(actor/critic [256, 128, 128] ELU、entropy 0.008、lr 1e-3 adaptive、24 step/env)。

**差分(比較時の注意):**
- ロボット: menagerieの`g1.xml`は29DoF(腰3軸、腕7軸、指なし)。IsaacのG1は腰1軸・腕5軸・指14関節。余分な腰/手首の関節は同じ高い剛性にし、既存の偏差ペナルティの対象にした。骨盤の初期高さは足が床に付くように計算(0.80m、Isaacは0.74m)。
- 衝突: 床と衝突するのは足の球・骨盤・胴体・膝のみ(Isaacの`G1_MINIMAL_CFG`に相当、厳密な集合は異なる)。`actuatorfrcrange`は外し、Isaacの`effort_limit_sim`(300/20)は未適用(エンジンがアクチュエータ力をクランプしない)。関節の`frictionloss`は0(Isaacと同じ)、床摩擦0.8。
- 報酬のトルクと関節加速度はPD則と制御step間の差分で計算。接触/滞空時間と足速度は制御stepに1回のサンプル(Isaacは物理stepごと)。足速度はMuJoCoの`framelinvel`センサ(1 substep遅れ)。
- 積分: `implicitfast`でPDの速度項を陰的に扱う(IsaacはPhysXの陰的アクチュエータ)。

**実測(RTX 3060、1024 env、seed 42、24 step/env/iteration、各300 iteration。エピソード平均報酬 / 平均エピソード長[step、最大1000]):**

| iteration | 本リポジトリ | Isaac Lab 2.3.2(同じタスク・同じPPO設定) |
|---|---|---|
| 10 | -7.27 / 40.2 | -5.96 / 40.6 |
| 50 | -5.45 / 42.1 | -5.40 / 47.1 |
| 100 | -5.29 / 61.9 | -5.12 / 54.9 |
| 150 | -4.99 / 69.0 | -5.24 / 72.8 |
| 200 | -4.86 / 71.3 | -6.87 / 179.2 |
| 250 | -4.92 / 81.6 | -11.76 / 802.9 |
| 299 | -4.95 / 86.8 | -8.64 / 967.8 |

**最初の約150 iterationは曲線が近いが、その後Isaac LabのG1は倒れずに立ち続ける(エピソード長が1000のうち約970)ようになるのに対し、本リポジトリは学習が進まない(約87 step=約1.7秒で転倒)。Isaac Labの挙動は再現できていない。** 原因は未特定。分かっていること: 零action(既定姿勢・上記PDゲイン)だと、menagerieのG1はMuJoCo Cでも本エンジンでも約1.5秒で倒れるので、GPUエンジン固有の問題ではない。CPU/GPUの一致は、接触なしの1 stepで平均2.5e-6 rad、足の接触で立っている状態で約5e-5 radで、衝撃を含むランダムaction状態では平均5.8e-4 / p95 2.3e-3 rad(Go2は3.6e-5。solver反復数・condimが原因ではない)。未検証の候補: menagerieモデルとIsaacのG1 USDの質量・慣性・足形状の違い(手、4球の足)、PhysXとの接触の柔らかさの違い、effort limit未適用、接触サンプリングが制御stepに1回であること。300 iterationの方策を`scripts/examples/g1/play_g1_cmd_vel.py`で再生すると、4つの指令すべてで約1.5秒後に転倒する。

G1の物理は現状このエンジンで**遅い**: 約4〜5K env-steps/s(nv=35。1024 envsでsolverが1 substepあたり約50ms、Newton約8反復を超えても遅くならない。Go2はenvあたり約100倍速い)。1024 envで1 iterationあたり本環境は約5秒、Isaac Labは空いたGPUで約1秒で、既定の1500 iteration x 4096 envは数時間以上かかる。共有メモリsolverの上限をnv<=32から40に上げる試行は効果が無く戻した。H1は次の節。

### 前進専用タスク(`--forward-only`): G1が歩く

上の全方向タスクは我々の学習では収束しなかったので、前進専用のタスクを追加した(全方向モードはそのまま): 指令は`vx`を[0.4, 0.8] m/sの範囲、`vy = wz = 0`、heading方式と静止envなし。

```bash
PYTHONPATH=<cu126等のtorch> uv run python scripts/examples/g1/train_g1_ppo.py --forward-only --solver-iters 4 --envs 1024 --max-iterations 800 --device cuda --logdir runs/g1_forward_v1
# 最終の報酬重み(下記)で追加学習(例: 400 iteration)。直進版v3は --fwd-weights yaw_rate=-0.5,heading_hold=-1,lateral_vel=-1 を付けてこれから再開
uv run python scripts/examples/g1/eval_g1_forward.py runs/g1_forward_v3/model_1746.pt   # 256 env x 20秒: 転倒・速度・yaw速度・向きの変化
uv run python scripts/examples/g1/train_g1_ppo.py --forward-only --solver-iters 4 --envs 1024 --max-iterations 400 --device cuda --logdir runs/g1_forward --resume runs/g1_forward_v1/model_799.pt
uv run python scripts/examples/g1/play_g1_cmd_vel.py --forward-only --logdir runs/g1_forward --seconds 12   # vx 0.4 / 0.5 / 0.6 / 0.8 のタイル、市松模様の床
```

**以前「約1.5秒で転倒」した原因(MuJoCo Cで切り分け。GPUエンジンは無関係):** Isaac Labの足首ゲイン(kp 20、kd 2)では、既定姿勢は零actionでも立てない。静的に釣り合う倒立振子には足首の剛性がm*g*h_com(約35kg x 9.81 x 0.69m = 240 Nm/rad)より大きいことが必要で、足首のauthorityも小さい(action scale 0.5 rad x kp 20 = 10 Nm)。MuJoCo Cで既定姿勢を5秒走らせて足首kpを走査: kp 100は倒れ、kp 150は倒れるか傾く(kdによる)、kp 200以上は立つ(傾き0.05〜0.08 rad)。そこで前進専用タスクは足首PDを**200 / 5**にする(全方向の既定はIsaacの20 / 2のまま)。これでGPUエンジンでも零actionで6秒以上立っていられる。MuJoCo Cでも同じように倒れるので、GPUエンジンが原因ではない。未検証: effort limit、接触サンプリング頻度、足の形状。最終方策は`scripts/examples/g1/eval_g1_forward.py`で評価した。

**報酬(前進専用):** Isaac Labのflat G1の項(termination -200、lin_vel_z、ang_vel_xy、hip/kneeのtorque・acc、action_rate、二足のfeet_air_time 0.75、feet_slide、flat_orientation、足首のリミット、hip/腕/腰の偏差。すべて制御stepを掛ける)に次の変更を加えた: `track_lin_vel_xy_exp` 1.0→**2.0**(前進速度が主タスク)、`track_ang_vel_z_exp` 1.0→**2.0**、新しく**alive +0.5**。最初に`track_ang`を0.5にした学習は、円を描いて歩く方策(yaw速度約0.65 rad/s、指令0.4〜0.8に対して前進速度は0.2〜0.3 m/sのみ)に収束したため、2.0に上げてそのチェックポイントから追加学習した。

**結果(RTX 3060、1024 env、速度のため`--solver-iters 4`、800 + 400 iteration、合計約70分):** 学習時の平均エピソード長は799 iterationで965 / 1000(報酬16.2)、最後は954 / 1000(報酬30.0。最大エピソード長は1000 step=20秒)。最終チェックポイントを観測ノイズありで評価(256 env x 20秒、決定論的): **20秒以内に転倒したenvは0 %**、平均前進速度**0.54 m/s(平均指令0.60 m/s)**(12秒の再生では指令0.4 / 0.5 / 0.6 / 0.8に対して0.45 / 0.49 / 0.53 / 0.60 m/s、転倒なし)、横方向のずれ0.08 m/s。**このv2の方策は歩きながらまだ旋回していた**(平均yaw速度0.45 rad/s)ので弧を描いて進んだ。下のv3で直した。指令0.8では速度が指令に届かないのは残っている。Isaac Labには前進専用の設定が無いので、このタスクではIsaac Labの比較は行っていない。

#### 直進させる(v3): 追加した報酬と結果

追加(前進専用モードのみ。全方向の報酬は不変。他の項と同じく制御stepを掛ける):
- `yaw_rate_l2`(重み -0.5): 世界座標のyaw速度の2乗。
- `heading_hold`(-1.0): エピソード開始時の向きからのyawのずれの2乗。
- `lateral_vel_l2`(-1.0): 胴体の横方向速度の2乗。
- 指令にIsaac Labのheading方式を入れた: `wz`指令 = clip(0.5 x (開始時の向き - yaw))。観測(99次元)を変えずに向きのずれを方策が観測できる(チェックポイントは互換)。`track_ang`(2.0)がこれを追従する。

重みは短い試験(512 env、各150 iteration、v2から再開)で決めた。評価は`scripts/examples/g1/eval_g1_forward.py`(256 env x 20秒、観測ノイズあり。向きの変化は累積なので、旋回すると360度を超える):

| モデル | 20秒以内の転倒 | 平均vx(指令0.60) | 平均vy | yaw速度の平均 | yaw速度の絶対平均 | 20秒の向きの変化 | 進行方向/横方向の変位 | 進行角 |
|---|---|---|---|---|---|---|---|---|
| v1: `track_ang` 0.5(800 it) | 0 % | 0.31 | 0.14 | 0.75 | 1.31 | +817度 | 0.34 m / 0.40 m | 51度 |
| v2: `track_ang` 2.0(+400 it) | 0 % | 0.54 | 0.08 | 0.45 | 0.58 | +399度 | 1.23 m / 0.94 m | 43度 |
| A: yaw -0.5、heading -1、lateral -1(+150 it) | 0 % | 0.54 | 0.04 | 0.11 | 0.40 | +7.9度(絶対値11.4) | 10.5 m / 1.52 m | 8.5度 |
| B: yaw -2、heading -3、lateral -2(+150 it) | 0.4 % | 0.50 | 0.07 | 0.11 | 0.42 | +23.8度 | 9.1 m / 3.23 m | 20度 |
| **v3: Aの重みで+400 it(最終)** | 0.4 %(256中1、7秒で転倒) | 0.51 | -0.00 | **0.06** | 0.29 | **-2.6度(絶対値4.0)** | 10.2 m / 0.74 m | **4.1度** |

(yaw速度はrad/s、速度はm/s。横方向の変位=20秒時点の開始時の向きの直線からの横ずれの絶対値の平均。)同じ150 iterationでは強い重み(B)の方が悪かった。最終方策はほぼ直線で歩く(20秒で向きは約4度しか変わらない。再生のタイルでも軌跡はほぼ直線で、指令0.8では9.5 mで最大約0.6 mの片寄りがある)。yaw速度の平均は0.06 rad/s(目標は約0.1)。絶対値の平均(0.29)は歩容の左右の揺れであり、旋回ではない。前進速度は指令に届かない(0.51 / 0.60 m/s、最大指令では0.60 / 0.80)ことと、256 envのうち1つが転倒したことは未解決。動画(ローカル、commitしない): `runs/video/g1_forward_straight.mp4`(横から、市松模様の床、20秒)と`runs/video/g1_forward_straight_topdown.mp4`(真上から、胴体の軌跡を赤、1 m刻みの基準線)。

## H1の学習(PPO、rsl_rl。Isaac Lab `Isaac-Velocity-Flat-H1-v0` 相当)

```bash
uv sync --group build --group go2 && just fetch-models        # menagerie unitree_h1(19DoF、git管理外)
PYTHONPATH=<torch-cu126 etc.> uv run python scripts/examples/h1/train_h1_ppo.py --device cuda --envs 4096 --max-iterations 1000 --logdir runs/h1_flat
python tests/test_h1_env.py    # スモークテスト(モデルが無ければskip)。ctest -R h1_env
```

`scripts/examples/h1/mjmlx_h1_env.py`は`mjmlx_g1_env.py`に倣う。出典: Isaac Lab v2.3.2の`config/h1/{rough,flat}_env_cfg.py`、`agents/rsl_rl_ppo_cfg.py`(`H1FlatPPORunnerCfg`)、`isaaclab_assets/robots/unitree.py`の`H1_CFG`。
- 観測69 = base線/角速度、重力方向、指令、関節角/速度(各19)、前回action。Isaac Labと同じ一様観測ノイズ。dt 0.005 x decimation 4、20秒エピソード、action = 既定姿勢 + 0.5 x action、heading方式の指令(vx 0..1、vy 0、wz -1..1、2%静止、10秒ごとに再サンプル)、既定姿勢(hip_pitch -0.28、knee 0.79、ankle -0.52、shoulder_pitch 0.28、elbow 0.52)・x/y +-0.5m・ランダムyawでリセット。
- 報酬(各項に制御周期を掛ける): termination -200、`track_lin_vel_xy_exp` 1.0(yaw座標系、std 0.5)、`track_ang_vel_z_exp` 1.0(世界座標)、ang_vel_xy -0.05、dof_acc -1.25e-7、action_rate -0.005、feet_air_time 1.0(二足、閾値0.6秒)、feet_slide -0.25、flat_orientation -1.0、足首の`dof_pos_limits` -1.0(ソフトリミット係数0.9)、股関節yaw/roll偏差 -0.2、腕偏差 -0.2、胴体(torso)偏差 -0.1。IsaacのH1設定どおり`lin_vel_z`は無効、`dof_torques`は重み0(ログのみ)。終了条件は胴体(torso_link)の接触。
- PDゲインは`H1_CFG`(hip yaw/roll 150/5、hip pitch/knee/torso 200/5、足首 20/4、腕 40/10)、`forcerange`は`effort_limit_sim`(300、足首100)。PPOはactor/critic [128, 128, 128] ELU、lr 1e-3 adaptive、24 steps/env。
- 差分: IsaacのUSDの代わりにmenagerieの`h1.xml`を使う(関節のdamping 1 / armature 0.1はモデルのまま)。床と衝突するのは足と胴体のgeomだけ(`H1_MINIMAL_CFG`相当)。pelvisの初期高さは足が床に触れるよう計算する。PD項はimplicitfast積分。報酬のトルクと関節加速度はPD式と制御周期ごとの差分から計算する。
- 状況: スモークのみ(512 envs x 30 iterationがNaNなしで動き、報酬は有限)。収束は**確認していない**。零actionでは既定姿勢のまま約2秒以内に倒れる(足首kp 20。G1全方向タスクと同じ制約)。

### env別の物理ランダム化

質量・COM・摩擦・アクチュエータ出力をenvごとに変えられる(sim2real用のドメインランダマイズ)。`domain_rand`を有効にして作ったsimだけが、カーネルにenv別のバッファ読みを足す(無効=既定は従来と同じ速度・同じ結果)。

```python
sim = vkmujoco.create_batched(model, 4096, frame_skip=1, domain_rand=True)
sim.set_env_params(  # env_idx=Noneなら全env、配列なら指定envだけ更新。Noneの引数は変更しない
    env_idx=np.array([0, 5], np.int32),
    mass_scale=np.ones((2, model.nbody), np.float32),  # (n, nbody) bodyごとの質量と慣性の倍率
    com_delta=np.zeros((2, model.nbody, 3), np.float32),  # (n, nbody, 3) body座標系のCOMずれ[m]
    friction_scale=np.array([0.5, 1.2], np.float32),  # (n,) 全geomの摩擦の倍率
    gain_scale=np.ones((2, model.nu), np.float32),  # (n, nu) アクチュエータ出力の倍率
)
```

Go2学習は`--domain-rand`で、摩擦倍率U(0.5,1.25)・base質量加算U(-1,3)kg・base COMずれ±0.05m・アクチュエータ出力倍率U(0.9,1.1)を起動時にenv別サンプルする(リセットごとの再サンプルは未対応)。MuJoCo Cで同じ値に書き換えたモデルとの比較テストは`ctest -R env_rand`。`invweight`などのモデル定数は再計算しない。
