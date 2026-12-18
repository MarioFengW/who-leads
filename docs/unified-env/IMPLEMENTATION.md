# 統一環境：實作說明（草稿）

程式在 `src/who_leads/envs/tidycarry/`，照 [`docs/unified-env-spec.md`](../unified-env-spec.md) 做。數字的來源見 [`EVIDENCE.md`](EVIDENCE.md)。

## 怎麼用

```python
import numpy as np
from who_leads.envs.tidycarry import TidyCarryEnv, Params, test_scenes
from who_leads.envs.tidycarry.replay import save_replay, plot_replay

env = TidyCarryEnv("T4", Params(), seed=0, record=True)   # Params() = spec v3 的機器人和評估規則
obs, info = env.reset(seed=7)                  # obs 形狀 (2, 93)：每台機器人一列
while True:
    actions = np.zeros((2, 3))                 # 每台 (vx, vy, turn)，範圍 [-1, 1]
    obs, reward, terminated, truncated, info = env.step(actions)  # 一步 = 一次決策（25 Hz）
    if terminated or truncated:
        break
print(info["outcome"])                         # success / detach / drop / collision / timeout
print(info["touch_count"], info["collision_count"], info["contact_time"])
save_replay(env, "ep.json", agents=["lucas/run_a", "ryan/run_b"])
plot_replay("ep.json", "ep.png")               # 2D 俯視圖（需要 matplotlib：uv sync --extra plot）
```

- 固定測試場景：`test_scenes("T4", n=128)`，用 spec v3 的**評估版起終點**（起點 x ∈ [1.5, 4]、終點 x ∈ [10, 12.5]、y ∈ [2, 8]，一半左右對調，距離 ≥ 6 m），每個場景都檢查過兩台加棒子走得過去（`route_length`，結果存在 `scene.meta["geodesic_len_m"]`）。seed 從 1,000,000,000 開始，訓練請用比它小的 seed。`env.reset(seed=...)` 和 `scene_from_seed` 預設是**訓練版**（全場、3–7 m），訓練怎麼放起終點各自決定。也可以 `env.reset(scene=...)` 直接給場景，或 `Scene.load("x.json")`。
- 評估規則就是 `Params()` 的預設值（碰撞結束這一趟、手腕力雜訊、障礙物 4 m 內）。訓練時可以改：`Params(contact_ends_episode=False)` 只記錄碰撞；雜訊和 R 也可以在訓練時逐步加上去，但**評估一律用預設值**。
- 自己做觀測：`env.raw_state()` 給所有原始狀態（世界座標）。參考觀測在 `obs.py`。
- **獎勵永遠是 0。** spec 說獎勵不統一，請用 `info` 自己算（`goal_distance`、`time_in_goal`、`wrench`、`peak_wrench_norm`、`events`、`bar_lin_vel` 等）。
- 測試：`uv run pytest tests/test_tidycarry_*.py`（56 個，約 15 秒）。

## 座標和動作

- 原點在場地左下角，公尺、弧度。robot 0 抓棒子負端，robot 1 抓正端。reset 時兩台都面向對方。
- 動作用**自己的棒子座標系**：x 沿著棒子、指向對方那端，y 往左。`(vx, vy) × 0.5 m/s` 是這台希望棒子怎麼移動，`turn × 轉速上限` 是希望棒子繞中心怎麼轉（逆時針為正）。每台只用自己的動作，換算成自己抓點的速度和底盤轉速，交給底盤的速度伺服。
- 兩台要做同一個動作時：robot 0 給 `(a, b, t)`，robot 1 給 `(-a, -b, t)`。兩個座位轉 180° 後完全一樣，所以同一個 policy 可以坐任一邊。
- 一次決策 = 2 個 20 ms 物理步 = 20 個 2 ms 的 MuJoCo 小步。replay 每 20 ms 存一幀。

## 三種 twist mode（spec 討論 1；v3 定案為 c）

| `twist_mode` | spec 選項 | 底盤轉速、轉向加速度上限 | 手腕扭轉剛性（沿棒 / 橫向 / 垂直軸，N·m/rad） | 行為 |
|---|---|---|---|---|
| `"free_yaw"`（**預設**，spec v3） | c | 1.57 rad/s、1.57 rad/s²，直線和轉向各自限制 | 40 / 60 / **0.5**（垂直軸阻尼 0.6）；底盤和棒子的相對轉角超過 ±120° 算脫手（`reason: arm_limit`） | 底盤可以自己轉，不會扭到手腕；推、拉超過 22 N 仍然脫手 |
| `"rigid"` | b | 0.625 rad/s、0.625 rad/s²（= 0.5 m/s ÷ 0.8 m）；超速時整個指令一起縮小 | 4 / 6 / 6 | 舊選項，留著比較用 |
| `"stiff"` | a | 同 `free_yaw` | 40 / 60 / 60 | 舊選項：轉向就扭脫 |

三種的平移剛性都是 1200 / 1200 / 4000 N/m，脫手門檻都是 22 N / 3.8 N·m 持續 20 ms。底盤速度伺服：1150 N/(m/s)，出力上限 **65 N**（v3；之前 374 N），轉向 124.6 N·m/(rad/s)、上限 124.6 N·m。

## 結束條件

- **detach**：任一手腕 |F| > 22 N 或 |M| > 3.8 N·m，連續 10 個 2 ms 小步。手腕的力和力矩來自 MuJoCo 的力／力矩感測器，每個小步讀一次（所以 env 一次跑一個小步，伺服也在同一個 Python 迴圈裡；為了速度用純 Python 浮點數寫）。
- **detach** 也包括：手腕繞垂直軸的角度（底盤相對棒子）超過 ±120°，手臂到極限。
- **collision / touch**（spec v3 第 5 節）：底盤或棒子碰到牆或障礙物，或兩台底盤互碰。同一對物體的一次接觸：中斷不超過 30 ms 算同一次（MuJoCo 在滑行時接觸會閃斷，實測最長 22 ms），中斷更久就結束，再碰到是新的一次。接觸開始或中途再次碰上時，沿法向的接近速度（用 `mj_step` 之前的速度，也就是接觸求解前）≥ 0.15 m/s，或持續超過 1 s（從第一次碰到算到最後一次碰到），就是 **collision**；其他是 **touch**。`contact_time` 是各次接觸時間相加。collision 預設結束這一趟（評估規則）；`Params(contact_ends_episode=False)` 時只記錄。touch 永遠不結束。`info["events"]` 裡是 `touch:<a>/<b>`（開始時）和 `collision:<a>/<b>`；`info["bumped"]` / `["bump_decisions"]` 算有任何接觸的決策數；`["touch_count"]`、`["collision_count"]`、`["contact_time"]` 是整趟的統計。**drop**：棒子碰地，永遠結束。
- **success**：棒子在終點**停住** 2 秒：每次決策結束時，棒子中心離終點 0.25 m 內，而且棒子中心的水平速度 ≤ 0.05 m/s（`Params.success_speed`，最高速度的 10%）。連續 50 次決策都符合才算；任何一次不符合就重新計時。只是經過終點、沒停下來的不算。
- **timeout**：45 秒（1125 次決策），回傳 `truncated=True`。
- **時間**：用實際積分過的 MuJoCo 小步算。detach、drop、collision 在發生的那個小步就停，所以最後一次決策可能不滿 40 ms；`info["time"]`、replay 最後一幀的 `t`、`info["step_dt"]`（這次決策實際跑了多久）都是真正的時間。

## 參考觀測（每台 93 個數）

自己的朝向和速度、棒子相對自己的位置／方向／速度、自己手腕的力和力矩（**有雜訊**：每軸 σ = 0.5 N / 0.05 N·m，每次決策重抽，同一個 seed 一樣；脫手判定用真值，`raw_state()["wrench"]` 是真值、`["wrench_sensed"]` 是加了雜訊的）、終點、最近 8 個障礙物（外牆也算，當成 box；**只列最近表面離自己底盤中心 4 m 內的**，其他格全 0）。全部在自己的座標系。**完全沒有對方的資訊**：觀測只從 `robot_view(raw, i)` 算，這個物件裡只有自己的東西。詳細排列見 `obs.py` 開頭。剩餘時間不在觀測裡。

**看不出自己坐哪一端**：第 8–10 個數是棒子長軸「從自己這端指向對方那端」的方向，所以 reset 時兩台都是 (1, 0, 0)。同一個世界裡把棒子轉 180°（兩台交換位置）、動作也交換，兩台的觀測剛好互換（測試裡跑 60 步檢查）。整個場景轉 180° 時，只有第 0–1 個數（自己在世界裡的朝向）會變。

**相容性**：f76faf5 之前第 8–10 個數是棒子從負端指向正端的方向，robot 1 的這三個數跟現在差一個負號。用舊觀測訓練的 checkpoint 坐 robot 1 時會看到反過來的輸入，要重新訓練（觀測長度沒變，還是 93）。

## 速度（單核心，`nice 19`，random 動作）

| Task | 不 reset 時 | 含 reset（random 動作平均 54 次決策就脫手） |
|---|---|---|
| T1 | 1560 次決策/秒 | 1170 |
| T4 | 1550 | 1370 |
| T8 | 1440 | 1250 |
| Maze | 1360 | 1190 |

時間大多花在 MuJoCo 的 `mj_step`（每小步約 17 µs，每次決策 20 步）。reset 約 4 ms，主要是每個場景重新編譯模型；訓練好的 policy 一趟有幾百次決策，這部分就不明顯。

## 隨機動作能撐多久（空場地，6000 次決策）

| 動作 | rigid | stiff | free_yaw |
|---|---|---|---|
| N(0, 1) 截到 [-1, 1] | 57 次決策（2.3 s） | 19（0.8 s） | 83（3.3 s） |
| N(0, 0.3) | 116（4.6 s） | 29（1.2 s） | 110（4.4 s） |

全部以 detach 結束。rigid 和 free_yaw 幾乎都是被力拉脫（22 N 很低：靜止就用掉 9.4 N），stiff 大多是被力矩扭脫。

## 評估流程（spec v3 第 6 節）

| 用途 | 指令 | 說明 |
|---|---|---|
| **benchmark** | `cross_eval.py OUT.json --kind T1 A=model.zip B=model.zip ...`（T4、T8 各跑一次） | 預設值就是 spec：固定的 v3 機器人和規則（不管 run 訓練時用什麼）、評估場景、每個有序配對 128 趟（不同 partner 兩個座位都測，也含自己配自己）。每對回報 success / detach / collision / drop / timeout、平均輕碰次數、平均接觸時間、成功趟的平均時間；`meta.benchmark` 標出是否符合 spec |
| 除錯、看軌跡 | `analyze_run.py RUN`（預設 64 趟） | 分類每一趟、存 replay；不是 benchmark |
| 挑 checkpoint | `sweep_checkpoints.sh` | 用另一組場景（SELECT_KEY）挑，挑到的再用測試場景跑 |
| 訓練結束自測 | `train_ppo.py` 寫的 `eval.json` | 只有自己配自己、`--eval-n` 趟；冒煙測試用 |
| 重跑舊結果 | `--rules train --scenes historical` | 見下一節 |

還沒有的：凍結的 partner 庫（兩邊各交的 agent）和腳本夥伴（被動跟隨、會側推）。目前的 probe 腳本夥伴只在 `probe.py` 裡。

## Spec v3 之前訓練的 run

v3 之前的 run（`cmd.txt` 裡沒有 `wrist_noise`）是在舊機器人上訓練的：374 N、垂直軸 0 剛性且沒有轉角上限、沒有雜訊、沒有 R、任何接觸都算碰撞。`analyze_run.py` / `cross_eval.py` 預設用 spec 規則評估（舊機器人在雜訊和 R 下會失靈）。加 `--rules train --scenes historical` 就用它訓練時的機器人和規則、在 v3 之前的測試場景上重跑（這組場景和舊程式產生的逐一相同，712 個場景驗證過）。只加 `--rules train` 的話，場景是新的評估版，數字不能跟舊結果比。`train_ppo.py --init-from` 可以從舊機器人接著練。

## 跟 spec 不同、或 spec 沒寫而我自己定的地方（v1 時期的紀錄；v3 的改動見上）

1. **動作的座標系**：spec 寫「往前、往旁、轉向」。這裡用「自己的棒子座標系」，x 指向對方（見上）。rigid 和 stiff 下底盤朝向幾乎等於棒子方向，所以差不多；free_yaw 下底盤可以轉開，兩者就不同。
2. **預設是 rigid（選項 b）**，因為它是測過學得起來的那個。spec 表上的 1.57 rad/s 只用在 stiff 和 free_yaw。
3. **spec 沒寫的數字**：轉向加速度 1.57 rad/s²（真機程式）；伺服增益 1150 N/(m/s)、推力上限 374 N、轉向增益和扭矩上限 124.6；手腕扭轉剛性 1x = 4 / 6 / 6、10x = 40 / 60 / 60 N·m/rad，阻尼照同樣的阻尼比；底盤碰撞方塊高 0.375 m（手臂沒有碰撞體）；牆和障礙物高 1.0 m；迷宮牆厚 0.15 m。
4. **手腕的兩個小 body 各 0.128 kg**（MuJoCo 的彈簧剛性高時，body 太輕會發散），這些質量從底盤和棒子扣掉，總質量不變。
5. **碰撞規則（討論 2）**：預設「碰到就結束」，可以關掉。目前任何接觸都算，沒有力道門檻。
6. **drop 實際上很難發生**：手腕連著時棒子掉不到地上，脫手又會先結束這一趟。
7. **「被擋住」的定義**：兩台沿著起點到終點的直線、棒子順著走時，掃過的範圍碰到任何東西（障礙物、內牆、**外牆**）。這個範圍是兩台加棒子的外框（2.14 × 0.50 m）從起點位置一路移到終點位置，四邊再各加 0.1 m，所以起點後面和終點前面也各多出 1.17 m。哪些場景被擋由 seed 決定：`seed % 5 != 0` 的被擋，所以任何連續 5 個 seed 剛好 4 個被擋，固定測試集（128 個）每個 task 都剛好 102 個（舊版是 T1 96、T4 108、T8 102、Maze 89）。`sample_scene` 不給 seed 時，還是以 80% 機率抽。
8. **場景其他規則**：起點和終點離所有牆（含內牆）≥ 1 m；起點時兩台加棒子的外框（2.14 × 0.50 m，每邊再留 0.1 m）不碰任何東西；終點至少有一個朝向放得下。T4 / T8 的障礙物可以互相重疊。**沒有檢查一定有路走得到。**
9. **Replay**：手腕力是「手腕施加在棒子上的力」，世界座標，靜止時是 `[0, 0, 9.4, 0, 0, 0]`（跟 spec 範例同號）。robot 1 一開始的 yaw 是棒子方向 + π（面向對方）。`start.bar_yaw` 是棒子從負端指向正端的方向。
10. **感測器時間**：MuJoCo 在每個小步積分前算感測器，所以手腕力比位置晚 2 ms。

## Probe（`probe.py`）

`ProbeTidyCarry` 符合 `docs/env-contract.md` 的 `ProbeableCarryEnv`。robot 0 是 focal；對方的手放開棒子（weld 關掉，底盤留在原地、不再碰撞），改成每個小步在對方的抓點施加 probe 的力，再加一個垂直的彈簧把那一端撐住（沒有力矩）。`StepRecord.forces` 第 0 列是 focal 手腕施加在棒子上的力，第 1 列是 probe 的力加上垂直支撐，都是這次決策的平均，三個軸都保留。`StepRecord.dt` 是這次決策實際跑的時間（最後一次可能不滿 40 ms）。

- **只算水平面**：垂直方向的力大多是在撐棒子的重量，會蓋掉水平方向的方向感。評分時用 `evaluate_probe_pair(..., axes=env.metric_axes)`（`(0, 1)`），heading、yield、conflict、做功都只看水平面。不給 `axes` 時跟以前一樣用三個軸，toy env 等其他用法不受影響。
- **env-contract 檢查**（`contract_check.py`，`scripts/probe_demo.py` 會跑）：T1、16 個 seed，onset 1 秒，probe 往棒子的側邊推 1 N。

| focal | 被推時的 authority | span | yield |
|---|---|---|---|
| `RigidHeadingFocal`（固定世界方向，不理對方） | 0.80 | 0.20 [0.18, 0.23] | 0/16 |
| `FollowBarFocal`（轉向棒子實際移動的方向） | 0.24 | 0.76 [0.69, 0.81] | 16/16 |

- **probe 不能推太大力**：對方那端在水平面上是自由的，側推 F 會在 focal 手腕上產生大約 F × 1.6 m 的力矩。超過 3.8 N·m 就脫手：靜態大約 2.4 N，加上擺動的過衝大約 1.2 N。實測 1.5 N 以上，rigid baseline 每個 seed 都會脫手。所以這裡用 1 N。
- **yield 要設最小力 0.5 N**：底盤是速度伺服、棒子很輕，等速移動時 focal 手腕的水平力幾乎是 0；onset 後棒子一擺，會短暫往 probe 的方向拉（約 0.45 N、5 次決策）。不設門檻的話，連 rigid baseline 也會被算成 yield（16/16）。

## 還沒做

- 3D 第一人稱、第三人稱畫面和手臂 IK（replay 裡的資料夠用）。
- 用這個 env 實際訓練、確認學得起來（包括 free_yaw）。
- reset 時不重新編譯模型（可以再快約 2 ms）。
