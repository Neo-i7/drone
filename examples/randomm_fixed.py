"""
randomm_fixed.py : Deep Koopman 学習用データ収集 (gym-pybullet-drones の VelocityAviary)

主な設計
 1. 入力 u は「速度指令ベクトル v_cmd [m/s] (3次元)」 (env の [方向, 速さ] とは別に、こちらを記録する)
 2. 指令を HOLD ステップ保持し、「HOLD ステップごと」に (x_k, u_k, x_{k+1}) を記録
 3. ホバー・ランダム速度・目標追従(+ノイズ)を混ぜて励起を増やす
 4. 指令の変化量を制限 (DV_MAX) して機体を不安定にしない
 5. 墜落/転倒を検知したら打ち切り、直前の数ステップも捨てる (壊れたデータを学習させない)
 6. エピソードごとに診断値を表示

使い方:
   python randomm_fixed.py                          # 既定: ctrl_freq=60, hold=6  (dt = 0.1 s)
   python randomm_fixed.py --ctrl_freq 30 --hold 3  # 比較用 (dt = 0.1 s)
   python randomm_fixed.py --gui --episodes 2 --sec 20 --out preview   # 画面を見ながら確認 (実時間で進む。本番データは上書きしない)
"""
import time
import argparse
import numpy as np
import pandas as pd
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

# ---------------- 設定 ----------------
GUI = False                    # True にすると、引数なしで実行してもシミュレーション画面が出る
PYB_FREQ = 240                 # 物理シミュレーション周波数 [Hz]
DEFAULT_CTRL_FREQ = 60         # 環境の制御周波数 [Hz] (240 の約数にすること)
DEFAULT_HOLD = 6               # 指令を保持する env ステップ数 -> モデル dt = HOLD / CTRL_FREQ
EPISODE_SEC = 60.0             # 一回の飛行の長さ
WARMUP_SEC = 1.0               # 記録しない助走(ホバー)

BOX_XY = 3.5                   # 飛行範囲 |x|,|y| < BOX_XY
Z_MIN, Z_MAX = 0.6, 2.0        # 高さの範囲
V_MAX = np.array([0.8, 0.8, 0.5])   # 速度指令の上限 [m/s] (成分ごと)
DV_MAX = 0.25                  # 1決定ステップあたりの指令変化量の上限 [m/s]

# 墜落/転倒の判定　　墜落が近い状態のデータを学習に入れるとモデルが壊れる　ので検知して捨てる
CRASH_Z = 0.15                 # [m] これより低いと墜落判定
CRASH_TILT = 1.0               # |roll|, |pitch| [rad]　転倒判定
CRASH_SPEED = 2.0              # [m/s]　暴走判定
CRASH_MARGIN = 5               # 異常検知の何決定ステップ前から捨てるか　
MIN_STEPS = 100                # これより短い飛行は捨てる

# 学習に使う状態 (obs 20次元の中から選ぶ)
#  obs = [位置pos(0:3), quat(3:7), roll,pitch,yaw(7:10), 速度vel(10:13), 角速度ang_vel(13:16), last_rpm(16:20)]
#  quat は rpy と重複、yaw は固定されておらず回転しうる、RPM は内部PIDの出力 なので外す
STATE_IDX = [0, 1, 2, 10, 11, 12, 7, 8, 13, 14, 15]   # pos, vel, roll, pitch, ang_vel (11次元)


def to_env_action(v_cmd, speed_limit):#指令の変換
    """v_cmd [m/s] -> VelocityAviary の action [[dx, dy, dz, 速さ割合]]"""
    norm = np.linalg.norm(v_cmd)                #速さ、ベクトルの長さ
    if norm < 1e-9:                             #速さが非常に小さい場合
        return np.zeros((1, 4))                 #ゼロの指令を返す　ホバリング中
    direction = v_cmd / norm                    #方向ベクトル
    return np.array([[direction[0], direction[1], direction[2], norm / speed_limit]])


def is_crash(o):#墜落判定
    return (o[2] < CRASH_Z or abs(o[7]) > CRASH_TILT or abs(o[8]) > CRASH_TILT
            or np.linalg.norm(o[10:13]) > CRASH_SPEED)                          #高さが低い or ロール角が大きい or ピッチ角が大きい or 速度が速い


def make_command_fn(rng):# ランダム指令の生成
    """数秒ごとにモードを切り替える速度指令生成器"""
    st = {"left": 0, "mode": "hover", "v": np.zeros(3), "goal": np.zeros(3)}        #あと何ステップ続けるのか、今のモード、ランダムモードで使う速度、目標追従モードで使う目標点

    def fn(pos):
        if st["left"] <= 0:
            st["left"] = int(rng.integers(5, 31))                                   # 5~30 決定ステップ 0.5~3秒間続ける
            r = rng.random()
            st["mode"] = "hover" if r < 0.15 else ("random" if r < 0.45 else "goal")#ホバリング15%, ランダム30%, 目標追従55%
            st["v"] = rng.uniform(-V_MAX, V_MAX)
            st["goal"] = np.array([rng.uniform(-BOX_XY + 0.5, BOX_XY - 0.5),        #飛行範囲3.5+-0.5
                                   rng.uniform(-BOX_XY + 0.5, BOX_XY - 0.5),
                                   rng.uniform(Z_MIN + 0.2, Z_MAX - 0.2)])
        st["left"] -= 1

        if st["mode"] == "hover":                                                   # 速度が0のときホバリング
            v = np.zeros(3)
        elif st["mode"] == "random":                                                # ランダムに指令 (ノイズを加えて少し揺らす)0.1?
            v = st["v"] + rng.normal(0, 0.1, 3)                                     # ランダムに速度を指令
        else:                                                                       # 目標 - 現在位置 に比例した速度
            v = 1.0 * (st["goal"] - pos) + rng.normal(0, 0.1, 3) 
        v = np.clip(v, -V_MAX, V_MAX)

        # 範囲外に出そうなら内向きにする
        if pos[0] > BOX_XY:  v[0] = -abs(v[0])
        if pos[0] < -BOX_XY: v[0] = abs(v[0])
        if pos[1] > BOX_XY:  v[1] = -abs(v[1])
        if pos[1] < -BOX_XY: v[1] = abs(v[1])
        if pos[2] < Z_MIN:   v[2] = abs(v[2])
        if pos[2] > Z_MAX:   v[2] = -abs(v[2])
        return v

    return fn


def run_episode(seed, gui, ctrl_freq, hold, episode_sec):#一回の飛行の準備
    rng = np.random.default_rng(seed) 
    init = np.array([[rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.9, 1.5)]])
    env = VelocityAviary(num_drones=1, initial_xyzs=init,
                         pyb_freq=PYB_FREQ, ctrl_freq=ctrl_freq, gui=gui)
    obs, _ = env.reset()
    speed_limit = env.SPEED_LIMIT
    dt_env = env.CTRL_TIMESTEP
    command_fn = make_command_fn(rng)
    if gui:
        import pybullet as p
        client = getattr(env, "CLIENT", 0)
        prev_pos = obs[0, 0:3].copy()

    for _ in range(int(WARMUP_SEC * ctrl_freq)):          # 助走 (記録しない)
        obs, *_ = env.step(to_env_action(np.zeros(3), speed_limit))

    X = [obs[0].copy()]
    U = []
    crashed = False
    v_prev = np.zeros(3)
    n_decisions = int(episode_sec * ctrl_freq / hold)
    for _ in range(n_decisions):
        v_des = command_fn(obs[0, 0:3])
        v_cmd = v_prev + np.clip(v_des - v_prev, -DV_MAX, DV_MAX)     # 指令の変化量を制限
        action = to_env_action(v_cmd, speed_limit)
        done = False
        for _ in range(hold):
            obs, reward, terminated, truncated, info = env.step(action)
            if gui:
                time.sleep(dt_env)
            if terminated or truncated:
                done = True
                break
        if done:
            break
        U.append(v_cmd.copy())
        X.append(obs[0].copy())
        v_prev = v_cmd
        if gui:                                            # 飛んだ軌跡を緑の線で描く
            cur = obs[0, 0:3].copy()
            p.addUserDebugLine(prev_pos.tolist(), cur.tolist(), [0, 1, 0], 2,
                               lifeTime=0, physicsClientId=client)
            prev_pos = cur
        if is_crash(obs[0]):
            crashed = True
            break
    env.close()

    if crashed:                                            # 異常の直前もすでに崩れているので捨てる
        n = max(len(U) - CRASH_MARGIN, 0)
        X, U = X[:n + 1], U[:n]
    if len(U) < min(MIN_STEPS, n_decisions // 2):
        return None, crashed, len(U)
    return (np.array(X), np.array(U), dt_env * hold, speed_limit), crashed, len(U)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true", help="シミュレーション画面を表示 (ファイル先頭の GUI=True でも可)")
    ap.add_argument("--sec", type=float, default=EPISODE_SEC, help="1エピソードの長さ[s] (画面確認なら 20 など短く)")
    ap.add_argument("--episodes", type=int, default=10)        # 採用するエピソード数
    ap.add_argument("--out", default="random_dataset", help="保存名 (拡張子なし)。画面確認なら preview など別名に")
    ap.add_argument("--ctrl_freq", type=int, default=DEFAULT_CTRL_FREQ)
    ap.add_argument("--hold", type=int, default=DEFAULT_HOLD)
    args = ap.parse_args()
    gui = args.gui or GUI
    assert PYB_FREQ % args.ctrl_freq == 0, "ctrl_freq は 240 の約数にしてください (30, 48, 60, 80, 120, 240 など)"
    print(f"ctrl_freq={args.ctrl_freq}Hz  hold={args.hold}  -> モデルの dt = {args.hold/args.ctrl_freq:.4f} s")

    save, rows = {}, []
    dt_model, kept, attempt = None, 0, 0
    while kept < args.episodes and attempt < 3 * args.episodes:
        res, crashed, n_raw = run_episode(attempt, gui, args.ctrl_freq, args.hold, args.sec)
        attempt += 1
        if res is None:
            print(f"[seed {attempt-1}] 破棄: 有効ステップが少なすぎる ({n_raw})" + ("  (墜落/転倒を検知)" if crashed else ""))
            continue
        X, U, dt_model, speed_limit = res
        ep = kept
        kept += 1
        tilt = np.abs(X[:, 7:9]).max()
        spd = np.linalg.norm(X[:, 10:13], axis=1).max()
        print(f"[seed {attempt-1}] 採用 episode {ep}: steps={len(U)}  min_z={X[:,2].min():.2f}  "
              f"max_tilt={tilt:.2f}rad  max_speed={spd:.2f}m/s  " + ("※途中で墜落検知→手前で打ち切り" if crashed else "正常"))
        save[f"X_{ep}"] = X          # (T+1, 20)  生の obs
        save[f"U_{ep}"] = U          # (T, 3)     速度指令 [m/s]
        for k in range(len(U)):
            row = {"episode": ep, "k": k}
            row.update({f"x_{i}": X[k, i] for i in range(X.shape[1])})
            row.update({f"u_{i}": U[k, i] for i in range(U.shape[1])})
            row.update({f"xnext_{i}": X[k + 1, i] for i in range(X.shape[1])})
            rows.append(row)

    if kept == 0:
        raise SystemExit("採用できたエピソードが 0 です。--ctrl_freq を上げる等を試してください。")
    if kept < 3:
        print("[警告] 採用エピソードが 3 未満です。train_koopman.py は 3 以上必要です。")

    np.savez(f"{args.out}.npz", dt=dt_model, state_idx=np.array(STATE_IDX), n_episodes=kept,
             ctrl_freq=args.ctrl_freq, pyb_freq=PYB_FREQ, hold=args.hold, **save)
    pd.DataFrame(rows).to_csv(f"{args.out}.csv", index=False)
    print(f"\n保存: {args.out}.npz / {args.out}.csv  エピソード数:", kept, " サンプル数:", len(rows))

    # ---- 確認用の出力 ----
    allX = np.concatenate([save[f"X_{e}"] for e in range(kept)])
    allU = np.concatenate([save[f"U_{e}"] for e in range(kept)])
    print("\n[位置の範囲] min", allX[:, 0:3].min(axis=0).round(2), " max", allX[:, 0:3].max(axis=0).round(2))
    print("[速度の範囲] min", allX[:, 10:13].min(axis=0).round(2), " max", allX[:, 10:13].max(axis=0).round(2))
    print("[roll,pitch の範囲 rad]", allX[:, 7:9].min(axis=0).round(2), allX[:, 7:9].max(axis=0).round(2))
    print("[入力 v_cmd の範囲]", allU.min(axis=0).round(2), allU.max(axis=0).round(2))
    print("[1ステップ(dt_model)での位置変化の標準偏差]", np.concatenate(
        [save[f"X_{e}"][1:, 0:3] - save[f"X_{e}"][:-1, 0:3] for e in range(kept)]).std(axis=0).round(4))
    print("\n期待する目安: 速度は ±1 m/s 程度、roll/pitch は ±0.5 rad 程度、z は 0.5 m 以上")


if __name__ == "__main__":
    main()