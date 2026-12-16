"""
show_prediction.py : 学習したモデルの予測を PyBullet の画面で見る (train_paper.py / train_koopman.py どちらのモデルでも可)

やること
  * 保存したデータ (random_dataset.npz) のエピソードから、入力 (速度指令) の列を取り出す
  * ドローンに同じ入力を与えて飛ばす (画面表示)
  * 各時刻で、ドローンの「現在の状態」からモデルに次の H ステップの位置を予測させ、赤い線で描く
  * ドローンが実際に飛んだ跡を緑の線で描く
    -> 赤い線の先へドローンが進めば、予測が合っている
  * 最後に、位置の予測誤差 (何ステップ先か別) を「何もしない予測」と比べて表示する

使い方:
   python show_prediction.py --model paper_132.pt
   python show_prediction.py --model paper_132.pt --episode 8 --horizon 10 --speed 2
"""
import argparse
import time
import numpy as np
import torch
import pybullet as p
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

from koopman_model import load_checkpoint

WARMUP_SEC = 1.0          # データ収集 (randomm_fixed.py) と同じ助走


def to_env_action(v_cmd, speed_limit):
    """v_cmd [m/s] -> VelocityAviary の action (randomm_fixed.py と同じ変換)"""
    norm = np.linalg.norm(v_cmd)
    if norm < 1e-9:
        return np.zeros((1, 4))
    d = v_cmd / norm
    return np.array([[d[0], d[1], d[2], norm / speed_limit]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--model", default="paper_model.pt")
    ap.add_argument("--episode", type=int, default=-1, help="使うエピソード番号 (-1 なら最後。学習に使っていないテスト用)")
    ap.add_argument("--horizon", type=int, default=10, help="何ステップ先まで予測して描くか (10 x 0.1s = 1s)")
    ap.add_argument("--speed", type=float, default=1.0, help="再生速度 (1=実時間, 2=2倍速, 0=待たない)")
    args = ap.parse_args()

    d = np.load(args.data)
    n_ep = int(d["n_episodes"])
    ep = args.episode if args.episode >= 0 else n_ep + args.episode
    U = d[f"U_{ep}"]                                           # (T, 3) 記録された速度指令
    X0 = d[f"X_{ep}"][0]                                       # 記録されたエピソードの開始時の状態 (obs 20次元)
    ctrl_freq = int(d["ctrl_freq"]) if "ctrl_freq" in d else 60
    hold = int(d["hold"]) if "hold" in d else 6
    dt_data = float(d["dt"])

    model, xs, us, state_idx, dt = load_checkpoint(args.model)
    assert abs(dt - dt_data) < 1e-9, f"モデルの dt={dt} とデータの dt={dt_data} が違います"
    assert list(state_idx[:3]) == [0, 1, 2], "状態の先頭3つが x,y,z であることを想定しています"
    Hs = args.horizon
    T = len(U)
    n_run = T - Hs + 1                                         # 先の入力が Hs 個そろう範囲だけ動かす
    print(f"episode {ep}: {T} ステップ中 {n_run} ステップを再生  dt={dt}s  ctrl_freq={ctrl_freq}  hold={hold}  予測 {Hs} ステップ先")

    env = VelocityAviary(num_drones=1, initial_xyzs=X0[0:3][None], pyb_freq=240, ctrl_freq=ctrl_freq, gui=True)
    assert abs(env.CTRL_TIMESTEP * hold - dt) < 1e-6, "環境の dt が学習時と違います"
    obs, _ = env.reset()
    client = getattr(env, "CLIENT", 0)
    speed_limit = env.SPEED_LIMIT
    for _ in range(int(WARMUP_SEC * ctrl_freq)):
        obs, *_ = env.step(np.zeros((1, 4)))

    red_ids = [None] * Hs                                      # 赤い線 (予測)。毎ステップ描き直す
    pos_hist, pred_hist = [obs[0, 0:3].copy()], []
    last_pos = obs[0, 0:3].copy()

    for k in range(n_run):
        t_start = time.time()
        x_phys = obs[0][state_idx]
        with torch.no_grad():
            xn = torch.tensor(xs.transform(x_phys), dtype=torch.float32)[None]
            un = torch.tensor(us.transform(U[k:k + Hs]), dtype=torch.float32)[None]
            pred_n = model.rollout(xn, un)[0].numpy()          # (Hs, nx) 正規化
        pred_pos = xs.inverse(pred_n)[:, 0:3]                  # (Hs, 3) 予測位置 (x_{k+1}..x_{k+Hs})
        pred_hist.append(pred_pos)

        pts = np.vstack([x_phys[0:3], pred_pos])
        for i in range(Hs):                                    # 赤: 予測の経路
            kw = dict(lineColorRGB=[1, 0, 0], lineWidth=3, lifeTime=0, physicsClientId=client)
            if red_ids[i] is None:
                red_ids[i] = p.addUserDebugLine(pts[i].tolist(), pts[i + 1].tolist(), **kw)
            else:
                p.addUserDebugLine(pts[i].tolist(), pts[i + 1].tolist(), replaceItemUniqueId=red_ids[i], **kw)

        action = to_env_action(U[k], speed_limit)              # 記録された入力をそのまま与える
        for _ in range(hold):
            obs, *_ = env.step(action)
        cur = obs[0, 0:3].copy()
        p.addUserDebugLine(last_pos.tolist(), cur.tolist(), [0, 1, 0], 2, lifeTime=0, physicsClientId=client)   # 緑: 実際の軌跡
        last_pos = cur
        pos_hist.append(cur)

        if args.speed > 0:
            time.sleep(max(0.0, dt / args.speed - (time.time() - t_start)))
    env.close()

    # ---- 予測誤差の集計: 時刻 k に出した予測の j ステップ先 vs 実際の位置 ----
    pos_hist = np.array(pos_hist)
    print(f"\n[位置の予測誤差 (再生した {n_run} ステップの平均)]   model / 何もしない予測")
    for j in sorted({1, max(1, Hs // 2), Hs}):
        e_m, e_b = [], []
        for k in range(n_run):
            if k + j < len(pos_hist):
                e_m.append(np.linalg.norm(pred_hist[k][j - 1] - pos_hist[k + j]))
                e_b.append(np.linalg.norm(pos_hist[k] - pos_hist[k + j]))
        print(f"  {j:2d} ステップ先 ({j*dt:.1f}s): {np.mean(e_m):.4f} m / {np.mean(e_b):.4f} m")
    print("  -> model が「何もしない」より小さければ、位置の予測が効いています")


if __name__ == "__main__":
    main()