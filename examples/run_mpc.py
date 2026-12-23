"""
run_mpc.py : 学習済み Deep Koopman で 8の字軌道を追従する (gym-pybullet-drones の VelocityAviary)

モデルの種類で MPC を自動で切り替える
  * 論文構成 (train_paper.py のモデル, AE)      : 論文の式(11)  Σ (z-z_ref)^T Q (z-z_ref) + u^T R u,  z_ref = φ(x_ref)
  * z=[x;MLP(x)] 構成 (train_koopman.py のモデル) : 状態部分 (位置・速度・角度・角速度) のコスト + 入力変化量の罰則

使い方
  python run_mpc.py --model paper_132_e300.pt --gui
  python run_mpc.py --model paper_132_e300.pt --horizon 10 --omega 0.5 --png omega05.png
  (N を変えて比較するときは sweep_horizon.py)

共通の設計
  * 最適化は凸の箱型制約つき最小二乗を厳密に解く (koopman_mpc.py)
  * MPC の1ステップ = モデルの dt = HOLD 個の env ステップ (1回の入力を HOLD ステップ保持)
  * 入力は速度指令 [vx,vy,vz]。env への変換はデータ収集時と同じ関数
  * 入力制約は 学習データの範囲 (正規化で ±1)
"""
import argparse
import time
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

from koopman_model import load_checkpoint
from koopman_mpc import KoopmanMPC

# ---------- 設定 (データ収集 randomm_fixed.py と一致させること。ctrl_freq は --ctrl_freq で指定) ----------
PYB_FREQ = 240
WARMUP_SEC = 1.0

# ---------- MPC の既定値 ----------
DEFAULT_H = 20                          # 予測ステップ (20 x 0.1s = 2s)
DEFAULT_SEC = 60.0
# [z=[x;MLP(x)] 構成のみ] 重み (物理単位: 位置[m^-2], 速度[(m/s)^-2], 角度[rad^-2], 角速度[(rad/s)^-2], 入力[(m/s)^-2])
W_POS, W_POS_Z = 10.0, 30.0
W_VEL = 1.0
W_ANG, W_OMEGA = 0.1, 0.01
R_PHYS, S_PHYS = 0.01, 0.1              # 入力の大きさ / 入力の変化

# ---------- 参照 (8の字。--zamp > 0 で高さも振る) ----------
DEFAULT_AMP, DEFAULT_OMEGA, Z_REF = 1.0, 0.3, 1.0
AMP, OMEGA, ZAMP = DEFAULT_AMP, DEFAULT_OMEGA, 0.0      # run() が引数で上書きする


def figure8(t):
    pos = np.array([AMP * np.sin(OMEGA * t), 0.5 * AMP * np.sin(2 * OMEGA * t), Z_REF + ZAMP * np.sin(2 * OMEGA * t)])
    vel = np.array([AMP * OMEGA * np.cos(OMEGA * t), AMP * OMEGA * np.cos(2 * OMEGA * t),
                    ZAMP * 2 * OMEGA * np.cos(2 * OMEGA * t)])
    return pos, vel


def to_env_action(v_cmd, speed_limit):
    """v_cmd [m/s] -> VelocityAviary の action (randomm_fixed.py と同じ変換)"""
    norm = np.linalg.norm(v_cmd)
    if norm < 1e-9:
        return np.zeros((1, 4))
    d = v_cmd / norm
    return np.array([[d[0], d[1], d[2], norm / speed_limit]])


def tracking_r2(real, ref):
    """軸ごとの追従の決定係数 R^2 (参照の分散に対する誤差の割合)。参照が一定の軸は定義できないので除く。
    論文は図7の R² の定義を書いていないので、これは私たちの定義。"""
    out = {}
    for i, nm in enumerate("xyz"):
        ss_tot = ((ref[:, i] - ref[:, i].mean()) ** 2).sum()
        if ss_tot > 1e-9:
            out[nm] = float(1.0 - ((real[:, i] - ref[:, i]) ** 2).sum() / ss_tot)
    return out


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deep_koopman.pt")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--horizon", type=int, default=DEFAULT_H, help="MPC の予測ステップ数 N (論文は 5〜25 を比較)")
    ap.add_argument("--q", type=float, default=1.0, help="[論文モデルのみ] 潜在空間コストの重み Q=q*I")
    ap.add_argument("--r", type=float, default=0.01, help="[論文モデルのみ] 入力コストの重み R=r*I")
    ap.add_argument("--amp", type=float, default=DEFAULT_AMP, help="8の字の大きさ [m]")
    ap.add_argument("--omega", type=float, default=DEFAULT_OMEGA, help="8の字の速さ [rad/s]。最大速度は amp*omega [m/s]")
    ap.add_argument("--zamp", type=float, default=0.0, help="高さの振幅 [m]。0 なら高さ一定")
    ap.add_argument("--sec", type=float, default=DEFAULT_SEC, help="シミュレーション時間 [s]")
    ap.add_argument("--cost", choices=["auto", "state", "latent"], default="auto",
                    help="auto: 論文構成(AE)のモデルは潜在コスト、z=[x;MLP(x)] のモデルは状態コスト / "
                         "latent: 潜在全体のコスト(論文の式11)を強制 / state: 状態部分のコスト(AEモデルでは不可)")
    ap.add_argument("--s_phys", type=float, default=S_PHYS, help="[状態コストのみ] 入力変化量の罰則の重み (0 で無効)")
    ap.add_argument("--terminal", type=float, default=5.0, help="[状態コストのみ] 終端ステップの重みの倍率 (1 で無効)")
    ap.add_argument("--du_max", type=float, default=0.0,
                    help="環境に与える速度指令の、1ステップあたりの変化量の上限 [m/s] (0 で無効)。"
                         "データ収集 (randomm_fixed.py) は 0.25 で集めたので、その範囲に収めたいときは 0.25")
    ap.add_argument("--att_ref", choices=["zero", "current"], default="zero",
                    help="位置・速度以外の参照 (roll, pitch, 角速度): zero=0 を目標にする / current=現在値のまま (姿勢を拘束しない)")
    ap.add_argument("--png", default="mpc_result.png", help="結果の画像ファイル名")
    ap.add_argument("--no_plot", action="store_true", help="画像を作らない")
    ap.add_argument("--speed", type=float, default=1.0, help="GUI の再生速度 (1=実時間, 2=2倍速, 0=待たない)")
    ap.add_argument("--ctrl_freq", type=int, default=60, help="データ収集 (randomm_fixed.py) と同じ値にすること")
    return ap


def run(args, verbose=True):
    """1回の閉ループ実験。結果の指標と軌跡を dict で返す。"""
    global AMP, OMEGA, ZAMP
    AMP, OMEGA, ZAMP = args.amp, args.omega, args.zamp
    H = args.horizon
    log = print if verbose else (lambda *a, **k: None)

    model, xs, us, state_idx, dt = load_checkpoint(args.model)
    paper = not getattr(model, "keeps_state", True)       # True: 論文構成(AE)。z に状態を含まない
    if paper and args.cost == "state":
        raise SystemExit("論文構成(AE)のモデルでは、状態部分だけのコスト(--cost state)は使えません")
    latent_cost = (args.cost == "latent") or (args.cost == "auto" and paper)   # 潜在空間全体でコストを評価するか
    nx, nu = model.nx, model.nu
    A = model.A.weight.detach().double().numpy()
    B = model.B.weight.detach().double().numpy()
    HOLD = int(round(dt * args.ctrl_freq))
    log(f"dt={dt}s  HOLD={HOLD}  nx={nx} nu={nu} nz={model.nz}  state_idx={state_idx}")
    log("A のスペクトル半径:", np.abs(np.linalg.eigvals(A)).max())
    v_ref_max = AMP * OMEGA
    log(f"参照: amp={AMP}m omega={OMEGA}rad/s zamp={ZAMP}m  最大参照速度(各軸)={v_ref_max:.2f} m/s  "
        f"(学習データの速度指令の範囲 x,y: {us.s[0]:.2f}, {us.s[1]:.2f} m/s)")
    if v_ref_max > min(us.s[0], us.s[1]):
        log("  [注意] 参照速度が学習データの範囲を超えています。モデルは外挿になり、誤差が増える可能性があります")

    # 重み: 状態の obs 番号ごとに物理単位で指定 -> 正規化単位 (Δx)^2 = s^2 (Δx_n)^2
    w_by_obs = {0: W_POS, 1: W_POS, 2: W_POS_Z, 10: W_VEL, 11: W_VEL, 12: W_VEL,
                7: W_ANG, 8: W_ANG, 13: W_OMEGA, 14: W_OMEGA, 15: W_OMEGA}
    q_n = np.array([w_by_obs.get(oi, 0.0) for oi in state_idx]) * xs.s ** 2
    r_n = R_PHYS * us.s ** 2
    s_n = args.s_phys * us.s ** 2
    if latent_cost:
        # 論文の式(11): Σ (z-z_ref)^T Q (z-z_ref) + u^T R u,  z_ref = φ(x_ref),  u_min <= u <= u_max
        # (入力変化量の罰則と終端重みは論文に無いので使わない。Q=q*I, R=r*I は論文に値の記載がなく自分で決めた)
        log(f"[論文のMPC] 潜在空間 {model.nz} 次元でコストを評価  Q={args.q}*I  R={args.r}*I  N={H}")
        mpc = KoopmanMPC(A, B, model.nz, H, np.full(model.nz, args.q), np.full(nu, args.r), np.zeros(nu),
                         -np.ones(nu), np.ones(nu), terminal_scale=1.0)
    else:
        log(f"[状態コストのMPC] z=[x;MLP(x)] の x 部分でコストを評価  N={H}  入力変化量の罰則={args.s_phys}  終端倍率={args.terminal}")
        mpc = KoopmanMPC(A, B, nx, H, q_n, r_n, s_n, -np.ones(nu), np.ones(nu), terminal_scale=args.terminal)

    INIT = np.array([[0.0, 0.0, Z_REF]])
    env = VelocityAviary(num_drones=1, initial_xyzs=INIT, pyb_freq=PYB_FREQ, ctrl_freq=args.ctrl_freq, gui=args.gui)
    assert abs(env.CTRL_TIMESTEP * HOLD - dt) < 1e-6, "環境の dt が学習時と違います (--ctrl_freq を確認)"
    obs, _ = env.reset()
    speed_limit = env.SPEED_LIMIT

    if args.gui:
        import pybullet as p
        pts = [figure8(k * dt)[0] for k in range(int(2 * np.pi / OMEGA / dt) + 1)]
        for a, b in zip(pts[:-1], pts[1:]):
            p.addUserDebugLine(a.tolist(), b.tolist(), [1, 0, 0], 2, lifeTime=0)

    for _ in range(int(WARMUP_SEC * args.ctrl_freq)):             # 学習データ収集時と同じ助走
        obs, *_ = env.step(np.zeros((1, 4)))

    real, ref, pred_err_pos, pred_err_vel, solve_ms, step_ms = [], [], [], [], [], []
    aborted = False
    u_prev = np.zeros(nu)
    v_applied = np.zeros(3)                                  # 直前に環境へ与えた速度指令 [m/s]
    n_steps = int(args.sec / dt)
    for t in range(n_steps):
        t_start = time.time()
        t_c0 = time.perf_counter()                           # 1ステップの計算時間 (エンコーダ・参照の作成・最適化) の計測開始
        x_phys = obs[0][state_idx]
        xn = xs.transform(x_phys)
        with torch.no_grad():
            z0 = model.encode(torch.tensor(xn, dtype=torch.float32)[None])[0].double().numpy()

        # 参照: 各予測ステップ j=1..H の時刻 (t+j)*dt の 位置・速度 (その他の状態は --att_ref で 0 または現在値)
        x_ref = np.zeros((H, nx))
        other = np.zeros(nx) if args.att_ref == "zero" else x_phys.copy()      # 位置・速度以外の参照値
        for j in range(1, H + 1):
            pos, vel = figure8((t + j) * dt)
            full = {0: pos[0], 1: pos[1], 2: pos[2], 10: vel[0], 11: vel[1], 12: vel[2]}
            x_ref[j - 1] = [full.get(oi, other[i]) for i, oi in enumerate(state_idx)]
        x_ref_n = xs.transform(x_ref)
        if latent_cost:
            with torch.no_grad():
                ref_for_mpc = model.encode(torch.tensor(x_ref_n, dtype=torch.float32)).double().numpy()   # z_ref = φ(x_ref)
        else:
            ref_for_mpc = x_ref_n

        t_solve = time.perf_counter()                        # Windows の time.time() は分解能が粗いので perf_counter
        U, _ = mpc.solve(z0, ref_for_mpc, u_prev)
        solve_ms.append((time.perf_counter() - t_solve) * 1000)
        step_ms.append((time.perf_counter() - t_c0) * 1000)
        u_n = U[0]
        v_cmd = us.inverse(u_n)                              # 正規化 -> 物理 [m/s]
        if args.du_max > 0:                                  # 学習データの範囲 (指令の変化量) に収める
            v_cmd = v_applied + np.clip(v_cmd - v_applied, -args.du_max, args.du_max)
            u_n = us.transform(v_cmd)                        # 実際に与えた指令を、次の MPC の u_prev に使う
        v_applied = v_cmd.copy()
        action = to_env_action(v_cmd, speed_limit)

        for _ in range(HOLD):                                # 同じ入力を HOLD ステップ保持
            obs, reward, terminated, truncated, info = env.step(action)
        u_prev = u_n
        if args.gui and args.speed > 0:                      # 実時間に合わせて待つ (計算時間は差し引く)
            time.sleep(max(0.0, dt / args.speed - (time.time() - t_start)))

        # 診断: モデルの1ステップ予測が実際とどれだけ違ったか
        z1 = A @ z0 + B @ u_n                                # モデルが予測した次の潜在状態 -> 状態に戻す
        with torch.no_grad():
            xhat_n = model.decode(torch.tensor(z1, dtype=torch.float32)[None])[0].double().numpy()
        x_pred_phys = xs.inverse(xhat_n)
        x_now = obs[0][state_idx]
        pred_err_pos.append(np.linalg.norm(x_pred_phys[0:3] - x_now[0:3]))
        pred_err_vel.append(np.linalg.norm(x_pred_phys[3:6] - x_now[3:6]))

        pos_ref_now, _ = figure8((t + 1) * dt)
        real.append(obs[0, 0:3].copy())
        ref.append(pos_ref_now)
        if verbose and t % 50 == 0:
            e = np.linalg.norm(real[-1] - pos_ref_now)
            print(f"t={t*dt:5.1f}s  pos={np.round(real[-1],3)}  ref={np.round(pos_ref_now,3)}  err={e:.3f}m  v_cmd={np.round(v_cmd,3)}")
        o = obs[0]
        if terminated or truncated or o[2] < 0.15 or abs(o[7]) > 1.0 or abs(o[8]) > 1.0:
            log(f"中断: t={t*dt:.1f}s  z={o[2]:.2f}  roll={o[7]:.2f}  pitch={o[8]:.2f}  (機体が不安定)")
            aborted = True
            break
    env.close()

    real, ref = np.array(real), np.array(ref)
    err = np.linalg.norm(real - ref, axis=1)
    r2 = tracking_r2(real, ref)
    return {
        "N": H, "dt": dt, "paper": paper, "aborted": aborted, "steps": len(real),
        "real": real, "ref": ref, "err": err,
        "rms": float(np.sqrt(np.mean(err ** 2))), "max": float(err.max()),
        "r2": r2, "r2_mean": float(np.mean(list(r2.values()))) if r2 else float("nan"),
        "pred_err_pos": float(np.mean(pred_err_pos)), "pred_err_vel": float(np.mean(pred_err_vel)),
        # 最初の1回は初期化の時間が入るので計算時間の統計から除く
        "solve_mean": float(np.mean(solve_ms[1:] or solve_ms)), "solve_median": float(np.median(solve_ms[1:] or solve_ms)),
        "solve_max": float(np.max(solve_ms[1:] or solve_ms)),
        "step_mean": float(np.mean(step_ms[1:] or step_ms)), "step_median": float(np.median(step_ms[1:] or step_ms)),
        "step_max": float(np.max(step_ms[1:] or step_ms)),
    }


def main():
    args = build_parser().parse_args()
    res = run(args, verbose=True)
    err, real, ref, dt = res["err"], res["real"], res["ref"], res["dt"]
    print(f"\n位置誤差 RMS={res['rms']:.3f} m  最大={res['max']:.3f} m")
    print("追従の R² (軸ごと):", {k: round(v, 5) for k, v in res["r2"].items()}, "  ※参照が一定の軸は除く")
    print(f"モデルの1ステップ予測誤差(実機との差): 位置 平均={res['pred_err_pos']:.4f} m, 速度 平均={res['pred_err_vel']:.4f} m/s")
    print("  -> ここが大きいなら MPC ではなくモデル(学習)側の問題です")
    print(f"MPC の最適化時間: 平均 {res['solve_mean']:.2f} ms / 中央値 {res['solve_median']:.2f} ms / 最大 {res['solve_max']:.2f} ms  (N={res['N']})")

    if not args.no_plot:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(ref[:, 0], ref[:, 1], "k--", label="reference")
        ax[0].plot(real[:, 0], real[:, 1], label="DK-MPC")
        ax[0].axis("equal"); ax[0].grid(); ax[0].legend(); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
        ax[1].plot(np.arange(len(err)) * dt, err)
        ax[1].grid(); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position error [m]")
        plt.tight_layout()
        plt.savefig(args.png, dpi=120)
        print(args.png, "を保存")
        if args.gui:
            plt.show()


if __name__ == "__main__":
    main()