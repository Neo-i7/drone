"""
run_nmpc.py : NN ダイナミクスを使う非線形 MPC (NN-NMPC) で 8 の字を追従する。
run_mpc.py (DK-MPC) と、同じ参照・同じ入力制約・同じ指令の変化量の制限・同じ指標で比べるためのスクリプト。

  python run_nmpc.py --model nn_d40.pt --horizon 20 --du_max 0.25 --no_plot
重みは物理単位で指定する (位置 q_pos [m^-2]、速度 q_vel [(m/s)^-2]、入力 r [(m/s)^-2])。run_mpc.py の --r は、正規化した潜在空間での重みで、意味が違う。
"""
import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

import run_mpc as rm
from koopman_model import Scaler
from nmpc_solver import NNDynamics, NMPC


def load_nn(path):
    ck = torch.load(path, map_location="cpu")
    assert ck.get("arch") == "nn", "train_nn_dynamics.py で作ったモデルを指定してください"
    return NNDynamics(ck["Ws"], ck["bs"]), Scaler(ck["x_c"], ck["x_s"]), Scaler(ck["u_c"], ck["u_s"]), ck["state_idx"], ck["dt"]


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nn_dynamics.pt")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--horizon", type=int, default=rm.DEFAULT_H)
    ap.add_argument("--q_pos", type=float, default=10.0, help="位置誤差の重み [m^-2]")
    ap.add_argument("--q_vel", type=float, default=1.0, help="速度誤差の重み [(m/s)^-2]")
    ap.add_argument("--r", type=float, default=0.01, help="入力の重み [(m/s)^-2]")
    ap.add_argument("--s", type=float, default=0.0, help="入力変化量の重み (0 で無効)")
    ap.add_argument("--maxiter", type=int, default=50, help="L-BFGS-B の反復回数の上限 (毎ステップ)")
    ap.add_argument("--amp", type=float, default=rm.DEFAULT_AMP)
    ap.add_argument("--omega", type=float, default=rm.DEFAULT_OMEGA)
    ap.add_argument("--zamp", type=float, default=0.0)
    ap.add_argument("--sec", type=float, default=rm.DEFAULT_SEC)
    ap.add_argument("--du_max", type=float, default=0.0, help="環境に与える速度指令の変化量の上限 [m/s] (0 で無効)")
    ap.add_argument("--att_ref", choices=["zero", "current"], default="zero")
    ap.add_argument("--png", default="nmpc_result.png")
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--ctrl_freq", type=int, default=60)
    return ap


def run(args, verbose=True):
    rm.AMP, rm.OMEGA, rm.ZAMP = args.amp, args.omega, args.zamp
    H = args.horizon
    log = print if verbose else (lambda *a, **k: None)
    model, xs, us, state_idx, dt = load_nn(args.model)
    nx, nu = model.nx, model.nu
    assert list(state_idx[:6]) == [0, 1, 2, 10, 11, 12], "状態の先頭6つは位置と速度であること"
    HOLD = int(round(dt * args.ctrl_freq))
    w = np.zeros(nx)
    w[0:3], w[3:6] = args.q_pos, args.q_vel
    nmpc = NMPC(model, H, w * xs.s ** 2, args.r * us.s ** 2, args.s * us.s ** 2, -np.ones(nu), np.ones(nu), maxiter=args.maxiter)
    log(f"[NN-NMPC] dt={dt}s HOLD={HOLD} nx={nx} nu={nu} N={H}  q_pos={args.q_pos} q_vel={args.q_vel} r={args.r} maxiter={args.maxiter}")

    env = VelocityAviary(num_drones=1, initial_xyzs=np.array([[0.0, 0.0, rm.Z_REF]]), pyb_freq=rm.PYB_FREQ,
                         ctrl_freq=args.ctrl_freq, gui=args.gui)
    assert abs(env.CTRL_TIMESTEP * HOLD - dt) < 1e-6, "環境の dt が学習時と違います (--ctrl_freq を確認)"
    obs, _ = env.reset()
    speed_limit = env.SPEED_LIMIT
    if args.gui:
        import pybullet as p
        pts = [rm.figure8(k * dt)[0] for k in range(int(2 * np.pi / rm.OMEGA / dt) + 1)]
        for a, b in zip(pts[:-1], pts[1:]):
            p.addUserDebugLine(a.tolist(), b.tolist(), [1, 0, 0], 2, lifeTime=0)
    for _ in range(int(rm.WARMUP_SEC * args.ctrl_freq)):
        obs, *_ = env.step(np.zeros((1, 4)))

    real, ref, pe_pos, pe_vel, solve_ms, step_ms, iters = [], [], [], [], [], [], []
    aborted = False
    v_applied = np.zeros(3)
    u_prev = us.transform(v_applied)
    n_steps = int(args.sec / dt)
    for t in range(n_steps):
        t_start = time.time()
        t_c0 = time.perf_counter()
        x_phys = obs[0][state_idx]
        xn = xs.transform(x_phys)
        x_ref = np.zeros((H, nx))
        other = np.zeros(nx) if args.att_ref == "zero" else x_phys.copy()
        for j in range(1, H + 1):
            pos, vel = rm.figure8((t + j) * dt)
            full = {0: pos[0], 1: pos[1], 2: pos[2], 10: vel[0], 11: vel[1], 12: vel[2]}
            x_ref[j - 1] = [full.get(oi, other[i]) for i, oi in enumerate(state_idx)]
        x_ref_n = xs.transform(x_ref)
        t_s = time.perf_counter()
        U, info = nmpc.solve(xn, x_ref_n, u_prev)
        solve_ms.append((time.perf_counter() - t_s) * 1000)
        step_ms.append((time.perf_counter() - t_c0) * 1000)
        iters.append(info["iters"])
        u_n = U[0]
        v_cmd = us.inverse(u_n)
        if args.du_max > 0:
            v_cmd = v_applied + np.clip(v_cmd - v_applied, -args.du_max, args.du_max)
            u_n = us.transform(v_cmd)
        v_applied = v_cmd.copy()
        action = rm.to_env_action(v_cmd, speed_limit)
        for _ in range(HOLD):
            obs, reward, terminated, truncated, info_env = env.step(action)
        u_prev = u_n
        if args.gui and args.speed > 0:
            time.sleep(max(0.0, dt / args.speed - (time.time() - t_start)))
        x_pred = xs.inverse(model.step(xn, u_n))
        x_now = obs[0][state_idx]
        pe_pos.append(np.linalg.norm(x_pred[0:3] - x_now[0:3]))
        pe_vel.append(np.linalg.norm(x_pred[3:6] - x_now[3:6]))
        pos_ref_now, _ = rm.figure8((t + 1) * dt)
        real.append(obs[0, 0:3].copy())
        ref.append(pos_ref_now)
        if verbose and t % 50 == 0:
            print(f"t={t*dt:5.1f}s  pos={np.round(real[-1],3)}  ref={np.round(pos_ref_now,3)}  err={np.linalg.norm(real[-1]-pos_ref_now):.3f}m  iters={info['iters']}")
        o = obs[0]
        if terminated or truncated or o[2] < 0.15 or abs(o[7]) > 1.0 or abs(o[8]) > 1.0:
            log(f"中断: t={t*dt:.1f}s  z={o[2]:.2f}  roll={o[7]:.2f}  pitch={o[8]:.2f}  (機体が不安定)")
            aborted = True
            break
    env.close()

    real, ref = np.array(real), np.array(ref)
    err = np.linalg.norm(real - ref, axis=1)
    r2 = rm.tracking_r2(real, ref)
    f = lambda a: a[1:] or a                      # 最初の 1 回は初期化の時間が入るので除く
    return {
        "N": H, "dt": dt, "paper": False, "aborted": aborted, "steps": len(real), "real": real, "ref": ref, "err": err,
        "rms": float(np.sqrt(np.mean(err ** 2))), "max": float(err.max()), "r2": r2,
        "r2_mean": float(np.mean(list(r2.values()))) if r2 else float("nan"),
        "pred_err_pos": float(np.mean(pe_pos)), "pred_err_vel": float(np.mean(pe_vel)),
        "solve_mean": float(np.mean(f(solve_ms))), "solve_median": float(np.median(f(solve_ms))), "solve_max": float(np.max(f(solve_ms))),
        "step_mean": float(np.mean(f(step_ms))), "step_median": float(np.median(f(step_ms))), "step_max": float(np.max(f(step_ms))),
        "iters_mean": float(np.mean(iters)),
    }


def main():
    args = build_parser().parse_args()
    res = run(args, verbose=True)
    print(f"\n位置誤差 RMS={res['rms']:.3f} m  最大={res['max']:.3f} m")
    print("追従の R² (軸ごと):", {k: round(v, 5) for k, v in res["r2"].items()}, "  ※参照が一定の軸は除く")
    print(f"モデルの1ステップ予測誤差(実機との差): 位置 平均={res['pred_err_pos']:.4f} m, 速度 平均={res['pred_err_vel']:.4f} m/s")
    print(f"NMPC の反復回数: 平均 {res['iters_mean']:.1f} 回 (上限 {args.maxiter})")
    print(f"最適化時間: 平均 {res['solve_mean']:.2f} ms / 中央値 {res['solve_median']:.2f} ms / 最大 {res['solve_max']:.2f} ms  (N={res['N']})")
    print(f"1ステップあたりの計算時間(参照の作成を含む): 中央値 {res['step_median']:.2f} ms")
    if not args.no_plot:
        err, real, ref, dt = res["err"], res["real"], res["ref"], res["dt"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(ref[:, 0], ref[:, 1], "k--", label="reference"); ax[0].plot(real[:, 0], real[:, 1], label="NN-NMPC")
        ax[0].axis("equal"); ax[0].grid(); ax[0].legend(); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
        ax[1].plot(np.arange(len(err)) * dt, err); ax[1].grid(); ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("position error [m]")
        plt.tight_layout(); plt.savefig(args.png, dpi=120); print(args.png, "を保存")


if __name__ == "__main__":
    main()