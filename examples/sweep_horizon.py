"""
sweep_horizon.py : 論文の図7に相当する実験 (予測ホライズン N を変えて、追従精度と MPC の計算時間を比べる)

  python sweep_horizon.py --model paper_132_e300.pt
  python sweep_horizon.py --model paper_132_e300.pt --horizons 5 10 15 20 25 --sec 30 --zamp 0.2

注意
  * 論文は 非線形MPC と比べているが、ここでは DK-MPC だけ (比較相手は未実装)
  * R² は「参照軌道に対する、実際の軌跡の決定係数」(x,y,z の平均)。論文は定義を書いていないので私たちの定義。
    z を一定にすると z の R² は定義できないので、--zamp で高さも振ると x,y,z の3軸で評価できる
  * 計算時間は MPC の最適化(solve)だけを計測 (エンコーダの計算は含まない)。ハードウェアが違うので論文の値とは直接比べられない
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_mpc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="paper_model.pt")
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 15, 20, 25])
    ap.add_argument("--sec", type=float, default=30.0, help="1回あたりのシミュレーション時間 [s]")
    ap.add_argument("--zamp", type=float, default=0.2, help="高さの振幅 [m] (0 なら z の R² は出ない)")
    ap.add_argument("--amp", type=float, default=run_mpc.DEFAULT_AMP)
    ap.add_argument("--omega", type=float, default=run_mpc.DEFAULT_OMEGA)
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--r", type=float, default=0.01)
    ap.add_argument("--ctrl_freq", type=int, default=60)
    ap.add_argument("--att_ref", choices=["zero", "current"], default="zero")
    ap.add_argument("--cost", choices=["auto", "state", "latent"], default="auto")
    ap.add_argument("--du_max", type=float, default=0.0)
    ap.add_argument("--png", default="horizon_sweep.png")
    a = ap.parse_args()

    rows = []
    for N in a.horizons:
        args = run_mpc.build_parser().parse_args([
            "--model", a.model, "--horizon", str(N), "--sec", str(a.sec), "--zamp", str(a.zamp),
            "--amp", str(a.amp), "--omega", str(a.omega), "--q", str(a.q), "--r", str(a.r),
            "--ctrl_freq", str(a.ctrl_freq), "--att_ref", a.att_ref, "--cost", a.cost, "--du_max", str(a.du_max), "--no_plot"])
        res = run_mpc.run(args, verbose=False)
        rows.append(res)
        print(f"N={N:2d}  RMS={res['rms']*100:6.2f} cm  最大={res['max']*100:6.2f} cm  R²平均={res['r2_mean']:.5f}  "
              f"計算時間 平均={res['solve_mean']:5.2f} ms 中央値={res['solve_median']:5.2f} ms 最大={res['solve_max']:5.2f} ms"
              + ("   ※途中で不安定になり中断" if res["aborted"] else ""))

    print("\n軸ごとの R²:")
    for res in rows:
        print(f"  N={res['N']:2d}  " + "  ".join(f"{k}={v:.5f}" for k, v in res["r2"].items()))

    Ns = [r["N"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(Ns, [r["r2_mean"] for r in rows], "go-", label="R² (tracking)")
    ax[0].set_xlabel("prediction horizon N"); ax[0].set_ylabel("R² score"); ax[0].grid(alpha=0.3)
    ax2 = ax[0].twinx()
    ax2.plot(Ns, [r["solve_mean"] for r in rows], "rs--", label="solve time [ms]")
    ax2.set_ylabel("computation time per step [ms]")
    h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="center right")
    ax[1].plot(Ns, [r["rms"] * 100 for r in rows], "bo-")
    ax[1].set_xlabel("prediction horizon N"); ax[1].set_ylabel("position RMS error [cm]"); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(a.png, dpi=120)
    print(a.png, "を保存")


if __name__ == "__main__":
    main()