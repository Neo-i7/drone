"""
compare_horizon.py : DK-MPC と NN-NMPC を、予測ホライズン N を変えて比べる (論文の図7と同じ形式)
  python compare_horizon.py --dk_model paper_d40_128_64.pt --nn_model nn_d40.pt --horizons 5 10 15 20 25
どちらも、同じ参照 (8の字、高さにも変化)・同じ長さ・同じ指令の変化量の制限で動かす。重み r は、それぞれの方法で別々に指定する。
出力: 表と compare_horizon.png (R²、1ステップあたりの計算時間[対数軸]、RMS)
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_mpc
import run_nmpc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dk_model", required=True)
    ap.add_argument("--nn_model", required=True)
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 15, 20, 25])
    ap.add_argument("--sec", type=float, default=30.0)
    ap.add_argument("--zamp", type=float, default=0.2)
    ap.add_argument("--amp", type=float, default=1.0)
    ap.add_argument("--omega", type=float, default=0.3)
    ap.add_argument("--du_max", type=float, default=0.25)
    ap.add_argument("--r_dk", type=float, default=0.001, help="DK-MPC の入力の重み (潜在空間・正規化)")
    ap.add_argument("--r_nn", type=float, default=0.01, help="NN-NMPC の入力の重み (物理単位)")
    ap.add_argument("--q_pos", type=float, default=10.0)
    ap.add_argument("--q_vel", type=float, default=1.0)
    ap.add_argument("--maxiter", type=int, default=50)
    ap.add_argument("--ctrl_freq", type=int, default=60)
    ap.add_argument("--att_ref", default="zero")
    ap.add_argument("--png", default="compare_horizon.png")
    a = ap.parse_args()

    common = ["--sec", str(a.sec), "--zamp", str(a.zamp), "--amp", str(a.amp), "--omega", str(a.omega),
              "--du_max", str(a.du_max), "--ctrl_freq", str(a.ctrl_freq), "--att_ref", a.att_ref, "--no_plot"]
    rows = []
    for N in a.horizons:
        dk = run_mpc.run(run_mpc.build_parser().parse_args(
            ["--model", a.dk_model, "--horizon", str(N), "--r", str(a.r_dk)] + common), verbose=False)
        nn = run_nmpc.run(run_nmpc.build_parser().parse_args(
            ["--model", a.nn_model, "--horizon", str(N), "--r", str(a.r_nn), "--q_pos", str(a.q_pos), "--q_vel", str(a.q_vel),
             "--maxiter", str(a.maxiter)] + common), verbose=False)
        rows.append((N, dk, nn))
        for name, r in (("DK-MPC", dk), ("NN-NMPC", nn)):
            print(f"N={N:2d} {name:8s} RMS={r['rms']*100:6.2f}cm 最大={r['max']*100:6.2f}cm R²平均={r['r2_mean']:.5f} "
                  f"計算時間(1ステップ,中央値)={r['step_median']:7.2f}ms 最大={r['step_max']:7.2f}ms"
                  + (f" 反復={r['iters_mean']:.0f}" if "iters_mean" in r else "") + ("  ※中断" if r["aborted"] else ""))

    Ns = [r[0] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for k, (name, c, mk) in enumerate([("DK-MPC", "g", "o-"), ("NN-NMPC", "r", "s--")]):
        ys = [r[1 + k] for r in rows]
        ax[0].plot(Ns, [y["r2_mean"] for y in ys], c + mk, label=name)
        ax[1].semilogy(Ns, [y["step_median"] for y in ys], c + mk, label=name)
        ax[2].plot(Ns, [y["rms"] * 100 for y in ys], c + mk, label=name)
    ax[0].set_ylabel("R² (tracking)"); ax[1].set_ylabel("compute time per step, median [ms]"); ax[2].set_ylabel("position RMS error [cm]")
    for x in ax:
        x.set_xlabel("prediction horizon N"); x.grid(alpha=0.3); x.legend()
    plt.tight_layout(); plt.savefig(a.png, dpi=120)
    print(a.png, "を保存")


if __name__ == "__main__":
    main()