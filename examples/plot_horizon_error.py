"""
plot_horizon_error.py : 予測の誤差が、何ステップ先まで進めるとどう増えるかを、目で確認する

  python plot_horizon_error.py --model paper_132_e300.pt

出力: horizon_error.png
  左 : 位置誤差 [m] を、予測ステップ数 (1〜30) ごとに表示。
       model (青) と「何もしない予測」(灰) を比べる。帯は 10〜90 パーセンタイル (誤差のばらつき)
  右 : テストエピソードの最初の 15 秒の x。実測 (黒破線)、1ステップ予測 (細い青線)、
       30ステップの開ループ予測 (太い色線、3秒ごとに実測で初期化し直した区間ごとに色分け)
       -> 区間のつなぎ目と、区間の中で誤差が増える様子が見える

読み方
  * 「30ステップ開ループ」は 1ステップ予測を30回つなげたもの。実測の状態から始めて、そのあとは実際に出した指令だけを与える
  * 左の図の誤差は、ステップ数とともに増える。増え方が緩やかなら、長い予測でも誤差が積み上がりにくい
"""
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from koopman_model import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--model", default="paper_model.pt")
    ap.add_argument("--He", type=int, default=30, help="開ループ予測の長さ (ステップ)")
    ap.add_argument("--zoom_sec", type=float, default=15.0, help="右の図で拡大する時間 [s]")
    args = ap.parse_args()
    f32 = lambda a: torch.tensor(a, dtype=torch.float32)

    model, xs, us, idx, dt = load_checkpoint(args.model)
    d = np.load(args.data)
    n_ep = int(d["n_episodes"])
    n_test = max(1, n_ep // 5)                                  # train_paper.py と同じ分割 (最後の n_test 本が test)
    te = list(range(n_ep - n_test, n_ep))
    He = args.He
    print(f"test episodes: {te}  dt={dt}s  He={He}")

    err_m, err_b = [], []                                       # (窓の数, He) の位置誤差
    for e in te:
        X = d[f"X_{e}"][:, idx]                                 # 物理単位の状態 (T+1, nx)
        U = d[f"U_{e}"]
        T = len(U)
        Xn, Un = xs.transform(X), us.transform(U)
        n_win = T - He + 1
        x0 = Xn[:n_win]
        uw = np.array([Un[k:k + He] for k in range(n_win)])
        true = np.array([X[k + 1:k + He + 1] for k in range(n_win)])      # (n_win, He, nx)
        with torch.no_grad():
            pred = xs.inverse(model.rollout(f32(x0), f32(uw)).numpy())
        err_m.append(np.linalg.norm(pred[..., 0:3] - true[..., 0:3], axis=-1))
        err_b.append(np.linalg.norm(X[:n_win, None, 0:3] - true[..., 0:3], axis=-1))   # 「何もしない」= 今の位置のまま
    err_m, err_b = np.concatenate(err_m), np.concatenate(err_b)

    steps = np.arange(1, He + 1)
    print("\n位置誤差 [m]  (全テスト窓の平均)   model / 何もしない")
    for s in [1, 5, 10, 20, He]:
        if s <= He:
            print(f"  {s:3d} ステップ先 ({s*dt:4.1f}s)   {err_m[:, s-1].mean():.4f} / {err_b[:, s-1].mean():.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(steps * dt, err_m.mean(0), "b-o", ms=3, label="model (mean)")
    ax[0].fill_between(steps * dt, np.percentile(err_m, 10, axis=0), np.percentile(err_m, 90, axis=0),
                       color="b", alpha=0.2, label="model 10-90%")
    ax[0].plot(steps * dt, err_b.mean(0), "k--", label="no change (mean)")
    ax[0].set_xlabel("prediction horizon [s]"); ax[0].set_ylabel("position error [m]")
    ax[0].set_title("error vs horizon (test episodes)"); ax[0].grid(alpha=0.3); ax[0].legend()

    # 右: 最初のテストエピソードの最初の zoom_sec 秒
    X = d[f"X_{te[0]}"][:, idx]
    U = d[f"U_{te[0]}"]
    Xn, Un = xs.transform(X), us.transform(U)
    n_zoom = min(int(args.zoom_sec / dt), len(U) - He + 1)
    with torch.no_grad():
        p1 = xs.inverse(model.decode(model.step(model.encode(f32(Xn[:-1])), f32(Un))).numpy())     # 1ステップ予測
        ks = list(range(0, n_zoom, He))
        seg = xs.inverse(model.rollout(f32(Xn[ks]), f32(np.array([Un[k:k + He] for k in ks]))).numpy())
    t_all = (np.arange(len(U)) + 1) * dt
    m = t_all <= args.zoom_sec + He * dt
    ax[1].plot(t_all[m], X[1:, 0][m], "k--", lw=1.5, label="true")
    ax[1].plot(t_all[m], p1[:, 0][m], "b-", lw=0.8, label="1-step")
    for j, k in enumerate(ks):
        tt = (np.arange(k + 1, k + He + 1)) * dt
        ax[1].plot(tt, seg[j, :, 0], lw=2.5, alpha=0.8, label=f"{He}-step from t={k*dt:.0f}s")
        ax[1].axvline(k * dt, color="gray", lw=0.5, ls=":")
    ax[1].set_xlim(0, args.zoom_sec)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("x [m]"); ax[1].set_title("x: true / 1-step / 30-step segments")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig("horizon_error.png", dpi=120)
    print("\nhorizon_error.png を保存")


if __name__ == "__main__":
    main()