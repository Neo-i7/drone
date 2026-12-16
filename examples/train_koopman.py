"""
train_koopman.py : randomm_fixed.py が出力した random_dataset.npz で Deep Koopman を学習する。

元コードからの主な変更点
  1. データ: 「HOLD ステップごとの連続した (x_k, u_k, x_{k+1})」を使い、エピソード内で H ステップ窓を切る
  2. 入力 u は 3次元の速度指令 (u=0 が 0 のままになる対称スケーリング)
  3. 状態 x は STATE_IDX で選んだ次元だけ (RPM・quat・yaw を外す)
  4. モデルは z=[x; MLP(x)] (koopman_model.py)
  5. エピソード単位で train / val / test に分割 (スケーラは train だけで fit)
  6. 評価は「テストエピソードでの開ループ多ステップ予測誤差 [m]」と「何もしない予測(persistence)」との比較
     (元コードの最終評価は最後のミニバッチだけを見ていた)
"""
import argparse
import copy
import numpy as np
import torch 
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from koopman_model import DeepKoopman, Scaler, save_checkpoint

# 損失の重み (論文の λ は recon:linear:stab = 1:50:1。ここでは多ステップ予測誤差を主役にしている)
W_PRED, W_LIN, W_STAB = 1.0, 10.0, 1.0


def make_windows(Xs, Us, H):
    """エピソードごとに H ステップの窓を切る。X:(T+1,nx), U:(T,nu)。エピソード境界はまたがない。"""
    x0, xs, us = [], [], []
    for X, U in zip(Xs, Us):
        for k in range(len(U) - H + 1):
            x0.append(X[k])
            xs.append(X[k + 1:k + H + 1])
            us.append(U[k:k + H])
    return np.array(x0), np.array(xs), np.array(us)


def compute_loss(model, x0, xs, us):
    mse = nn.functional.mse_loss
    H = us.shape[1]
    z = model.encode(x0)

    # (a) 1ステップの潜在線形性:  φ(x_{k+1}) ≈ A φ(x_k) + B u_k
    l_lin = mse(model.step(z, us[:, 0]), model.encode(xs[:, 0]))

    # (b) 多ステップ予測:  z を線形モデルだけで H ステップ進めて、状態を比較
    l_pred = 0.0
    for j in range(H):
        z = model.step(z, us[:, j])
        l_pred = l_pred + mse(model.decode(z), xs[:, j])
    l_pred = l_pred / H

    # (c) 安定性:  スペクトル半径 > 1 にペナルティ
    rho = torch.linalg.eigvals(model.A.weight).abs().max()
    l_stab = torch.relu(rho - 1.0) ** 2

    loss = W_PRED * l_pred + W_LIN * l_lin + W_STAB * l_stab
    return loss, {"pred": l_pred.item(), "lin": l_lin.item(), "stab": l_stab.item(), "rho": rho.item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--out", default="deep_koopman.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=10)      # 学習時の多ステップ長 (10 x 0.1s = 1s)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_extra", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=128)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    # ---------- データ ----------
    d = np.load(args.data)
    n_ep, dt, idx = int(d["n_episodes"]), float(d["dt"]), d["state_idx"]
    Xs = [d[f"X_{e}"][:, idx] for e in range(n_ep)]        # 選んだ状態だけ (先頭6次元が pos, vel の想定)
    Us = [d[f"U_{e}"] for e in range(n_ep)]
    nx, nu = Xs[0].shape[1], Us[0].shape[1]
    print(f"episodes={n_ep}  dt={dt}s  nx={nx}  nu={nu}")
    if "ctrl_freq" in d:
        print(f"収集時の設定: ctrl_freq={int(d['ctrl_freq'])}Hz hold={int(d['hold'])}  -> run_mpc.py は --ctrl_freq {int(d['ctrl_freq'])} で実行してください")

    n_val = n_test = max(1, n_ep // 5)
    n_train = n_ep - n_val - n_test
    assert n_train >= 1, "エピソード数が少なすぎます (3以上必要)"
    tr = list(range(0, n_train))
    va = list(range(n_train, n_train + n_val))
    te = list(range(n_train + n_val, n_ep))
    print("train/val/test episodes:", tr, va, te)

    x_scaler = Scaler.minmax(np.concatenate([Xs[e] for e in tr]))        # train だけで fit
    u_scaler = Scaler.symmetric(np.concatenate([Us[e] for e in tr]))
    rng = x_scaler.s * 2
    for i, r in enumerate(rng):
        if r < 1e-3:
            print(f"  [警告] 状態の次元 {i} は変化がほぼ無い (range={r:.2e})。外した方がよいです")
    Xn = [x_scaler.transform(X) for X in Xs]
    Un = [u_scaler.transform(U) for U in Us]

    def win(eps, H):
        x0, xs, us = make_windows([Xn[e] for e in eps], [Un[e] for e in eps], H)
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        return f(x0), f(xs), f(us)

    H = args.horizon
    train_t, val_t = win(tr, H), win(va, H)
    loader = DataLoader(TensorDataset(*train_t), batch_size=args.batch, shuffle=True)
    print("train windows:", len(train_t[0]), " val windows:", len(val_t[0]))

    # ---------- 学習 ----------
    model = DeepKoopman(nx, nu, args.n_extra, args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_val, best_state = float("inf"), None

    for epoch in range(args.epochs):
        model.train()
        for x0, xs, us in loader:
            opt.zero_grad()
            loss, _ = compute_loss(model, x0, xs, us)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            _, vp = compute_loss(model, *val_t)
        if vp["pred"] < best_val:
            best_val, best_state = vp["pred"], copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}  val: pred={vp['pred']:.5f} lin={vp['lin']:.5f} rho={vp['rho']:.4f}")

    model.load_state_dict(best_state)
    model.eval()

    # ---------- テストエピソードでの開ループ多ステップ評価 ----------
    He = 30                                                  # 30 x dt = 3 秒先まで
    x0, xs, us = win(te, He)
    with torch.no_grad():
        pred = model.rollout(x0, us).numpy()
    pred_r = x_scaler.inverse(pred)
    true_r = x_scaler.inverse(xs.numpy())
    base_r = np.repeat(x_scaler.inverse(x0.numpy())[:, None, :], He, axis=1)   # 「動かない」予測

    def err(a, b, sl):
        return np.linalg.norm(a[..., sl] - b[..., sl], axis=-1).mean(axis=0)

    pe_m, pe_b = err(pred_r, true_r, slice(0, 3)), err(base_r, true_r, slice(0, 3))
    ve_m, ve_b = err(pred_r, true_r, slice(3, 6)), err(base_r, true_r, slice(3, 6))
    print("\n[テスト] 開ループ予測誤差 (真の入力列を与えて予測)")
    print("  step  時間[s]   位置誤差[m] model / 何もしない   速度誤差[m/s] model / 何もしない")
    for s in [1, 3, 5, 10, 20, 30]:
        print(f"  {s:4d}  {s*dt:6.2f}   {pe_m[s-1]:8.4f} / {pe_b[s-1]:8.4f}     {ve_m[s-1]:8.4f} / {ve_b[s-1]:8.4f}")
    print("  -> model が「何もしない」予測より十分小さくなければ、B(入力の効き)が学べていません")

    A = model.A.weight.detach().numpy()
    B = model.B.weight.detach().numpy()
    ev = np.abs(np.linalg.eigvals(A))
    print("\nA の固有値の絶対値 上位5:", np.sort(ev)[::-1][:5])
    print("|A| max =", np.abs(A).max(), "  |B| max =", np.abs(B).max())

    # 1つのテスト窓をプロット
    fig, axs = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    t = np.arange(1, He + 1) * dt
    for i, name in enumerate(["x", "y", "z"]):
        axs[i].plot(t, true_r[0, :, i], "k--", label="true")
        axs[i].plot(t, pred_r[0, :, i], label="Koopman")
        axs[i].plot(t, base_r[0, :, i], ":", label="no change")
        axs[i].set_ylabel(name + " [m]")
    axs[0].legend()
    axs[-1].set_xlabel("time [s]")
    plt.tight_layout()
    plt.savefig("rollout_check.png", dpi=120)
    print("rollout_check.png を保存")

    save_checkpoint(args.out, model, x_scaler, u_scaler, idx, dt)
    print("保存:", args.out)


if __name__ == "__main__":
    main()