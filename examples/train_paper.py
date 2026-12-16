"""
train_paper.py : 論文 (El-Hussieny, arXiv:2508.13795) の学習設定に合わせた Deep Koopman の学習

論文どおりの部分
  * エンコーダMLP -> 潜在 8次元 -> デコーダMLP。A, B は bias なし・活性化なしの線形層 (koopman_model.DeepKoopmanAE)
  * 損失 L = λ1 L_recon + λ2 L_linear + λ3 L_stability + λ4 ||W||^2   (式7〜10)
      L_recon  = ||x_k - φ^-1(φ(x_k))||^2
      L_linear = ||φ(x_{k+1}) - (Aφ(x_k) + B u_k)||^2        (1ステップのみ。多ステップ損失は使わない)
      L_stab   = (max(0, ρ(A) - 1))^2
  * 表1: lr=1e-4, batch=32, epochs=50, 潜在=8, Adam, λ1,λ2,λ3 = 1,50,1, λ4 = 1e-4
  * 全特徴量を min-max で [-1,1] に正規化 (式12) / train, val, test に分割
自分で決めた部分 (論文に記載なし)
  * MLP の層数と幅 (hidden=64 の2隠れ層)、ReLU、λ4 を「全重み行列の二乗和」として実装
  * 分割はエピソード単位 / 検証損失が最小のモデルを採用
出力: deep_koopman 互換のチェックポイント (paper_model.pt), loss_curves.png (図3相当), prediction_check.png (図4相当)
"""
import argparse
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from koopman_model import DeepKoopmanAE, Scaler, save_checkpoint

OBS_NAMES = {0: "x", 1: "y", 2: "z", 3: "qx", 4: "qy", 5: "qz", 6: "qw", 7: "roll", 8: "pitch", 9: "yaw",
             10: "vx", 11: "vy", 12: "vz", 13: "wx", 14: "wy", 15: "wz"}


def make_windows(Xs, Us, H):
    """エピソードごとに H ステップの窓を切る。X:(T+1,nx), U:(T,nu)。エピソード境界はまたがない。"""
    x0, xs, us = [], [], []
    for X, U in zip(Xs, Us):
        for k in range(len(U) - H + 1):
            x0.append(X[k])
            xs.append(X[k + 1:k + H + 1])
            us.append(U[k:k + H])
    return np.array(x0), np.array(xs), np.array(us)


def r2_score(pred, true):
    """次元ごとの決定係数 R^2 (pred, true: (N, nx))"""
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - true.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def paper_loss(model, x, u, xn, lam, l4):
    z = model.encode(x)
    l_recon = F.mse_loss(model.decode(z), x)                         # 式(7)
    l_lin = F.mse_loss(model.step(z, u), model.encode(xn))           # 式(8)
    rho = torch.linalg.eigvals(model.A.weight).abs().max()
    l_stab = torch.relu(rho - 1.0) ** 2                              # 式(9)
    l_reg = sum((p ** 2).sum() for _, p in model.named_parameters() if p.ndim > 1)
    total = lam[0] * l_recon + lam[1] * l_lin + lam[2] * l_stab + l4 * l_reg   # 式(10)
    return total, l_recon, l_lin, l_stab, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--out", default="paper_model.pt")
    ap.add_argument("--epochs", type=int, default=50)          # 論文 表1
    ap.add_argument("--batch", type=int, default=32)           # 論文 表1
    ap.add_argument("--lr", type=float, default=1e-4)          # 論文 表1
    ap.add_argument("--latent", type=int, default=8)           # 論文 表1
    ap.add_argument("--hidden", type=int, default=64)          # 論文に記載なし
    ap.add_argument("--layers", type=int, nargs="+", default=None,
                    help="エンコーダの隠れ層の幅 (例: 128 64 32)。デコーダは逆順。指定しなければ --hidden を2つ並べる")
    ap.add_argument("--lam", type=float, nargs=3, default=[1.0, 50.0, 1.0])   # 論文 表1: λ1, λ2, λ3
    ap.add_argument("--l4", type=float, default=1e-4)          # 論文 表1: λ4
    ap.add_argument("--u_scale", choices=["minmax", "symmetric"], default="minmax",
                    help="minmax=論文どおり。symmetric は u=0 を 0 のままにする (自分の工夫)")
    ap.add_argument("--He", type=int, default=30)              # 評価の開ループ長
    ap.add_argument("--state_idx", type=int, nargs="+", default=None,
                    help="観測 obs(20次元)から状態に使う列の番号。先頭は位置 0 1 2、次に速度 10 11 12 にすること。"
                         "指定しなければ、データに保存された選び方 (位置・速度・roll・pitch・角速度)。"
                         "例: 0 1 2 10 11 12 (位置と速度だけ) / 0 1 2 10 11 12 3 4 5 6 13 14 15 (クォータニオンと角速度を加える)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    f32 = lambda a: torch.tensor(a, dtype=torch.float32)

    # ---------- データ ----------
    d = np.load(args.data)
    n_ep, dt = int(d["n_episodes"]), float(d["dt"])
    idx = np.array(args.state_idx) if args.state_idx else d["state_idx"]
    assert list(idx[:6]) == [0, 1, 2, 10, 11, 12], "--state_idx の先頭6つは 0 1 2 10 11 12 (位置と速度) にしてください"
    Xs = [d[f"X_{e}"][:, idx] for e in range(n_ep)]
    Us = [d[f"U_{e}"] for e in range(n_ep)]
    nx, nu = Xs[0].shape[1], Us[0].shape[1]
    names = [OBS_NAMES.get(int(i), f"obs{int(i)}") for i in idx]
    print(f"episodes={n_ep}  dt={dt}s  nx={nx} {names}  nu={nu}")

    n_val = n_test = max(1, n_ep // 5)
    n_train = n_ep - n_val - n_test
    assert n_train >= 1, "エピソード数が少なすぎます (3以上必要)"
    tr = list(range(0, n_train))
    va = list(range(n_train, n_train + n_val))
    te = list(range(n_train + n_val, n_ep))
    print("train/val/test episodes:", tr, va, te)

    x_scaler = Scaler.minmax(np.concatenate([Xs[e] for e in tr]))             # 式(12)  train だけで fit
    u_data = np.concatenate([Us[e] for e in tr])
    u_scaler = Scaler.minmax(u_data) if args.u_scale == "minmax" else Scaler.symmetric(u_data)
    Xn = [x_scaler.transform(X) for X in Xs]
    Un = [u_scaler.transform(U) for U in Us]

    def pairs(eps):                                                           # (x_k, u_k, x_{k+1}) の1ステップ組
        return (np.concatenate([Xn[e][:-1] for e in eps]),
                np.concatenate([Un[e] for e in eps]),
                np.concatenate([Xn[e][1:] for e in eps]))

    tr_x, tr_u, tr_xn = map(f32, pairs(tr))
    va_x, va_u, va_xn = map(f32, pairs(va))
    loader = DataLoader(TensorDataset(tr_x, tr_u, tr_xn), batch_size=args.batch, shuffle=True)
    n_iter = args.epochs * ((len(tr_x) + args.batch - 1) // args.batch)
    print(f"学習データ {len(tr_x)} 組 / 検証 {len(va_x)} 組  -> 更新回数 {n_iter} 回")
    if n_iter < 20000:
        print("  [注意] 更新回数が少なく、学習不足になりやすいです "
              "(位置などは学習の後半でようやく表現されることがあります。--epochs を増やすか、データを増やす)")

    # ---------- 学習 ----------
    model = DeepKoopmanAE(nx, nu, args.latent, args.hidden, args.layers)
    if args.layers and list(model.layers) != list(args.layers):      # 指定した構成が使われていることを確認
        raise SystemExit(f"--layers {args.layers} が反映されていません (実際: {model.layers})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"エンコーダ: {nx} -> " + " -> ".join(str(w) for w in model.layers) + f" -> {args.latent}   "
          f"デコーダ: {args.latent} -> " + " -> ".join(str(w) for w in model.layers[::-1]) + f" -> {nx}   パラメータ数: {n_params}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    keys = ["recon", "lin", "stab", "total"]
    hist = {"train": {k: [] for k in keys}, "val": {k: [] for k in keys}}
    best_val, best_state = float("inf"), None

    for epoch in range(args.epochs):
        model.train()
        acc, n = np.zeros(4), 0
        for x, u, xn in loader:
            opt.zero_grad()
            total, lr_, ll, ls, rho = paper_loss(model, x, u, xn, args.lam, args.l4)
            total.backward()
            opt.step()
            acc += np.array([lr_.item(), ll.item(), ls.item(), total.item()]) * len(x)
            n += len(x)
        for k, v in zip(keys, acc / n):
            hist["train"][k].append(v)

        model.eval()
        with torch.no_grad():
            total, lr_, ll, ls, rho = paper_loss(model, va_x, va_u, va_xn, args.lam, args.l4)
        for k, v in zip(keys, [lr_.item(), ll.item(), ls.item(), total.item()]):
            hist["val"][k].append(v)
        if total.item() < best_val:
            best_val, best_state = total.item(), copy.deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}  train total={hist['train']['total'][-1]:.5f}  "
                  f"val: recon={lr_.item():.5f} lin={ll.item():.5f} stab={ls.item():.2e} rho={rho.item():.4f} total={total.item():.5f}")

    model.load_state_dict(best_state)
    model.eval()

    # ---------- 損失曲線 (論文 図3 相当) ----------
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.5))
    for ax, k in zip(axs, keys):
        ax.semilogy(np.maximum(hist["train"][k], 1e-12), label="train")
        ax.semilogy(np.maximum(hist["val"][k], 1e-12), label="val")
        ax.set_title(k); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    axs[0].legend()
    plt.tight_layout(); plt.savefig("loss_curves.png", dpi=120)

    # ---------- テスト評価 ----------
    te_x, te_u, te_xn = pairs(te)
    with torch.no_grad():
        p1 = model.decode(model.step(model.encode(f32(te_x)), f32(te_u))).numpy()
    r2_1 = r2_score(x_scaler.inverse(p1), x_scaler.inverse(te_xn))

    He = args.He
    x0, xs_w, us_w = make_windows([Xn[e] for e in te], [Un[e] for e in te], He)
    with torch.no_grad():
        pm = model.rollout(f32(x0), f32(us_w)).numpy()
    pm_r, true_r = x_scaler.inverse(pm), x_scaler.inverse(xs_w)
    base_r = np.repeat(x_scaler.inverse(x0)[:, None, :], He, axis=1)
    r2_m = r2_score(pm_r.reshape(-1, nx), true_r.reshape(-1, nx))

    print(f"\n[テスト] R² (1.0 が完全一致)   1ステップ / {He}ステップ開ループ({He*dt:.1f}s)")
    for i, nm in enumerate(names):
        print(f"  {nm:6s}  {r2_1[i]:8.4f} / {r2_m[i]:8.4f}")

    pos = [names.index(n) for n in ("x", "y", "z") if n in names]
    if len(pos) == 3:
        def e(a, b): return np.linalg.norm(a[..., pos] - b[..., pos], axis=-1).mean(axis=0)
        em, eb = e(pm_r, true_r), e(base_r, true_r)
        print("\n[テスト] 位置誤差[m]   model / 何もしない予測")
        for s in [1, 5, 10, 20, He]:
            if s <= He:
                print(f"  step {s:3d} ({s*dt:4.1f}s)  {em[s-1]:.4f} / {eb[s-1]:.4f}")

    A = model.A.weight.detach().numpy()
    print("\nA の固有値の絶対値 上位3:", np.sort(np.abs(np.linalg.eigvals(A)))[::-1][:3],
          "  |B| max =", np.abs(model.B.weight.detach().numpy()).max())

    # ---------- 予測 vs 実測 (論文 図4 相当: テストエピソード 0 番目) ----------
    show = [names.index(n) for n in ("x", "y", "z") if n in names]
    e0 = te[0]
    X0, U0 = Xn[e0], Un[e0]
    T = len(U0)
    with torch.no_grad():
        p1e = model.decode(model.step(model.encode(f32(X0[:-1])), f32(U0))).numpy()
        pr = np.full((T, nx), np.nan)
        for k0 in range(0, T - He + 1, He):                      # He ステップごとに初期化し直した開ループ予測
            r = model.rollout(f32(X0[k0:k0 + 1]), f32(U0[k0:k0 + He][None])).numpy()[0]
            pr[k0:k0 + He] = x_scaler.inverse(r)
    p1e, true_e = x_scaler.inverse(p1e), x_scaler.inverse(X0)[1:]
    tt = (np.arange(T) + 1) * dt
    fig, axs = plt.subplots(len(show), 2, figsize=(13, 2.4 * len(show)), sharex=True, squeeze=False)
    for r_, i in enumerate(show):
        for c_, (pred, ttl) in enumerate([(p1e, "1-step"), (pr, f"{He}-step open loop")]):
            axs[r_, c_].plot(tt, true_e[:, i], "b--", label="true")
            axs[r_, c_].plot(tt, pred[:, i], "orange", label="predicted")
            axs[r_, c_].set_ylabel(names[i])
            if r_ == 0:
                axs[r_, c_].set_title(ttl)
    axs[0, 0].legend(); axs[-1, 0].set_xlabel("time [s]"); axs[-1, 1].set_xlabel("time [s]")
    plt.tight_layout(); plt.savefig("prediction_check.png", dpi=120)
    print("loss_curves.png / prediction_check.png を保存")

    save_checkpoint(args.out, model, x_scaler, u_scaler, idx, dt)
    print("保存:", args.out)


if __name__ == "__main__":
    main()