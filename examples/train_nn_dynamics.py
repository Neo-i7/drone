"""
train_nn_dynamics.py : 非線形 MPC (NN-NMPC) の比較相手になる、ニューラルネットのダイナミクスモデルの学習

  x_{k+1} = x_k + MLP([x_k; u_k])   (正規化座標。tanh の全結合 MLP、残差の形)

Koopman モデルと条件をそろえる: 同じデータ・同じ分割・同じ正規化・同じ状態の選び方。
損失は、H ステップ先までの開ループ予測の二乗誤差 (全状態の平均)。評価は train_paper.py と同じ形式で表示する。
  python train_nn_dynamics.py --data dataset40.npz --out nn_d40.pt
"""
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from koopman_model import Scaler
from train_paper import make_windows, r2_score, OBS_NAMES


class ResMLP(nn.Module):
    def __init__(self, nx, nu, layers):
        super().__init__()
        self.nx, self.nu, self.layers = nx, nu, list(layers)
        dims = [nx + nu] + self.layers + [nx]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.Tanh())
        self.net = nn.Sequential(*mods)

    def step(self, x, u):
        return x + self.net(torch.cat([x, u], dim=-1))

    def rollout(self, x0, u_seq):
        x, out = x0, []
        for j in range(u_seq.shape[1]):
            x = self.step(x, u_seq[:, j])
            out.append(x)
        return torch.stack(out, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--out", default="nn_dynamics.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--layers", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--u_scale", choices=["minmax", "symmetric"], default="minmax")
    ap.add_argument("--He", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--state_idx", type=int, nargs="+", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    f32 = lambda a: torch.tensor(a, dtype=torch.float32)

    d = np.load(args.data)
    n_ep, dt = int(d["n_episodes"]), float(d["dt"])
    idx = np.array(args.state_idx) if args.state_idx else d["state_idx"]
    assert list(idx[:6]) == [0, 1, 2, 10, 11, 12], "状態の先頭6つは 0 1 2 10 11 12 (位置と速度) にしてください"
    Xs = [d[f"X_{e}"][:, idx] for e in range(n_ep)]
    Us = [d[f"U_{e}"] for e in range(n_ep)]
    nx, nu = Xs[0].shape[1], Us[0].shape[1]
    names = [OBS_NAMES.get(int(i), f"obs{int(i)}") for i in idx]
    n_val = n_test = max(1, n_ep // 5)
    n_train = n_ep - n_val - n_test
    tr, va, te = list(range(n_train)), list(range(n_train, n_train + n_val)), list(range(n_train + n_val, n_ep))
    print(f"episodes={n_ep} dt={dt}s nx={nx} {names} nu={nu}  train/val/test={len(tr)}/{len(va)}/{len(te)}")

    x_scaler = Scaler.minmax(np.concatenate([Xs[e] for e in tr]))
    u_data = np.concatenate([Us[e] for e in tr])
    u_scaler = Scaler.minmax(u_data) if args.u_scale == "minmax" else Scaler.symmetric(u_data)
    Xn = [x_scaler.transform(X) for X in Xs]
    Un = [u_scaler.transform(U) for U in Us]

    def win(eps, H):
        x0, xs, us = make_windows([Xn[e] for e in eps], [Un[e] for e in eps], H)
        return f32(x0), f32(xs), f32(us)

    train_t, val_t = win(tr, args.horizon), win(va, args.horizon)
    loader = DataLoader(TensorDataset(*train_t), batch_size=args.batch, shuffle=True)
    model = ResMLP(nx, nu, args.layers)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NN ダイナミクス: {nx + nu} -> " + " -> ".join(str(w) for w in args.layers) + f" -> {nx}  (tanh, 残差)  パラメータ数: {n_params}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    mse = nn.functional.mse_loss
    best_val, best_state = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        for x0, xs, us in loader:
            opt.zero_grad()
            loss = mse(model.rollout(x0, us), xs)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = mse(model.rollout(val_t[0], val_t[2]), val_t[1]).item()
        if vl < best_val:
            best_val, best_state = vl, copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:3d}  val 多ステップ予測誤差={vl:.6f}")
    model.load_state_dict(best_state)
    model.eval()

    # ---- テスト評価 (train_paper.py と同じ形式) ----
    pairs = lambda eps: (np.concatenate([Xn[e][:-1] for e in eps]), np.concatenate([Un[e] for e in eps]),
                         np.concatenate([Xn[e][1:] for e in eps]))
    tx, tu, txn = pairs(te)
    with torch.no_grad():
        p1 = model.step(f32(tx), f32(tu)).numpy()
    r2_1 = r2_score(x_scaler.inverse(p1), x_scaler.inverse(txn))
    He = args.He
    x0, xs_w, us_w = make_windows([Xn[e] for e in te], [Un[e] for e in te], He)
    with torch.no_grad():
        pm = model.rollout(f32(x0), f32(us_w)).numpy()
    pm_r, true_r = x_scaler.inverse(pm), x_scaler.inverse(xs_w)
    base_r = np.repeat(x_scaler.inverse(x0)[:, None, :], He, axis=1)
    r2_m = r2_score(pm_r.reshape(-1, nx), true_r.reshape(-1, nx))
    print(f"\n[テスト] R²   1ステップ / {He}ステップ開ループ({He*dt:.1f}s)")
    for i, nm in enumerate(names):
        print(f"  {nm:6s}  {r2_1[i]:8.4f} / {r2_m[i]:8.4f}")
    e = lambda a, b: np.linalg.norm(a[..., 0:3] - b[..., 0:3], axis=-1).mean(axis=0)
    em, eb = e(pm_r, true_r), e(base_r, true_r)
    print("\n[テスト] 位置誤差[m]   model / 何もしない予測")
    for s in [1, 5, 10, 20, He]:
        if s <= He:
            print(f"  step {s:3d} ({s*dt:4.1f}s)  {em[s-1]:.4f} / {eb[s-1]:.4f}")

    Ws = [m.weight.detach().numpy().tolist() for m in model.net if isinstance(m, nn.Linear)]
    bs = [m.bias.detach().numpy().tolist() for m in model.net if isinstance(m, nn.Linear)]
    torch.save({"arch": "nn", "Ws": Ws, "bs": bs, "layers": list(args.layers), "nx": nx, "nu": nu,
                "x_c": x_scaler.c.tolist(), "x_s": x_scaler.s.tolist(), "u_c": u_scaler.c.tolist(), "u_s": u_scaler.s.tolist(),
                "state_idx": [int(i) for i in idx], "dt": float(dt)}, args.out)
    print("保存:", args.out)


if __name__ == "__main__":
    main()