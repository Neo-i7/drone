"""
koopman_model.py : Deep Koopman (制御入力つき) のモデル定義。学習コードと MPC コードの両方から import する。

2種類のモデル
  DeepKoopman    : z = [ x ; MLP(x) ]  (x を z の先頭に含める。デコーダなし)     -> train_koopman.py / run_mpc.py
  DeepKoopmanAE  : 論文 (arXiv:2508.13795) の構成。エンコーダMLP -> 潜在 -> デコーダMLP -> train_paper.py
どちらも z_{k+1} = A z_k + B u_k  (A, B は bias なしの線形層)

DeepKoopman の利点:
  * MPC のコストを「元の状態(位置・速度)の誤差」として直接書ける
  * エンコーダ両側に勾配が流れる linear loss の z→0 に潰れる自明解を避けられる
"""
import numpy as np
import torch
import torch.nn as nn


class Scaler:
    """x_n = (x - c) / s.  状態は min-max で [-1,1]、入力は min-max か 0 を動かさない対称スケール。"""

    def __init__(self, center, scale):
        self.c = np.asarray(center, dtype=np.float64)
        s = np.asarray(scale, dtype=np.float64)
        self.s = np.where(s < 1e-8, 1.0, s)          # 定数の次元で 0 除算しない

    @classmethod
    def minmax(cls, data):                            # [lo,hi] -> [-1,1]  (論文の式12)
        lo, hi = data.min(axis=0), data.max(axis=0)
        return cls((hi + lo) / 2.0, (hi - lo) / 2.0)

    @classmethod
    def symmetric(cls, data):                         # u=0 を 0 のままにする (B に bias が無いので重要)
        return cls(np.zeros(data.shape[1]), np.abs(data).max(axis=0))

    def transform(self, x):
        return (x - self.c) / self.s

    def inverse(self, xn):
        return xn * self.s + self.c


class DeepKoopman(nn.Module):
    keeps_state = True                                 # z の先頭 nx 個が状態そのもの (MPC のコストに使える)

    def __init__(self, nx, nu, n_extra=16, hidden=128):
        super().__init__()
        self.nx, self.nu, self.n_extra, self.hidden = nx, nu, n_extra, hidden
        self.nz = nx + n_extra
        self.mlp = nn.Sequential(
            nn.Linear(nx, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_extra),
        )
        self.A = nn.Linear(self.nz, self.nz, bias=False)
        self.B = nn.Linear(nu, self.nz, bias=False)
        with torch.no_grad():                          # 1ステップで状態はほとんど変わらない -> A≈I から出発
            self.A.weight.copy_(torch.eye(self.nz) + 0.01 * torch.randn(self.nz, self.nz))
            self.B.weight.mul_(0.1)

    def encode(self, x):                               # x: (..., nx) -> z: (..., nz)
        return torch.cat([x, self.mlp(x)], dim=-1)

    def decode(self, z):                               # z -> x
        return z[..., :self.nx]

    def step(self, z, u):                              # z_{k+1} = A z_k + B u_k
        return self.A(z) + self.B(u)

    def rollout(self, x0, u_seq):
        """x0: (N,nx), u_seq: (N,H,nu) -> 予測状態 (N,H,nx)  (u_seq[:,j] を与えた後の x_{k+j+1})"""
        z = self.encode(x0)
        out = []
        for j in range(u_seq.shape[1]):
            z = self.step(z, u_seq[:, j])
            out.append(self.decode(z))
        return torch.stack(out, dim=1)


class DeepKoopmanAE(nn.Module):
    """論文の構成: エンコーダ MLP (x -> z) / デコーダ MLP (z -> x) / A, B は bias なし・活性化なしの線形層。
    MLP の層数・幅は論文に記載がないので、自分で決める部分。
      layers=[64, 64]      : 隠れ層 2 つ (従来どおり)   nx -> 64 -> 64 -> latent
      layers=[128, 64, 32] : 隠れ層 3 つ (128 から段階的に小さくする)   nx -> 128 -> 64 -> 32 -> latent
    デコーダは、エンコーダの隠れ層を逆順にしたもの (例: latent -> 32 -> 64 -> 128 -> nx)。"""
    keeps_state = False                                # z は状態そのものを含まない (z_ref = φ(x_ref) が必要)

    def __init__(self, nx, nu, latent=8, hidden=64, layers=None):
        super().__init__()
        layers = [int(w) for w in layers] if layers else [hidden, hidden]
        self.nx, self.nu, self.latent, self.hidden, self.layers = nx, nu, latent, hidden, layers
        self.nz = latent
        self.encoder = self._mlp([nx] + layers + [latent])
        self.decoder = self._mlp([latent] + layers[::-1] + [nx])
        self.A = nn.Linear(latent, latent, bias=False)
        self.B = nn.Linear(nu, latent, bias=False)

    @staticmethod
    def _mlp(dims):
        """dims=[入力, 隠れ1, 隠れ2, ..., 出力]。隠れ層のあとにだけ ReLU を入れる (最後の層は線形)"""
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.ReLU())
        return nn.Sequential(*mods)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def step(self, z, u):
        return self.A(z) + self.B(u)

    def rollout(self, x0, u_seq):
        z = self.encode(x0)
        out = []
        for j in range(u_seq.shape[1]):
            z = self.step(z, u_seq[:, j])
            out.append(self.decode(z))
        return torch.stack(out, dim=1)


def save_checkpoint(path, model, x_scaler, u_scaler, state_idx, dt):
    torch.save({
        "arch": "ae" if isinstance(model, DeepKoopmanAE) else "lift",
        "state_dict": model.state_dict(),
        "nx": model.nx, "nu": model.nu, "hidden": model.hidden,
        "n_extra": getattr(model, "n_extra", 0), "latent": getattr(model, "latent", 0),
        "layers": [int(w) for w in getattr(model, "layers", [])],
        "x_c": x_scaler.c.tolist(), "x_s": x_scaler.s.tolist(),
        "u_c": u_scaler.c.tolist(), "u_s": u_scaler.s.tolist(),
        "state_idx": [int(i) for i in state_idx],
        "dt": float(dt),
    }, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu")
    if ck.get("arch", "lift") == "ae":                 # 古いファイル (arch なし) は DeepKoopman
        model = DeepKoopmanAE(ck["nx"], ck["nu"], ck["latent"], ck["hidden"], ck.get("layers") or None)
    else:
        model = DeepKoopman(ck["nx"], ck["nu"], ck["n_extra"], ck["hidden"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    x_scaler = Scaler(ck["x_c"], ck["x_s"])
    u_scaler = Scaler(ck["u_c"], ck["u_s"])
    return model, x_scaler, u_scaler, ck["state_idx"], ck["dt"]