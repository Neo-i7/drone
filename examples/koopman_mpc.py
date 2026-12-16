"""
koopman_mpc.py : Deep Koopman モデル用の MPC ソルバ (numpy + scipy のみ。torch 不要)

潜在空間のモデルは線形:  z_{k+1} = A z_k + B u_k,  状態の予測 x_k = z_k[:nx]
なので MPC は凸の「箱型制約つき最小二乗」になり、勾配降下(Adam)で近似せず厳密に解ける。

  min_U  Σ_{j=1..H} (x_j - x_ref_j)^T Q (x_j - x_ref_j)      追従誤差 (終端は terminal_scale 倍)
       + Σ_{j=0..H-1} u_j^T R u_j                              入力の大きさ
       + Σ_{j=0..H-1} (u_j - u_{j-1})^T S (u_j - u_{j-1})      入力の変化 (u_{-1} は直前に出した入力)
  s.t.   lb <= u_j <= ub

A, B は固定なので、予測行列 (Phi, Gam) と最小二乗の行列 M は最初に1回だけ作る。
"""
import numpy as np
from scipy.optimize import lsq_linear


class KoopmanMPC:
    def __init__(self, A, B, nx, H, q_diag, r_diag, s_diag, lb, ub, terminal_scale=5.0):
        A = np.asarray(A, dtype=np.float64)
        B = np.asarray(B, dtype=np.float64)
        nz, nu = B.shape
        self.nx, self.nu, self.nz, self.H = nx, nu, nz, H

        # z_j = A^j z0 + Σ_{i<j} A^{j-1-i} B u_i  を  X = Phi z0 + Gam U  の形にする (X は x_1..x_H を縦に積んだもの)
        Apow = [np.eye(nz)]
        for _ in range(H):
            Apow.append(A @ Apow[-1])
        Phi = np.zeros((H * nx, nz))
        Gam = np.zeros((H * nx, H * nu))
        for j in range(1, H + 1):
            rows = slice((j - 1) * nx, j * nx)
            Phi[rows] = Apow[j][:nx]
            for i in range(j):
                Gam[rows, i * nu:(i + 1) * nu] = (Apow[j - 1 - i] @ B)[:nx]
        self.Phi, self.Gam = Phi, Gam

        # 重み (平方根を掛けて最小二乗にする)
        q = np.tile(np.sqrt(np.asarray(q_diag, dtype=np.float64)), H)
        q[-nx:] *= np.sqrt(terminal_scale)
        self.wq = q
        self.wr = np.tile(np.sqrt(np.asarray(r_diag, dtype=np.float64)), H)
        self.ws = np.tile(np.sqrt(np.asarray(s_diag, dtype=np.float64)), H)

        D = np.eye(H * nu)                                  # (D U)_j = u_j - u_{j-1}
        D[nu:, :-nu] -= np.eye((H - 1) * nu)
        self.M = np.vstack([self.wq[:, None] * Gam,
                            self.wr[:, None] * np.eye(H * nu),
                            self.ws[:, None] * D])
        self.lb = np.tile(np.asarray(lb, dtype=np.float64), H)
        self.ub = np.tile(np.asarray(ub, dtype=np.float64), H)

    def solve(self, z0, x_ref, u_prev):
        """z0:(nz,)  x_ref:(H,nx) 正規化済みの参照  u_prev:(nu,) 直前に出した入力 (正規化)
        戻り値: U:(H,nu), 予測状態:(H,nx)"""
        H, nx, nu = self.H, self.nx, self.nu
        e = x_ref.reshape(-1) - self.Phi @ z0               # 参照 - 自由応答
        d0 = np.zeros(H * nu)
        d0[:nu] = u_prev
        b = np.concatenate([self.wq * e, np.zeros(H * nu), self.ws * d0])
        res = lsq_linear(self.M, b, bounds=(self.lb, self.ub), method="bvls")
        U = res.x
        x_pred = (self.Phi @ z0 + self.Gam @ U).reshape(H, nx)
        return U.reshape(H, nu), x_pred


# ----------------------------------------------------------------------------------
# 自己テスト: torch も pybullet も使わず、既知の線形プラントで MPC のロジックだけを確認する
#   プラント(物理単位): p' = p + dt v,  v' = (1-a) v + a u     (u は速度指令)
#   python koopman_mpc.py
# ----------------------------------------------------------------------------------
def _selftest():
    dt, H = 0.1, 20
    nx, nu = 6, 3
    s_x = np.array([3.5, 3.5, 1.0, 0.8, 0.8, 0.5])          # 状態のスケール (c=0)
    s_u = np.array([0.8, 0.8, 0.5])                          # 入力のスケール

    def make_AB(alpha):
        F = np.eye(6); F[0:3, 3:6] = dt * np.eye(3); F[3:6, 3:6] = (1 - alpha) * np.eye(3)
        G = np.zeros((6, 3)); G[3:6] = alpha * np.eye(3)
        return F, G

    def figure8(t, amp=1.0, om=0.3, z=1.0):
        pos = np.array([amp * np.sin(om * t), 0.5 * amp * np.sin(2 * om * t), z])
        vel = np.array([amp * om * np.cos(om * t), amp * om * np.cos(2 * om * t), 0.0])
        return np.concatenate([pos, vel])

    for label, a_model, a_plant in [("モデル=プラント", 0.65, 0.65), ("モデル誤差あり(α 0.65 vs 0.45)", 0.65, 0.45)]:
        Fm, Gm = make_AB(a_model)
        Fp, Gp = make_AB(a_plant)
        A = Fm / s_x[:, None] * s_x[None, :]                 # 正規化座標での A, B
        B = Gm / s_x[:, None] * s_u[None, :]
        q = np.array([10, 10, 10, 1, 1, 1]) * s_x ** 2       # 物理単位の重み -> 正規化単位
        r = 0.01 * s_u ** 2
        s = 0.1 * s_u ** 2
        mpc = KoopmanMPC(A, B, nx, H, q, r, s, -np.ones(nu), np.ones(nu))

        x = np.array([0, 0, 1.0, 0, 0, 0])
        u_prev = np.zeros(nu)
        errs = []
        for k in range(600):
            xr = np.array([figure8((k + j) * dt) for j in range(1, H + 1)]) / s_x
            U, _ = mpc.solve(x / s_x, xr, u_prev)
            u_n = U[0]
            x = Fp @ x + Gp @ (u_n * s_u)
            u_prev = u_n
            errs.append(np.linalg.norm(x[0:3] - figure8((k + 1) * dt)[0:3]))
        errs = np.array(errs)
        print(f"[{label}] 位置誤差 RMS={np.sqrt(np.mean(errs**2)):.4f} m  最大={errs.max():.4f} m (後半300step RMS={np.sqrt(np.mean(errs[300:]**2)):.4f})")

    # 入力制約が効くか: 遠い目標を与えても |u_n| <= 1
    xr = np.tile(np.array([3, 3, 1, 0, 0, 0]) / s_x, (H, 1))
    U, _ = mpc.solve(np.array([0, 0, 1, 0, 0, 0]) / s_x, xr, np.zeros(nu))
    print("制約確認: max|u_n| =", np.abs(U).max(), "(<=1 のはず)")


if __name__ == "__main__":
    _selftest()