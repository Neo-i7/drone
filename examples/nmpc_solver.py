"""
nmpc_solver.py : 学習した非線形ダイナミクス (tanh の MLP) を使う非線形 MPC のソルバ (numpy + scipy のみ。torch 不要)

モデル (正規化座標):  x_{k+1} = x_k + MLP([x_k; u_k])
最適化問題:   min_U  Σ_{j=1..H} (x_j - xref_j)^T Q (x_j - xref_j) + Σ u_j^T R u_j + Σ (u_j - u_{j-1})^T S (u_j - u_{j-1})
              s.t.  x_{j+1} = model(x_j, u_j),   lb <= u_j <= ub
解き方: 予測を H ステップ前向きに計算し (シューティング法)、随伴法 (時間方向の逆伝播) で U に関する勾配を厳密に求め、
        scipy の L-BFGS-B (箱型制約つき) で最適化する。前回の解を 1 ステップずらして初期値に使う (ウォームスタート)。
        DK-MPC (凸の最小二乗を1回で厳密に解く) と違い、反復計算になる。反復回数の上限が maxiter。
"""
import numpy as np
from scipy.optimize import minimize


class NNDynamics:
    """x_{k+1} = x_k + MLP([x_k; u_k])。tanh の全結合 MLP。順伝播と、入力に関する勾配の計算を numpy で行う。"""

    def __init__(self, Ws, bs):
        self.Ws = [np.asarray(w, dtype=np.float64) for w in Ws]       # Ws[i]: (出力, 入力)
        self.bs = [np.asarray(b, dtype=np.float64) for b in bs]
        self.nx = self.Ws[-1].shape[0]
        self.nu = self.Ws[0].shape[1] - self.nx

    def step(self, x, u):
        a = np.concatenate([x, u])
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            a = np.tanh(W @ a + b)
        return x + self.Ws[-1] @ a + self.bs[-1]

    def step_cache(self, x, u):
        """1 ステップ進め、逆伝播に使う各層の出力も返す"""
        a = np.concatenate([x, u])
        acts = [a]
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            a = np.tanh(W @ a + b)
            acts.append(a)
        return x + self.Ws[-1] @ a + self.bs[-1], acts

    def backward(self, acts, delta):
        """x_{k+1} に関する勾配 delta から、x_k と u_k に関する勾配を返す (ヤコビアンの転置をかける)"""
        g = self.Ws[-1].T @ delta
        for i in range(len(self.Ws) - 2, -1, -1):
            e = g * (1.0 - acts[i + 1] ** 2)
            g = self.Ws[i].T @ e
        return delta + g[:self.nx], g[self.nx:]


class NMPC:
    def __init__(self, model, H, q_diag, r_diag, s_diag, lb, ub, maxiter=50, terminal_scale=1.0):
        self.m, self.H = model, H
        nu = model.nu
        self.q = np.tile(np.asarray(q_diag, dtype=np.float64), (H, 1))
        self.q[-1] *= terminal_scale
        self.r = np.asarray(r_diag, dtype=np.float64)
        self.s = np.asarray(s_diag, dtype=np.float64)
        self.lb = np.broadcast_to(np.asarray(lb, dtype=np.float64), (nu,))
        self.ub = np.broadcast_to(np.asarray(ub, dtype=np.float64), (nu,))
        self.bounds = [(self.lb[i % nu], self.ub[i % nu]) for i in range(H * nu)]
        self.maxiter = maxiter
        self.U_last = None

    def cost_grad(self, uflat, x0, xref, u_prev):
        H, nu = self.H, self.m.nu
        U = uflat.reshape(H, nu)
        X, acts = [x0], []
        for j in range(H):
            xn, a = self.m.step_cache(X[-1], U[j])
            X.append(xn)
            acts.append(a)
        err = np.array(X[1:]) - xref
        D = U - np.vstack([u_prev[None, :], U[:-1]])                    # u_j - u_{j-1}
        J = np.sum(self.q * err ** 2) + np.sum(self.r * U ** 2) + np.sum(self.s * D ** 2)
        grad = 2.0 * self.r * U + 2.0 * self.s * D
        grad[:-1] -= 2.0 * self.s * D[1:]
        lam = np.zeros(self.m.nx)                                       # 随伴変数 (x_{j+1} に関する勾配)
        for j in range(H - 1, -1, -1):
            lam = lam + 2.0 * self.q[j] * err[j]
            dx, du = self.m.backward(acts[j], lam)
            grad[j] += du
            lam = dx
        return J, grad.reshape(-1)

    def solve(self, x0, xref, u_prev, warm=True):
        """x0:(nx,) xref:(H,nx) u_prev:(nu,) (すべて正規化座標) -> U:(H,nu), 情報"""
        H, nu = self.H, self.m.nu
        if warm and self.U_last is not None:
            U0 = np.vstack([self.U_last[1:], self.U_last[-1:]])           # 前回の解を 1 ステップずらす
        else:
            U0 = np.tile(u_prev, (H, 1))
        U0 = np.clip(U0, self.lb, self.ub)
        res = minimize(self.cost_grad, U0.reshape(-1), args=(x0, xref, u_prev), jac=True, method="L-BFGS-B",
                       bounds=self.bounds, options={"maxiter": self.maxiter, "ftol": 1e-12, "gtol": 1e-8})
        U = res.x.reshape(H, nu)
        self.U_last = U
        return U, {"iters": int(res.nit), "cost": float(res.fun)}