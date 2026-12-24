"""
check_data.py : deep_koopman.pt が random_dataset.npz (データセット A) で学習されたものかを確認する。

使い方 (train_koopman.py と同じフォルダで)
    python check_data.py

確認すること
  
random_dataset.npz の中身 (エピソード数、dt) と、dataset40.npz の先頭エピソードとの一致(ドラフトには「データセット A の 10 エピソードは、B の先頭 10 エピソードと同一」と書いてある)
deep_koopman.pt に保存されている正規化の値が、random_dataset.npz の学習エピソード
から計算し直した値と一致するか (一致すれば、同じデータで学習されたと言える)
"""
import numpy as np
import torch

A = np.load("random_dataset.npz")
B = np.load("dataset40.npz")
nA, nB = int(A["n_episodes"]), int(B["n_episodes"])
print("random_dataset.npz : episodes =", nA, " dt =", float(A["dt"]),
      " ctrl_freq =", int(A["ctrl_freq"]) if "ctrl_freq" in A.files else "(not saved)",
      " hold =", int(A["hold"]) if "hold" in A.files else "(not saved)")
print("dataset40.npz      : episodes =", nB, " dt =", float(B["dt"]))

print("\n[1] randomdataset.npz と dataset40.npz の先頭エピソードの差 (0 なら同じデータ)")
for e in range(min(nA, nB)):
    xa, xb = A["X_%d" % e], B["X_%d" % e]
    if xa.shape != xb.shape:
        print("  episode %d : shape differs %s vs %s" % (e, xa.shape, xb.shape))
    else:
        print("  episode %d : max |diff| = %.3e" % (e, np.abs(xa - xb).max()))

print("\n[2] deep_koopman.pt の正規化の値と、random_dataset.npz から計算し直した値の差")
ck = torch.load("deep_koopman.pt", map_location="cpu")
idx = A["state_idx"]
n_val = n_test = max(1, nA // 5)
n_train = nA - n_val - n_test
X = np.concatenate([A["X_%d" % e][:, idx] for e in range(n_train)])
lo, hi = X.min(axis=0), X.max(axis=0)
c, s = (hi + lo) / 2.0, (hi - lo) / 2.0
print("  ckpt: nx =", ck["nx"], " nu =", ck["nu"], " dt =", ck["dt"], " state_idx =", ck["state_idx"])
print("  max |x_c(ckpt) - x_c(data)| = %.3e" % np.abs(np.array(ck["x_c"]) - c).max())
print("  max |x_s(ckpt) - x_s(data)| = %.3e" % np.abs(np.array(ck["x_s"]) - s).max())
print("\n  -> どちらも 0 に近い (1e-6 以下) なら、deep_koopman.pt は random_dataset.npz の学習エピソードで学習されています")