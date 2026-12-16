"""
check_dataset.py : 収集したデータ (npz) が、学習に使える状態かを確認する (numpy だけで動く)

  python check_dataset.py --data dataset40.npz
  python check_dataset.py --data dataset40.npz --verbose     # 全エピソードの行を表示

確認すること
  * エピソード数・サンプル数・dt・収集時の設定 (ctrl_freq, hold)
  * 欠損値 (NaN, inf) が無いか
  * 墜落・転倒のあとが無いか (z の最小、roll/pitch の最大、速度の最大)
  * 位置・速度・入力の範囲 (学習データの範囲 = MPC が安全に使える範囲)
  * yaw の変化 (状態から yaw を外した判断の確認) 
  * train / val / test への分割の本数 (train_paper.py と同じ分割)
  * dt=holdする時間 同じ入力する
  * steps 600  1episodo = 60s   10本で6000サンプル
  * min_z 最低高度 このエピソードで一番低かった高さ
  * max傾き roll,pitch の絶対値の最大 0.62rad = 35° 
  * max速度 速度ベクトルの大きさの最大値 
  * NaN/inf 欠損値 シミュレーションが発散すると無限大になる
"""
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="random_dataset.npz")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    d = np.load(args.data)
    n = int(d["n_episodes"])
    dt = float(d["dt"])
    print(f"ファイル: {args.data}")
    print(f"エピソード数: {n}   dt={dt}s", end="")
    if "ctrl_freq" in d:
        print(f"   ctrl_freq={int(d['ctrl_freq'])}Hz  hold={int(d['hold'])}", end="")
    print()

    rows, flagged = [], []
    total = 0
    bad_values = []
    for e in range(n):
        X, U = d[f"X_{e}"], d[f"U_{e}"]
        total += len(U)
        if not (np.isfinite(X).all() and np.isfinite(U).all()):
            bad_values.append(e)
        tilt = np.abs(X[:, 7:9]).max()
        spd = np.linalg.norm(X[:, 10:13], axis=1).max()
        Q = X[:, 3:7]
        flips = int(((Q[1:] * Q[:-1]).sum(axis=1) < 0).sum())            # クォータニオンの符号が突然反転した回数
        wraps = int((np.abs(np.diff(X[:, 9])) > np.pi).sum())             # yaw が ±π で折り返した回数
        row = dict(ep=e, steps=len(U), min_z=X[:, 2].min(), tilt=tilt, speed=spd,
                   yaw_min=X[:, 9].min(), yaw_max=X[:, 9].max(), yaw_std=X[:, 9].std(), flips=flips, wraps=wraps)
        rows.append(row)
        if row["min_z"] < 0.3 or tilt > 0.8 or spd > 1.8 or len(U) < 300:
            flagged.append(e)

    if args.verbose:
        print("\n ep  steps  min_z[m]  max傾き[rad]  max速度[m/s]  yaw[rad] 最小/最大/標準偏差")
        for r in rows:
            mark = "  <-- 要確認" if r["ep"] in flagged else ""
            print(f"{r['ep']:3d}  {r['steps']:5d}  {r['min_z']:8.2f}  {r['tilt']:11.2f}  {r['speed']:11.2f}   "
                  f"{r['yaw_min']:+.2f} / {r['yaw_max']:+.2f} / {r['yaw_std']:.3f}{mark}")

    steps = np.array([r["steps"] for r in rows])
    print(f"\nサンプル数: {total}   エピソードあたりのステップ数: 最小 {steps.min()} / 最大 {steps.max()}")
    print("欠損値 (NaN/inf):", "なし" if not bad_values else f"あり -> エピソード {bad_values}")
    print(f"min_z の最小 {min(r['min_z'] for r in rows):.2f} m / 傾きの最大 {max(r['tilt'] for r in rows):.2f} rad / "
          f"速度の最大 {max(r['speed'] for r in rows):.2f} m/s   (目安: z>0.5 m, 傾き<0.7 rad, 速度<1.7 m/s)")
    if flagged:
        print(f"要確認のエピソード: {flagged}   (z が低い・傾きが大きい・速度が大きい・短い のどれか。--verbose で詳細)")
    else:
        print("要確認のエピソード: なし")

    allX = np.concatenate([d[f"X_{e}"] for e in range(n)])
    allU = np.concatenate([d[f"U_{e}"] for e in range(n)])
    allX, allU = allX[np.isfinite(allX).all(axis=1)], allU[np.isfinite(allU).all(axis=1)]   # 欠損値の行は範囲の計算から除く
    print("\n[位置の範囲 m]  x:", allX[:, 0].min().round(2), allX[:, 0].max().round(2),
          " y:", allX[:, 1].min().round(2), allX[:, 1].max().round(2),
          " z:", allX[:, 2].min().round(2), allX[:, 2].max().round(2))
    print("[速度の範囲 m/s] x:", allX[:, 10].min().round(2), allX[:, 10].max().round(2),
          " y:", allX[:, 11].min().round(2), allX[:, 11].max().round(2),
          " z:", allX[:, 12].min().round(2), allX[:, 12].max().round(2))
    print("[入力 v_cmd の範囲 m/s] x:", allU[:, 0].min().round(2), allU[:, 0].max().round(2),
          " y:", allU[:, 1].min().round(2), allU[:, 1].max().round(2),
          " z:", allU[:, 2].min().round(2), allU[:, 2].max().round(2))

    yaw_std = np.array([r["yaw_std"] for r in rows])
    yaw_rng = np.array([r["yaw_max"] - r["yaw_min"] for r in rows])
    print(f"\n[yaw] エピソード内の標準偏差: 平均 {yaw_std.mean():.3f} rad / 最大 {yaw_std.max():.3f} rad,  "
          f"変化幅(最大-最小): 平均 {yaw_rng.mean():.3f} / 最大 {yaw_rng.max():.3f} rad")
    print("  -> 標準偏差が 0.05 rad 以下ならほぼ一定で、状態から外しても影響は小さい。大きければ yaw を状態に加える価値がある")
    fl = [r["ep"] for r in rows if r["flips"] > 0]
    wr = [r["ep"] for r in rows if r["wraps"] > 0]
    print(f"[クォータニオンの符号反転] 合計 {sum(r['flips'] for r in rows)} 回  エピソード: {fl if fl else 'なし'}")
    print(f"[yaw の ±π 折り返し]      合計 {sum(r['wraps'] for r in rows)} 回  エピソード: {wr if wr else 'なし'}")
    print("  -> 符号反転が多いと、クォータニオンを状態に使うと不連続が学習を妨げる。折り返しがあると、角度の yaw をそのまま使えない")

    n_val = n_test = max(1, n // 5)
    n_train = n - n_val - n_test
    print(f"\n分割 (train_paper.py と同じ): train {n_train} 本 / val {n_val} 本 / test {n_test} 本"
          f"   学習に使う 1 ステップの組: {int(steps[:n_train].sum())} 組")


if __name__ == "__main__":
    main()