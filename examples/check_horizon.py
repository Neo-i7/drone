"""
check_horizon.py : 論文 3.7 節 (予測ホライズン N の影響) と、3.6.1 節の「参照の姿勢成分」の数値を確認する。

使い方 (run_mpc.py と同じフォルダに置いて、そのフォルダで実行する)
    python check_horizon.py

条件 (ドラフトの 2.9 節と同じ)
    基準モデル paper_132_e300.pt、高さにも振幅 0.2 m の上下動 (--zamp 0.2)、30 秒、変化量の制限なし
    N = 5, 10, 15, 20, 25 を、3 通りの設定で調べる
      A: r=0.01,  参照の姿勢成分=0      -> 表 8 の数値
      B: r=0.01,  参照の姿勢成分=現在値  -> 3.6.1 節の「RMS 5.51 cm と 5.58 cm」の確認
      C: r=0.001, 参照の姿勢成分=0      -> 3.7 節の最後の段落 (N=5,10 は中断、RMS 62 cm と 48 cm など) の確認

結果は、画面と check_horizon_result.txt の両方に出る (文字は ASCII だけなので文字化けしない)。
"""
import traceback
from run_mpc import build_parser, run

MODEL = "paper_132_e300.pt"          # 基準モデル (データセット A、潜在 32、[64, 64]、300 エポック)
HORIZONS = [5, 10, 15, 20, 25]
COMMON = ["--model", MODEL, "--zamp", "0.2", "--sec", "30", "--no_plot"]
CONFIGS = [
    ("A: r=0.01, att_ref=zero    (Table 8)", ["--r", "0.01"]),
    ("B: r=0.01, att_ref=current",           ["--r", "0.01", "--att_ref", "current"]),
    ("C: r=0.001, att_ref=zero",             ["--r", "0.001"]),
]

lines = []


def out(s=""):
    print(s, flush=True)
    lines.append(s)


for title, extra in CONFIGS:
    out("")
    out("=== " + title + "   [model=" + MODEL + ", zamp=0.2, sec=30, du_max=0 (no limit)]")
    out("  N | steps | aborted | RMS[cm] | max[cm] | R2 x / y / z               | R2 mean | solve mean / median / max [ms]")
    for N in HORIZONS:
        try:
            args = build_parser().parse_args(COMMON + extra + ["--horizon",
str(N)])
            r = run(args, verbose=False)
            r2 = r["r2"]
            out("%3d | %5d | %-7s | %7.2f | %7.2f | %.5f / %.5f / %.5f | %.5f | %.2f / %.2f / %.2f" % (
                N, r["steps"], "YES" if r["aborted"] else "no", r["rms"] * 100, r["max"] * 100,
                r2.get("x", float("nan")), r2.get("y", float("nan")), r2.get("z", float("nan")),
                r["r2_mean"], r["solve_mean"], r["solve_median"], r["solve_max"]))
        except Exception:
            out("%3d | ERROR" % N)
            out(traceback.format_exc())

with open("check_horizon_result.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\ncheck_horizon_result.txt に保存しました")