import pybullet as p    #PyBullet物理シミュレータを使うためのライブラリ pだけで呼べる
import time             #時間管理用
import numpy as np      #配列を使うから
import matplotlib.pyplot as plt  #誤差グラフが欲しいから
#シミュレーションにあるVelocityAviaryを使う、「速度指令でドローンを操作する環境」
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary 
import pandas as pd  #pandasを使うためのライブラリ データフレームを使うから

kp = 10.0        #P制御のゲイン 初期1.0よりマシ
max_vel = 15.0   #遠いとすぐに行けるように速度調整

R = 1.5   #円の半径
W = 0.1   #角速度
height = 1.0 #飛行高度

dt = 1./60.  #シミュレーションの時間刻み[s] 60FPS
sim_time = 0 #シミュレーションステップで管理する

SIM_TIME = 66.0  #シミュレーション時間[s] 66秒間八の字軌道を描く

INIT_XYZS = np.array([[0, 0, height]])  #初期位置を設定する

env = VelocityAviary(gui=True,num_drones=1,initial_xyzs=INIT_XYZS) #pybulletの画面表示、使うドローンは一つ、初期位置を設定する
obs, info = env.reset()                    #シミュレーションを初期化する obsには位置速度姿勢が入る

for _ in range(10):
    obs, reward, terminated, truncated, info = env.step(
        np.array([[0,0,0,0]])
    )

dataset = []  #データセットを保存するためのリストを初期化する

print("aa =",obs)  #初期状態の観測値を表示する
print(type(obs))  #型を表示する
print(np.shape(obs))  #形状を表示する

figure8_points = []

for t in np.linspace(0, 2*np.pi, 500):  #八の字軌道を描く

    figure8_points.append([
        2 * np.sin(t),    #x 横に二倍に長くしている
        np.sin(2 * t),    #y yの方が二倍多く描く
        height
    ])

figure8_points = np.array(figure8_points)  #リストを配列に変換する

for i in range(len(figure8_points)-1):  #目標座標の数だけループするから最初は4,次は-1=3回のループする
    p.addUserDebugLine(       #シミュ空間に視覚的な追跡用の線を描画するための関数
        figure8_points[i].tolist(),          #線の始点座標
        figure8_points[i + 1].tolist(),        #線の終点座標
        [1, 0, 0],          #線の色のRGB 赤
        3                   #線の太さ
    )

path_error_history = []        #誤差グラフを作るために誤差の履歴を保存する
time_history = []         #誤差グラフを作るために時間を保存する
last_pos = None         #直前の位置を初期化する 最初の一回目だから

target_x_history = []  #目標座標の履歴を保存する
target_y_history = []  #目標座標の履歴を保存する

actual_x_history = []  #実際の座標の履歴を保存する
actual_y_history = []  #実際の座標の履歴を保存する

states = []
inputs = []

while True:  #永久ループ
    sim_time += dt  #シミュレーションステップで時間を管理する 
    print("現在時間:", sim_time)  #現在の位置を表示する
    if sim_time > SIM_TIME:  #シミュレーション時間を超えたら終了
        break

    target = np.array([         #八の字軌道の目標位置
        2 * np.sin(W * sim_time),
        np.sin(2 * W * sim_time),
        height
    ])

    current_pos = obs[0, 0:3]

    x_k = obs[0].copy()  #現在の状態を保存する

    target_x_history.append(target[0])  #目標座標の履歴を保存する
    target_y_history.append(target[1])  #目標座標の履歴を

    actual_x_history.append(current_pos[0])  #実際の座標の履歴を保存する
    actual_y_history.append(current_pos[1])  #実際の座標の履歴を保存する

    nearest_error = np.min(
        np.linalg.norm(figure8_points - current_pos, axis=1)
    )
    path_error_history.append(nearest_error)
    time_history.append(sim_time)


    if last_pos is not None:   #実際の軌道を描く
        p.addUserDebugLine(
            last_pos.tolist(),
            current_pos.tolist(),
            [0, 1, 0],  # 緑
            2,
            lifeTime=0  # 消えない
        )
    last_pos = current_pos.copy()       #今の位置を過去の位置として保存

    error = target - current_pos     #誤差計算 = 目標 - 今  現在地→目標地点という矢印

    distance = np.linalg.norm(error) #目標まであといくかの計算　矢印の長さ 距離 

    if distance > 1e-9:  #目標座標の1×10⁻⁹mに近づいたら次の目標座標に切り替える
        direction = error / distance  #誤差の方向を正規化する
        speed = min(kp * distance, max_vel)  #速度指令を計算する
    else:
        direction = np.zeros(3)
        speed = 0.0

    action = np.array([        #一機分の操作命令を作っている np.arrayは配列を作る
        [   direction[0],      #x方向
            direction[1],      #y方向
            direction[2],      #z方向
            speed              #この速度で進め
         ]                     #シミュレーション1ステップ実行 OpenAI Gym形式
    ])

    states.append(x_k.copy())  #現在の状態を保存する
    inputs.append(action[0].copy())  #現在の操作量を保存する

    print("action:", action)  #操作命令を表示する

    print("target =", target)  #目標座標を表示する
    print("current =", current_pos)  #現在の座標を表示する
    print("error =", error)  #誤差を表示する
    print("distance =", distance)  #目標までの距離を表示する

    obs, reward, terminated, truncated, info = env.step(action) #観測値,報酬,終了条件,時間制限終了,追加情報=
                                                    #作った命令書を実行する
    x_k1 = obs[0].copy()  #次の状態を保存する

    if terminated or truncated:
        break

    env.render()  #現在の状態を表示する

    time.sleep(dt)  #シミュレーションの時間刻みで待つ
env.close()  #シミュレーションを終了する

rows = []

for k in range(len(states)-5):

    row = {}

    # 現在状態
    for i,val in enumerate(states[k]):
        row[f"x_{i}"] = val

    # u(k)
    for i,val in enumerate(inputs[k]):
        row[f"u_{i}"] = val

    # x(k+1)
    for i,val in enumerate(states[k+1]):
        row[f"xnext_{i}"] = val

    # u(k+1)
    for i,val in enumerate(inputs[k+1]):
        row[f"u1_{i}"] = val

    # x(k+2)
    for i,val in enumerate(states[k+2]):
        row[f"xnext2_{i}"] = val

    # u(k+2)
    for i,val in enumerate(inputs[k+2]):
        row[f"u2_{i}"] = val
    # x(k+3)
    for i,val in enumerate(states[k+3]):
        row[f"xnext3_{i}"] = val
    # u(k+3)
    for i,val in enumerate(inputs[k+3]):
        row[f"u3_{i}"] = val
    # x(k+4)
    for i,val in enumerate(states[k+4]):
        row[f"xnext4_{i}"] = val
    # u(k+4)
    for i,val in enumerate(inputs[k+4]):
        row[f"u4_{i}"] = val
    # x(k+5)
    for i,val in enumerate(states[k+5]):
        row[f"xnext5_{i}"] = val

    rows.append(row)
df = pd.DataFrame(rows)

print("-----dataset check-----")

print("x(k)=", states[0][0:3])

print("x(k+1)=", states[1][0:3])

print("csv x =", df.iloc[0][["x_0","x_1","x_2"]].values)

print("csv xnext =", df.iloc[0][["xnext_0","xnext_1","xnext_2"]].values)

print(df.columns.tolist())  #列名を表示する
df.to_csv("hati_dataset.csv", index=False)  #データセットをCSVファイルに保存する

print("保存")  #保存完了を表示する
print("サンプル数:", len(df))  #サンプル数を表示する

target_x_history = np.array(target_x_history, dtype=float)  #目標座標の履歴を配列に変換する
target_y_history = np.array(target_y_history, dtype=float)  #目標座標の履歴

actual_x_history = np.array(actual_x_history, dtype=float)  #実際の座標の履歴を配列に変換する
actual_y_history = np.array(actual_y_history, dtype=float)  #実際の座

plt.figure(figsize=(10, 5))

plt.plot(
    target_x_history,
    target_y_history,
    'r--',
    linewidth=2,
    label='Target Path'
)

plt.plot(
    actual_x_history,
    actual_y_history,
    'g',
    linewidth=2,
    label='Actual Path'
)

for i in range(0, len(actual_x_history), 100):  #八の字軌道の目標座標を描画する
    plt.plot(
        [target_x_history[i], actual_x_history[i + 1]],
        [target_y_history[i], actual_y_history[i + 1]],
        'k:',
        linewidth=0.5,
    )

plt.xlabel('X [m]')
plt.ylabel('Y [m]')
plt.title('Path Tracking')

plt.axis('equal')
plt.legend()
plt.grid(True)

plt.show()