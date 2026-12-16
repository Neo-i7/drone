import pybullet as p    #PyBullet物理シミュレータを使うためのライブラリ pだけで呼べる
import time             #時間管理用
import numpy as np      #配列を使うから
import matplotlib.pyplot as plt  #誤差グラフが欲しいから
#シミュレーションにあるVelocityAviaryを使う、「速度指令でドローンを操作する環境」
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary 

waypoint = [[2, 0, 1], [2, 2, 1], [0, 2, 1], [0, 0, 1]] #4つのポイントで経路制御
kp = 3.0        #P制御のゲイン 初期1.0よりマシ
max_vel = 5.0   #遠いとすぐに行けるように速度調整

INIT_XYZS = np.array([[0, 0, 1]])  #初期位置を設定する

env = VelocityAviary(gui=True,num_drones=1,initial_xyzs=INIT_XYZS) #pybulletの画面表示、使うドローンは一つ
obs, info = env.reset()                    #シミュレーションを初期化する obsには位置速度姿勢が入る

error_history = []        #誤差グラフを作るために誤差の履歴を保存する
time_history = []         #誤差グラフを作るために時間を保存する
start_time = time.time()  #グラフで最初の時間と経過時間を使うため

print(obs)  #初期状態の観測値を表示する
print(type(obs))  #型を表示する
print(np.shape)  #形状を表示する

for i in range(len(waypoint)-1):  #目標座標の数だけループするから最初は4次は-1=3回のループする
    p.addUserDebugLine(       #シミュ空間に視覚的な追跡用の線を描画するための関数
        waypoint[i],          #線の始点座標
        waypoint[i+1],        #線の終点座標
        [1, 0, 0],          #線の色のRGB 赤
        3                   #線の太さ
    )

last_pos = None         #直前の位置を初期化する 最初の一回目だから

target_idx = 0  #初期化
target = np.array(waypoint[target_idx])  #何番目を目標にするか　最初は0なのでwaypointの最初の座標が目標になる

while True:  #永久ループ
    current_pos = obs[0, 0:3]   #今の位置取得 [x,y,z]
    print("現在位置:", current_pos)  #現在の位置を表示する
 
    if last_pos is not None:   #実際の軌道
        p.addUserDebugLine(
            last_pos.tolist(),
            current_pos.tolist(),
            [0, 1, 0],  # 緑
            2,
            lifeTime=0  # 消えない
        )
    last_pos = current_pos.copy()       #今の位置を過去の位置として保存

    error = target - current_pos     #誤差計算 = 目標 - 今

    distance = np.linalg.norm(error) #目標まであといくかの計算

    error_history.append(distance)   #誤差の履歴を保存して、
    time_history.append(time.time() - start_time) #経過時間を保存

    if distance < 0.05:  #目標座標の0.05mに近づいたら次の目標座標に切り替える
        print(f"Waypoint {target_idx} 到達")
        target_idx += 1
        if target_idx >= len(waypoint):
            print("全ての目標座標に到達")
            break

        target = np.array(waypoint[target_idx])

    direction = error / distance  #誤差の方向を正規化する

    speed = min(kp * distance, max_vel)  #速度指令を計算する
    
    action = np.array([
        [   direction[0],
            direction[1],
            direction[2],
            speed
         ]
    ])  #一機分の操作命令を作っている np.arrayは配列を作る
    #シミュレーション1ステップ実行 OpenAI Gym形式

    print("action:", action)  #操作命令を表示する

    obs, reward, terminated, truncated, info = env.step(action) #観測値,報酬,終了条件,時間制限終了,追加情報=

    if terminated or truncated:
        break

    env.render()  #現在の状態を表示する

    time.sleep(1./60.)  #フレームレート調整 60FPS
env.close()  #シミュレーション終了

plt.figure(figsize=(8, 5))  #グラフのサイズを指定する 誤差グラフの表示

plt.plot(time_history, error_history, linewidth=2)  #時間と誤差のグラフを描画する

plt.title("tracking error")  #グラフのタイトルを設定
plt.xlabel("time [s]")
plt.ylabel("position error [m]")
plt.grid(True)

plt.show()