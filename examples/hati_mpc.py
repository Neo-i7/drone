import pybullet as p    #PyBullet物理シミュレータを使うためのライブラリ pだけで呼べる
import torch
import torch.nn as nn
import time
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
from sklearn.preprocessing import MinMaxScaler           #データを正規化するため
import numpy as np
import joblib
import matplotlib.pyplot as plt  #誤差グラフが欲しいから
from mpl_toolkits.mplot3d import Axes3D


class Encoder(nn.Module):                                        #MPCという設計図(クラス) NNを作る

    def __init__(self):                                      #モデルを作った瞬間に実行される部分 model = MPC()が自動で呼ばれる
        super().__init__()                                   #初期化

        self.net = nn.Sequential(                            #MPCのネットワークを作る
            nn.Linear(20,64),                                #20次元→64次元
            nn.ReLU(),                                       #非線形性導入
            nn.Linear(64,8),                                #64次元から8次元へ圧縮
        )

    def forward(self, x):                                    #入力xが来たらself.netに通して結果を返す
        return self.net(x)

class Decoder(nn.Module):                                        #デコーダーの設計図

    def __init__(self):                                      #モデルを作った瞬間に実行される部分 model = Decoder()が自動で呼ばれる
        super().__init__()                                   #初期化

        self.net = nn.Sequential(                            #デコーダーのネットワークを作る
            nn.Linear(8,64),                                #8次元→64次元
            nn.ReLU(),                                       #非線形性導入
            nn.Linear(64,20),                                #64次元から20次元へ圧縮
        )

    def forward(self, z):                                    #入力zが来たらself.netに通して結果を返す
        return self.net(z)

class DeepKoopman(nn.Module):                                        #DKという設計図(クラス) NNを作る

    def __init__(self):                                      #モデルを作った瞬間に実行される部分 model = DeepKoopman()が自動で呼ばれる
        super().__init__()                                   #初期化

        self.encoder = Encoder()                             #状態から潜在空間
        self.decoder = Decoder()                             #その逆
        self.A = nn.Linear(8,8, bias=False)                #8×8のA行列  Az
        self.B = nn.Linear(4,8, bias=False)                 # 4×8行列  Bu   bias = 切片 = false モーター4つの出力

    def forward(self, x, u):                                 #実際に予測流れの定義
        z = self.encoder(x)                                  #潜在変数生成
        z_next = self.A(z) + self.B(u)                       #Zk+1 = Azk + Buk
        x_next = self.decoder(z_next)                        #元の状態空間へ戻す
        return x_next                                        #予測結果を返す

model = DeepKoopman()                                        #学習済みモデルを復活

model.load_state_dict(torch.load("deep_koopman_model.pth"))   #DK.pyで学習したモデルを読み込む
model.eval()
print("Model loaded")

state_scaler = joblib.load("state_scaler.pkl")
input_scaler = joblib.load("input_scaler.pkl")
print("Scalers loaded")

#for i in range(20):
    #print(i , state_scaler.mean_[i], state_scaler.scale_[i])  #状態の平均と標準偏差を表示する

#u_min_real = np.array([-1.0, -1.0, -0.06, 0.0])  #入力の最小値
#u_max_real = np.array([1.0, 1.0, 0.06, 4.5])  #入力の最大値

#u_min_scaled = (u_min_real - input_scaler.mean_) / input_scaler.scale_  #入力の最小値を正規化する
#u_max_scaled = (u_max_real - input_scaler.mean_) / input_scaler.scale_  #入力の最大値を正規化する

#print(u_min_scaled)
#print(u_max_scaled)
A = model.A.weight.detach()                          #A行列を取得
B = model.B.weight.detach()                          #B行列を取得
print(A.shape)
print(B.shape)

height = 1.0 #飛行高度 

def figure8_reference(t):
    sim_time = t / 60.0
    x = 0.5 * np.sin(0.2 * sim_time)    #x 横に二倍に長くしている
    y = 0.25 * np.sin(0.4 * sim_time)    #y 縦に二倍に長くしている
    z = 1.0                         #z 高度を一定に保つ
    return np.array([x, y, z])

INIT_XYZS = np.array([[0, 0, height]])  #初期位置と初期姿勢を設定する
env = VelocityAviary(gui=True,num_drones=1,initial_xyzs=INIT_XYZS) #pybulletの画面表示、使うドローンは一つ、初期位置を設定する

obs, info = env.reset()                                   #シミュレーションを初期化

x0_scaled = state_scaler.transform(obs[0].reshape(1, -1))  #初期状態の観測値を正規化する
x0 = torch.tensor(x0_scaled, dtype=torch.float32)          #正規化した初期状態の観測値をtorchに変換する

with torch.no_grad():                                #勾配計算をしない
    z0 = model.encoder(x0)                           #現在の状態を潜在空間に変換

N = 20                                              #MPCの予測Nステップ
SIM_STEPS = 3000                                       #MPCの実行ステップ数

real_traj = []
ref_traj = []
last_ref = None
last_real = None

u_seq = torch.zeros(N,4,requires_grad=True)          #未来Nステップ分の操作量  仮の制御入力を作る MPCの動作確認

optimizer = torch.optim.Adam(                        #入力を最適化
    [u_seq],
    lr=0.05
)

for _ in range(100):
    obs, reward, terminated, truncated, info = env.step(
        np.array([[0.0, 0.0, 0.0, 2.5]]))  #初期位置にドローンを安定させるために少し待つ

ref_points = []

for i in range(SIM_STEPS):
    ref_points.append(
        figure8_reference(i)
    )

for i in range(len(ref_points)-1):
    p.addUserDebugLine(
        ref_points[i].tolist(),
        ref_points[i+1].tolist(),
        [1,0,0],
        2,
        lifeTime=0
    )
    
for t in range(SIM_STEPS):
    start = time.time()

    ref_pos = figure8_reference(t)
    x_ref_raw = obs[0].copy()                            #目標状態　最終的に行きたい場所

    x_ref_raw[0] = ref_pos[0]                              #x
    x_ref_raw[1] = ref_pos[1]                              #y
    x_ref_raw[2] = ref_pos[2]                              #z

    x_ref_scaled = state_scaler.transform(x_ref_raw.reshape(1, -1))  #目標状態を正規化する
    x_ref = torch.tensor(x_ref_scaled, dtype=torch.float32)

    x0_scaled = state_scaler.transform(
        obs[0].reshape(1,-1)
    )
    #print("ref pos")
    #print(ref_pos)

    #print("current pos")
    #print(obs[0][0:3])

    #print("position error",np.linalg.norm(obs[0][0:3] - ref_pos))

    if t % 100 == 0:  #100ステップごとに最適化された操作量を表示す
        print("z =",obs[0][2])
        idx = np.argmax(np.abs(x0_scaled))
        print("worst idx =",idx)
        print("worst value =",x0_scaled[0,idx])
    x0 = torch.tensor(x0_scaled, dtype=torch.float32)          #正規化した現在の状態をtorchに変換する
    with torch.no_grad():                                #勾配計算をしない        
        z0 = model.encoder(x0)                           #現在の状態を潜在空間に変換
    if t % 100 == 0:  #100ステップごとに最適化された操作量を表示す　AE
        with torch.no_grad():
            x_recon = model.decoder(model.encoder(x0))      #潜在空間から元の状態空間に戻す
            x_recon_real = state_scaler.inverse_transform(x_recon.numpy())
            x_recon = model.decoder(model.encoder(x0))      #潜在空間から元の状態空間に戻す
            print("AE position error =", np.linalg.norm(obs[0][0:3] - state_scaler.inverse_transform(x_recon.numpy())[0,0:3]))
    z0_initial = z0.clone()                          #最初の潜在空間の状態を保存する
    #MPC
    u_seq = torch.zeros(N,4,requires_grad=True)          #味蕾20ステップ分の操作量  仮の制御入力を作る MPCの動作確認
    optimizer = torch.optim.Adam(                        #入力を最適化
        [u_seq],lr=0.05
    )

    for iteration in range(10):                          #200回試行錯誤
        optimizer.zero_grad()

        z = z0.clone()                                   #現在状態からスタート

        cost = 0                                         #評価関数　小さい方がいい
        
        for k in range(N):                               #未来N(20)ステップ
            future_ref = figure8_reference(t+k)  #未来の目標状態を取得する
            x_ref_future = obs[0].copy()                            #目標状態　最終的に行きたい場所
            x_ref_future[0] = future_ref[0]                              #x
            x_ref_future[1] = future_ref[1]                              #y
            x_ref_future[2] = future_ref[2]                              #z
            x_ref_scaled_future = state_scaler.transform(x_ref_future.reshape(1, -1))  #目標状態を正規化する
            x_ref_future = torch.tensor(x_ref_scaled_future, dtype=torch.float32)
            u= u_seq[k:k+1]                             #入力取得
            z = (                                        #状態更新　Z(k+1) = Az(k) + Bu(k)そのもの
                z @ A.T
                + u @ B.T
            )
            x_pred = model.decoder(z)

            position_cost = torch.sum((x_pred[:,0:2] - x_ref_future[:,0:2]) ** 2)  #位置の誤差を計算する
            z_cost = torch.sum((x_pred[:,2] - x_ref_future[:,2]) ** 2)
            velocity_cost = torch.sum((x_pred[:,10:13] - x_ref_future[:,10:13]) ** 2)  #速度の誤差を計算する
            input_cost = torch.sum(u ** 2)  #入力の誤差を計算する
            omega_cost = torch.sum(x_pred[:,13:16]** 2)  #角速度の誤差を計算する
            smooth_cost = 0
            position_cost = position_cost + 10 * z_cost
            #direction_cost = (torch.norm(u[:,0:3]) - 1 )** 2  #姿勢の誤差を計算する
            if k > 0:

                smooth_cost = torch.sum((u - u_seq[k-1:k]) ** 2)  #入力の変化量の誤差を計算する
            cost += (                                    #cost計算 小さい方がいい
                position_cost
                + 0.3 * velocity_cost
                + 0.01 * input_cost                  #入力を使いすぎるな
                + 0.2 * smooth_cost                 #入力の変化量を抑える
                # + 1.0 * direction_cost                 #安定性を考慮
                + 0.1 * omega_cost                    #角速度の誤差を考慮
            )

        cost.backward()                                  #costが大きい時はu_seq(入力)をどう変えればいいかを計算　どっち行けばいいか調べる

        optimizer.step()                                 #cost.backwardで得たデータを実際に少し動かす
                                                        #costを小さくするにはこっちの方がいいかも→ではこっちに動かそう　のループ
        with torch.no_grad():
            u_seq[:,0].clamp_(-1.0,1.0)                       #入力の制約をかける
            u_seq[:,1].clamp_(-1.0,1.0)                       #入力の制約をかける
            u_seq[:,2].clamp_(-1.0,1.0)                       #入力の制約をかける
            u_seq[:,3].clamp_(-1.0,1.0)                       #入力の制約をかける

    action = input_scaler.inverse_transform(
        u_seq[0].detach().numpy().reshape(1, 4)                  #最初の操作量をnumpyに変換して保存
    )
    action[0,2] = 0#max(action[0,3], 1.5)  #モーターの回転数は0以上にする

    obs, reward, terminated, truncated, info = env.step(action) #作った命令書を実行する
    current_pos = obs[0,0:3]
    if t % 100 == 0:
        with torch.no_grad():
            x_recon = model.decoder(
                model.encoder(x0)
            )

            x_recon_real = state_scaler.inverse_transform(
                x_recon.numpy()
            )

            ae_error = np.linalg.norm(
                obs[0][0:3] -
                x_recon_real[0,0:3]
            )
        print("\n================================")
        print("t =", t)
        print("target =", ref_pos)
        print("current =", current_pos)

        print(
            "position error =",
            np.linalg.norm(current_pos - ref_pos)
        )
        print("AE error =",ae_error)
        print("action =", action[0])

        print(
            "worst idx =",
            np.argmax(np.abs(x0_scaled))
        )
        print("================================")
    if last_real is not None:

        p.addUserDebugLine(
            last_real.tolist(),
            current_pos.tolist(),
            [0,1,0],      # 緑
            2,
            lifeTime=0
        )

    last_real = current_pos.copy()

    #print("dir norm =", np.linalg.norm(action[0,0:3]))
    real_traj.append(obs[0][0:3].copy())
    ref_traj.append(ref_pos.copy())
    if t == 0:
        with torch.no_grad():
            z_test = model.encoder(x0)
            x_recon = model.decoder(z_test)
            print("reconstructed")
            print(state_scaler.inverse_transform(x_recon.numpy())[0,0:3])
            print(obs[0])
            for i in range(20):
                print(i, obs[0][i])
        print(len(obs[0]))
        print("dimension")
        print(len(obs[0]))
        for i in range(len(obs[0])):
            print(i, obs[0][i])
        print("FULL OBS")
        for i in range(20):
            print(i, obs[0][i])
        print("x y z")
        print(obs[0][0:3])

        print("quaternion")
        print(obs[0][3:7])

        print("rpy")
        print(obs[0][7:10])

        print("velocity")
        print(obs[0][10:13])

        print("omega")
        print(obs[0][13:16])

        print("rpm")
        print(obs[0][16:20])

        print("rpm real")
        print(obs[0][16:20])

    if t == 0:
        print("CURRENT STATE")
        for i in range(20):
            print(i, obs[0][i])

        x_recon = model.decoder(model.encoder(x0))
        x_recon_real = state_scaler.inverse_transform(
            x_recon.detach().numpy()
        )

        print("original")
        print(obs[0])
        for i in range(20):
            print(i,obs[0][i])

        print("reconstructed")
        print(x_recon_real[0])

    distance_real = np.linalg.norm(obs[0][0:3] - ref_pos)         #目標状態との距離を計算する
    #if distance_real < 0.1:  #目標状態に近づいたら終了
    #    print("Target reached!")
    #    break

with torch.no_grad():
    z = z0_initial.clone()

    print("\nPredicted trajectory")

    for k in range(N):
        u = u_seq[k:k+1]
        z = (
            z @ A.T
            + u @ B.T
        )
        x_pred = model.decoder(z)                       #潜在空間から元の状態空間に戻す
        x_pred_real = state_scaler.inverse_transform(x_pred.detach().numpy())
        print(
            "step",
            k+1,
            "x =",
            x_pred_real[0,0],
            "y =",
            x_pred_real[0,1],
            "z =",
            x_pred_real[0,2],
            "distance =",
            torch.norm(
                x_pred[:,0:3] - x_ref[:,0:3]
            ).item()
        )

print()
print("Optimal first input:")
print(u_seq[0])                                      #最初にするべき4つのモーターの入力

real_traj = np.array(real_traj)
ref_traj = np.array(ref_traj)
print(real_traj.shape)
print(ref_traj.shape)

plt.figure(figsize=(8,8))
plt.plot(ref_traj[:,0], ref_traj[:,1], label="Reference")
plt.plot(real_traj[:,0], real_traj[:,1], label="dk-mpc")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.plot(
    ref_traj[:,0],
    ref_traj[:,1],
    ref_traj[:,2],
    label="reference"
)

ax.plot(
    real_traj[:,0],
    real_traj[:,1],
    real_traj[:,2],
    label="dk-mpc"
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.legend()

plt.show()

print(torch.norm(u_seq[:,0:3], dim=1))
