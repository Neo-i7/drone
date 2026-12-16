import torch
import torch.nn as nn
from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
import numpy as np
import joblib

class Encoder(nn.Module):                                        #MPCという設計図(クラス) NNを作る

    def __init__(self):                                      #モデルを作った瞬間に実行される部分 model = MPC()が自動で呼ばれる
        super().__init__()                                   #初期化

        self.net = nn.Sequential(                            #MPCのネットワークを作る
            nn.Linear(20,64),                                #20次元→64次元
            nn.ReLU(),                                       #非線形性導入
            nn.Linear(64,32),                                #64次元から32次元へ圧縮
        )

    def forward(self, x):                                    #入力xが来たらself.netに通して結果を返す
        return self.net(x)

class Decoder(nn.Module):                                        #デコーダーの設計図

    def __init__(self):                                      #モデルを作った瞬間に実行される部分 model = Decoder()が自動で呼ばれる
        super().__init__()                                   #初期化

        self.net = nn.Sequential(                            #デコーダーのネットワークを作る
            nn.Linear(32,64),                                #32次元→64次元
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
        self.A = nn.Linear(32,32, bias=False)                #32×32のA行列  Az
        self.B = nn.Linear(4,32, bias=False)                 # 4×32行列  Bu   bias = 切片 = false モーター4つの出力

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

u_min_real = np.array([-1.0, -1.0, -1.0, 0.0])  #入力の最小値
u_max_real = np.array([1.0, 1.0, 1.0, 15.0])  #入力の最大値

u_min_scaled = (
    u_min_real - input_scaler.mean_
) / input_scaler.scale_  #入力の最小値を正規化する
u_max_scaled = (
    u_max_real - input_scaler.mean_
) / input_scaler.scale_  #入力の最大値を正規化する

print(u_min_scaled)
print(u_max_scaled)
A = model.A.weight.detach()                          #A行列を取得
B = model.B.weight.detach()                          #B行列を取得
print(A.shape)
print(B.shape)

height = 1.0 #飛行高度

INIT_XYZS = np.array([[0, 0, height]])  #初期位置と初期姿勢を設定する
env = VelocityAviary(gui=True,num_drones=1,initial_xyzs=INIT_XYZS) #pybulletの画面表示、使うドローンは一つ、初期位置を設定する

obs, info = env.reset()                                   #シミュレーションを初期化

x0_scaled = state_scaler.transform(obs[0].reshape(1, -1))  #初期状態の観測値を正規化する
x0 = torch.tensor(x0_scaled, dtype=torch.float32)          #正規化した初期状態の観測値をtorchに変換する

with torch.no_grad():                                #勾配計算をしない
    z0 = model.encoder(x0)                           #現在の状態を潜在空間に変換

N = 10                                              #MPCの予測Nステップ
SIM_STEPS = 100                                       #MPCの実行ステップ数

u_seq = torch.zeros(N,4,requires_grad=True)          #味蕾10ステップ分の操作量  仮の制御入力を作る MPCの動作確認
x_ref_raw = obs[0].copy()                            #目標状態　最終的に行きたい場所

x_ref_raw[0] = 0.0                              #x
x_ref_raw[1] = 0.0                              #y
x_ref_raw[2] = 1.0                              #z

# 目標状態を正規化する
x_ref_scaled = state_scaler.transform(x_ref_raw.reshape(1, -1))  #目標状態を正規化する
x_ref = torch.tensor(x_ref_scaled, dtype=torch.float32)

with torch.no_grad():                                #勾配計算をしない
    z_ref = model.encoder(x_ref)                       #目標状態を潜在空間に変換
    zero_u = torch.zeros(1,4)                              #入力を0にする
    z = model.encoder(x0)                           #現在の状態を潜在空間に変換
    z_next = (model.A(z) + model.B(zero_u))                   #次の状態を潜在空間で計算
    x_pred = model.decoder(z_next)                    #次の状態を元の状態空間に戻す
    x_recon = model.decoder(model.encoder(x0))                       #現在の状態を潜在空間に変換して元の状態空間に戻す
    print("x0")
    print(x0[0,0:3])

    print("reconstruction")
    print(x_recon[0,0:10])

    print("current")
    print(x0[0,0:10])

    print("predicted next")
    print(x_pred[0,0:3])

    print("target")
    print(x_ref[0,0:3])
optimizer = torch.optim.Adam(                        #入力を最適化
    [u_seq],
    lr=0.05
)

print("z0")
print(z0[0,:5])
print("z_ref")
print(z_ref[0,:5])
print("latent distance")
print(torch.norm(z0 - z_ref))

for t in range(SIM_STEPS):
    x0_scaled = state_scaler.transform(obs[0].reshape(1, -1))  #現在の状態を正規化する
    x0 = torch.tensor(x0_scaled, dtype=torch.float32)          #正規化した現在の状態をtorchに変換する
    with torch.no_grad():                                #勾配計算をしない
        z0 = model.encoder(x0)                           #現在の状態を潜在空間に変換
    z0_initial = z0.clone()                          #最初の潜在空間の状態を保存する
    #MPC
    u_seq = torch.zeros(N,4,requires_grad=True)          #味蕾10ステップ分の操作量  仮の制御入力を作る MPCの動作確認
    optimizer = torch.optim.Adam(                        #入力を最適化
        [u_seq],lr=0.05
    )

    for iteration in range(200):                          #50回試行錯誤

        optimizer.zero_grad()

        z = z0.clone()                                   #現在状態からスタート

        cost = 0                                         #評価関数　小さい方がいい

        for k in range(N):                               #未来N(10)ステップ

            u = u_seq[k:k+1]                             #入力取得

            z = (                                        #状態更新　Z(k+1) = Az(k) + Bu(k)そのもの
                z @ A.T
                + u @ B.T
            )
            x_pred = model.decoder(z)
            position_cost = torch.sum((x_pred[:,0:3] - x_ref[:,0:3]) ** 2)  #位置の誤差を計算する
            velocity_cost = torch.sum((x_pred[:,3:6] - x_ref[:,3:6]) ** 2)  #速度の誤差を計算する
            input_cost = torch.sum(u ** 2)  #入力の誤差を計算する
            cost += (                                    #cost計算 小さい方がいい
                position_cost
                + 0.5 * velocity_cost
                + 0.01 * input_cost                  #入力を使いすぎるな
            )

        cost.backward()                                  #costが大きい時はu_seq(入力)をどう変えればいいかを計算　どっち行けばいいか調べる

        optimizer.step()                                 #cost.backwardで得たデータを実際に少し動かす
                                                        #costを小さくするにはこっちの方がいいかも→ではこっちに動かそう　のループ
        with torch.no_grad():
            u_seq[:,0].clamp_(float(u_min_scaled[0]), float(u_max_scaled[0]))                       #入力の制約をかける
            u_seq[:,1].clamp_(float(u_min_scaled[1]), float(u_max_scaled[1]))                       #入力の制約をかける
            u_seq[:,2].clamp_(float(u_min_scaled[2]), float(u_max_scaled[2]))                       #入力の制約をかける
            u_seq[:,3].clamp_(float(u_min_scaled[3]), float(u_max_scaled[3]))                       #入力の制約をかける

    action = input_scaler.inverse_transform(
        u_seq[0].detach().numpy().reshape(1, 4)                  #最初の操作量をnumpyに変換して保存
    )
    print("scaled u")
    print(u_seq[0])
    print("real action")
    print(action)
    obs, reward, terminated, truncated, info = env.step(action) #作った命令書を実行する
    if t == 0:
        print(obs[0])
        print(len(obs[0]))
        print("dimension")
        print(len(obs[0]))
        for i in range(len(obs[0])):
            print(i, obs[0][i])
    distance_real = np.linalg.norm(obs[0][0:3] - np.array([0.0, 0.0, 1.0]))         #目標状態との距離を計算する
    #if distance_real < 0.1:  #目標状態に近づいたら終了
    #    print("Target reached!")
    #    break

    if t % 20 == 0:  #20ステップごとに最適化された操作量を表示す
        print("current real")
        print(obs[0][0:3])
        
        z_test = z0.clone()
        for j in range(3):
            z_test = (
                z_test @ A.T
                + u_seq[j:j+1] @ B.T
            )
            x_test = model.decoder(z_test)
            print("pred step1", j+1, x_test[0,0:3].detach().numpy())
        x_test_real = state_scaler.inverse_transform(x_test.detach().numpy())
        print("pred real", x_test_real[0,0:3])
        print("step=", t, "pos =", obs[0][0:3], "distance =", distance_real,"cost=", cost.item())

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

        print(
            "step",
            k+1,
            "x =",
            x_pred[0,0].item(),
            "y =",
            x_pred[0,1].item(),
            "z =",
            x_pred[0,2].item(),
            "distance =",
            torch.norm(
                x_pred[:,0:3] - x_ref[:,0:3]
            ).item()
        )

print()
print("Optimal first input:")
print(u_seq[0])                                      #最初にするべき4つのモーターの入力