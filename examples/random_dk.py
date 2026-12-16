import torch                                               #PyTorchを使うため テンソル計算
import torch.nn as nn                                      #nn ニュートラルネットワーク作成する
import pandas as pd                                        #pandasを使うため CSVファイルを読み込むため
import matplotlib.pyplot as plt
import joblib                                               #ジョブリブを使うため 並列計算するため
import numpy as np                                           #numpyを使うため 配列計算するため
from sklearn.preprocessing import MinMaxScaler           #データを正規化するため
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

random = pd.read_csv("random_dataset.csv")

dataset = pd.concat([random], ignore_index=True)     #?円軌道と八の字軌道、螺旋上昇軌道と螺旋下降軌道、hover軌道のデータセットを縦方向に結合する

print("range")
print("wx", dataset["x_13"].min(), dataset["x_13"].max())
print("wy", dataset["x_14"].min(), dataset["x_14"].max())
print("wz", dataset["x_15"].min(), dataset["x_15"].max())

print(dataset.shape)                                       #データセットの形状を表示する (サンプル数,列数)
print(dataset.describe())                                  #データセットの統計情報を表示する 平均や標準偏差

x = dataset[[f"x_{i}" for i in range(20)]].values  #状態変数 x(現在の状態)を20次元取得
u = dataset[[f"u_{i}" for i in range(4)]].values  #制御入力 u(モーターの入力)を4次元取得
u1 = dataset[[f"u1_{i}" for i in range(4)]].values  #制御入力 u(モーターの入力)を4次元取得
u2 = dataset[[f"u2_{i}" for i in range(4)]].values  #制御入力 u(モーターの入力)を4次元取得
u3 = dataset[[f"u3_{i}" for i in range(4)]].values  #制御入力 u(モーターの入力)を4次元取得
u4 = dataset[[f"u4_{i}" for i in range(4)]].values  #制御入力 u(モーターの入力)を4次元取得

mask = (
    np.abs(x[:,0]) < 0.1
) & (
    np.abs(x[:,1]) < 0.1
)

print("origin samples")
print(mask.sum())

print("origin ratio")
print(mask.sum()/len(x))
print("dataset size")
print(len(x))

print("origin samples")
print(mask.sum())

print("origin ratio")
print(mask.sum()/len(x))

print("origin z mean")
print(np.mean(x[mask,2]))
idxs = np.where(mask)[0]

print("first 20 origin indices")
print(idxs[:20])

xnext = dataset[[f"xnext_{i}" for i in range(20)]].values  #次の状態変数 x_next(次の状態)を20次元取得
xnext2 = dataset[[f"xnext2_{i}" for i in range(20)]].values  #次の状態変数 x_next(次の状態)を20次元取得
xnext3 = dataset[[f"xnext3_{i}" for i in range(20)]].values  #次の状態変数 x_next(次の状態)を20次元取得
xnext4 = dataset[[f"xnext4_{i}" for i in range(20)]].values  #次の状態変数 x_next(次の状態)を20次元取得
xnext5 = dataset[[f"xnext5_{i}" for i in range(20)]].values  #次の状態変数 x_next(次の状態)を20次元取得

state_scaler = MinMaxScaler(feature_range=(-1, 1))       #状態変数の正規化器を作る
x_scaled = state_scaler.fit_transform(x)                   #?状態変数の大きさを揃えてNNが学習しやすい値にする fit()とtransform()を同時にやっている　fit(平均と標準偏差を計算する) transform(標準化 Xscaled = (x-μ)/σ) つまりやってることは正規化
x_next_scaled = state_scaler.transform(xnext)              #?上と同じように次の状態も変換する　上でfitしているためそのままfitされたものを使って次の状態を出す
x_next2_scaled = state_scaler.transform(xnext2)              #?上と同じように次の状態も変換する　上でfitしているためそのままfitされたものを使って次の状態を出す
x_next3_scaled = state_scaler.transform(xnext3)              #?上と同じように次の状態も変換する　上でfitしているためそのままfitされたものを使って次の状態を出す
x_next4_scaled = state_scaler.transform(xnext4)              #?上と同じように次の状態も変換する　上でfitしているためそのままfitされたものを使って次の状態を出す
x_next5_scaled = state_scaler.transform(xnext5)              #?上と同じように次の状態も変換する　上でfitしているためそのままfitされたものを使って次の状態を出す

input_scaler = MinMaxScaler(feature_range=(-1, 1))         #制御入力の正規化器を作る
u_scaled = input_scaler.fit_transform(u)                   #制御入力(モーター)の正規化器を学習 入力も平均0、分散1にする
u1_scaled = input_scaler.transform(u1)                   #制御入力(モーター)の正規化器を使って変換する
u2_scaled = input_scaler.transform(u2)                   #制御入力(モーター)の正規化器を使って変換する
u3_scaled = input_scaler.transform(u3)                   #制御入力(モーター)の正規化器を使って変換する
u4_scaled = input_scaler.transform(u4)                   #制御入力(モーター)の正規化器を使って変換する

print(x_scaled.mean())                                     #状態変数の平均を表示する
print(x_scaled.std())                                      #状態変数の標準偏差を表示する

class Encoder(nn.Module):                                  #20次元のxを16次元のzに変換するニュートラルネットワーク

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(                          #z=Φ(x)という変換を実行している
            nn.Linear(20,64),                              #20次元→64次元　いろんな特徴量を作って線形になるように飛ばしている
            nn.ReLU(),                                     #非線形性導入  32へ圧縮は窮屈で線形に表現しにくい可能性
            nn.Linear(64,8),                              #64次元から8次元へ圧縮 64次元の情報を重み付きで混ぜて8次元へ写像している 選抜ではなく変換です
        )

    def forward(self, x):                                  #入力xが来たらself.netに通して結果を返す
        return self.net(x) 

class Decoder(nn.Module):                                  #x = φ⁻¹(z)

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(                          #今の状態はzになっているのでxに直す作業
            nn.Linear(8,64),                              #8 → 64 → 20
            nn.ReLU(),
            nn.Linear(64,20),
)

    def forward(self, z):
        return self.net(z)

class DeepKoopman(nn.Module):                              #DKという設計図(クラス) NNを作る

    def __init__(self):                                    #モデルを作った瞬間に実行される部分 model = DeepKoopman()が自動で呼ばれる
        super().__init__()                                 #初期化
                                                                            #model
        self.encoder = Encoder()                           #状態から潜在空間    ├encoder    エンコーダーというクラスからエンコーダーというオブジェクトを作る
        self.decoder = Decoder()                           #その逆             ├decoder
                                                           #あ　　　　　　　　  ├A
        self.A = nn.Linear(8,8, bias=False)              #8×8のA行列  Az   └Bというオブジェクト 入力8次元→出力8次元
        self.B = nn.Linear(4,8, bias=False)               # 4×8行列  Bu   bias = 切片 = false モーター4つの出力

    def forward(self, x, u):                               #実際に予測流れの定義
        z = self.encoder(x)                                #潜在変数生成
        z_next_pred = self.A(z) + self.B(u)                #Zk+1 = Azk + Buk そのもの  z = 8次元  u = 4次元  Koopman理論のエンコーダーとデコーダの間にKの線形システムを挟んだもの
        x_next_pred = self.decoder(z_next_pred)            #元の状態空間へ戻す(デコーダー)
        return x_next_pred, z, z_next_pred                 #x_tensor,u_tensorとして受け取るため

model = DeepKoopman()                                      #設計図から作られたmodel インスタンス self = model Pytorchのモデルとして扱える

#学習の準備？
criterion = nn.MSELoss()                                   #損失関数 平均二乗誤差 MSE = 1/N Σ (y - y^)²   評価系でcritertion(予測値,正解値)でどれだけ外れているか
optimizer = torch.optim.Adam(                              #勾配降下法
    model.parameters(),                                    #モデルをどうやって賢くするかを決める部分
    lr=1e-4,                                                #0.001 一回の更新でどれくらい働くのかを表す
    weight_decay=1e-4                                         #重みの減衰率 0.00001 過学習を防ぐために重みを小さくする
)
x_tensor = torch.tensor(                                   #テンソル化 PyTorchで計算できる形に変換する numpyだとPyTorchには計算できないからTensorに変換する
    x_scaled,                                              #NumPy配列やリストにあるx_scaledを32ビット浮動小数点数に変換
    dtype=torch.float32                                    #32ビット浮動小数点数 1.234という実数を扱いたいから
)
u_tensor = torch.tensor(
    u_scaled,
    dtype=torch.float32
)
u1_tensor = torch.tensor(
    u1_scaled,
    dtype=torch.float32
)
u2_tensor = torch.tensor(
    u2_scaled, 
    dtype=torch.float32
)
u3_tensor = torch.tensor(
    u3_scaled,
    dtype=torch.float32
)
u4_tensor = torch.tensor(
    u4_scaled,
    dtype=torch.float32
)

x_next_tensor = torch.tensor(
    x_next_scaled,
    dtype=torch.float32
)
x_next2_tensor = torch.tensor(
    x_next2_scaled,
    dtype=torch.float32
)
x_next3_tensor = torch.tensor(
    x_next3_scaled,
    dtype=torch.float32
)
x_next4_tensor = torch.tensor(
    x_next4_scaled,
    dtype=torch.float32
)
x_next5_tensor = torch.tensor(
    x_next5_scaled,
    dtype=torch.float32
)

train_dataset = TensorDataset(
    x_tensor,
    u_tensor,
    x_next_tensor,
    u1_tensor,
    u2_tensor,
    u3_tensor,
    u4_tensor,
    x_next2_tensor,
    x_next3_tensor,
    x_next4_tensor,
    x_next5_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

epochs = 500                                                
for epoch in range(epochs):                                #学習ループ 500回学習

    for (
            x_batch,
            u_batch,
            x_next_batch,
            u1_batch,
            u2_batch,
            u3_batch,
            u4_batch,
            x_next2_batch,
            x_next3_batch,
            x_next4_batch,
            x_next5_batch
        ) in train_loader:

            optimizer.zero_grad()

            x_next_pred, z, z_next_pred = model(
                x_batch,
                u_batch
            )

            z_next_true = model.encoder(                       #真の潜在 次の状態xk+1をエンコーダに通すと
                    x_next_batch                                  #Zk+1が得られる
            )
            loss_recon = criterion(                                #再構成損失 Xk+1の予測精度 しっかり次状態を予測できているのかを見る
                x_next_pred,                                       #予測した次状態と
                x_next_batch                                      #本当の次状態の比較
            )
            loss_linear = criterion(                               #線形回帰 Koopman誤差
                z_next_pred,                                       #Az + Buが本当に Zk+1になっているか評価 本当の線形になっているのか
                z_next_true
            )
            z = model.encoder(x_batch)
            x_recon = model.decoder(z)
            loss_ae = criterion(x_recon,x_batch)  #オートエンコーダーの損失を計算する

            A_mat = model.A.weight
            eigvals = torch.linalg.eigvals(A_mat)
            rho = torch.max(torch.abs(eigvals))
            loss_stable = torch.relu(rho - 1.0)**2

            u_list = [u_batch, u1_batch, u2_batch, u3_batch, u4_batch]  #制御入力のリストを作る
            x_next_list = [x_next_batch, x_next2_batch, x_next3_batch, x_next4_batch, x_next5_batch]  #次の状態のリストを作る
            z_roll = z
            loss_pos = torch.mean((x_next_pred[:,0:3] - x_next_batch[:,0:3])**2)  #位置の誤差を計算する
            loss_multi = 0.0
            loss_multi_pos = 0.0
            for i in range(5):  #5ステップ先まで予測する
                z_roll = model.A(z_roll) + model.B(u_list[i])  #次の潜在状態を計算する
                x_roll = model.decoder(z_roll)  #次の状態を元の空間に戻す
                loss_multi += criterion(x_roll, x_next_list[i])  #損失を計算する
                loss_multi_pos += torch.mean((x_roll[:,0:3] - x_next_list[i][:,0:3])**2)
            loss_multi /= 5.0  #平均化する
            loss_multi_pos /= 5.0  #平均化する
            loss = (
                1.0 * loss_ae 
                + 1.0 * loss_recon 
                + 50.0 * loss_linear 
                + 1.0 * loss_stable 
                + 3.0 * loss_multi_pos
                #+ 1.0 * loss_pos
                #+ 5.0 * loss_multi              #予測精度+線形らしさの両方を学習している
            )
            loss.backward()                                        #ここで何百回も学習する 誤差逆伝番法
            optimizer.step()                                       #どんなzならAz + Buで次の状態を予測しやすいか 重みを少しいい方向へ動かす
    if epoch % 100 == 0:                                    #10回に1回表示
        print(
            epoch,                                         #今のepochと誤差
            loss.item()
        )
        
    mse = criterion(                                       #MSEの表示 
        x_next_pred,                                       #予測と実際の平均二乗誤差 その値が小さければ良い方向へ進んでいる
        x_next_batch
    )

A = model.A.weight.detach().numpy()                        #学習された時のKoopman行列を取得
print("A shape =", A.shape)

B = model.B.weight.detach().numpy()
print("B shape =", B.shape)

print("B abs mean")
print(np.mean(np.abs(B)))

print("B abs max")
print(np.max(np.abs(B)))

print("B first rows")
print(B[:5,:])

print("A norm")
print(
    torch.norm(
        model.A.weight
    ).item()
)

print("B norm")
print(
    torch.norm(
        model.B.weight
    ).item()
)

print("A max")
print(torch.max(torch.abs(model.A.weight)).item())

print("B max")
print(torch.max(torch.abs(model.B.weight)).item())

torch.save(                                                #学習済みモデルを保存
    model.state_dict(),
    "deep_koopman_model.pth"
)
joblib.dump(state_scaler, "state_scaler.pkl")              #状態変数の正規化器を保存
joblib.dump(input_scaler, "input_scaler.pkl")              #制御入力の正規化器を保存

print("Model saved")
print("prediction")
print(x_next_pred[0])                                      #予測
print("ground truth")
print(x_next_batch[0])                                    #正解

error = torch.abs(                                         #誤差の計算
    x_next_pred - x_next_batch
)

print(error.mean())                                        #誤差の平均を表示

if epoch % 100 == 0:
    print("MSE =", mse.item())
    print(                                                     #各損失を表示
        epoch,
        "ae:",loss_ae.item(),
        "recon:",loss_recon.item(),                            #次状態予測の精度
        "linear:",loss_linear.item(),                          #どれだけ線形になったのか
        "multi:",loss_multi.item(),
        "stable:",loss_stable.item(),                          #安定性の評価
        "total:",loss.item(),                                  #合計
)

with torch.no_grad():                                      #評価
    z = model.encoder(x_tensor)                                              #潜在変数を計算する
    z_next_true = model.encoder(x_next_tensor)                                      #真の潜在変数を計算する

    A_torch = model.A.weight.detach()
    B_torch = model.B.weight.detach()
    
    z_next_pred = (
        z @ A_torch.T + u_tensor @ B_torch.T
    )
    z_sample = z[0:1]
    u_sample = u_tensor[0:1]

    z_next_nn = (
        model.A(z_sample)
        + model.B(u_sample)
    )

    z_next_manual = (
        z_sample @ A_torch.T
        + u_sample @ B_torch.T
    )

    print("AB check")

    print(
        torch.max(
            torch.abs(
                z_next_nn - z_next_manual
            )
        )
    )
koopman_error = torch.mean(                                #誤差の値が小さければ成功
    torch.abs(z_next_pred - z_next_true)
    )
print("\nLong rollout 20 step")

with torch.no_grad():
    for idx in [0,1000,3000,5000,10000]:
        print("idx =", idx)

        z_roll = model.encoder(x_tensor[idx:idx+1])
        current_x = x_tensor[idx:idx+1]
        for i in range(20):

            u_now = u_tensor[idx+i:idx+i+1]

            z_roll = (
                z_roll @ A_torch.T
                + u_now @ B_torch.T
            )

            x_roll = model.decoder(z_roll)
            true_x = x_tensor[idx+i+1:idx+i+2]
            pos_error = torch.mean(torch.abs(x_roll[:,0:3] - true_x[:,0:3]))
            print("step",i+1,"pos_mae =",pos_error.item())
            print("pred",x_roll[0,0:3])
            print("true",true_x[0,0:3])

print("\nFinal Result")
print("MSE =", mse.item())
print("recon =", loss_recon.item())
print("linear =", loss_linear.item())
print("multi =", loss_multi.item())
print("stable =", loss_stable.item())
print("total =", loss.item())
print("Koopman error =", koopman_error.item())
print("Koopman latent error =", koopman_error.item())
print("latent prediction")
print(z_next_pred[0])
print("latent ground truth")
print(z_next_true[0])

sample_error = torch.mean(
    torch.abs(
        x_next_pred - x_next_batch
    ),
    dim=1
)

print("\nError Statistics")
print("mean =", sample_error.mean().item())
print("min  =", sample_error.min().item())
print("max  =", sample_error.max().item())

print("sample 0 error =", sample_error[0].item())

worst_idx = torch.argmax(sample_error)

print("\nWorst Sample")
print("index =", worst_idx.item())

print("prediction")
print(x_next_pred[worst_idx])

print("ground truth")
print(x_next_batch[worst_idx])

best_idx = torch.argmin(sample_error)

print("\nBest Sample")
print("index =", best_idx.item())

print("prediction")
print(x_next_pred[best_idx])

print("ground truth")
print(x_next_batch[best_idx])

plt.hist(
    sample_error.detach().numpy(),
    bins=50
)

plt.xlabel("Sample MAE")
plt.ylabel("Count")
plt.show()

#print(state_scaler.scale_[0:5])  #状態変数の正規化器のスケールを表示する
#print(input_scaler.scale_[0:5])  #制御入力の正規化器のスケールを表示する
#print(input_scaler.mean_[0:5])  #制御入力の正規化器の平均を表示する

eigvals = np.linalg.eigvals(A)  #Aの固有値を計算する
print("max eigen abs")
print(np.max(np.abs(eigvals)))  #Aの固有値の絶対値の最大値を表示する

print("top 10 eigen abs")
print(np.sort(np.abs(eigvals))[::-1][:10])  #Aの固有値の絶対値の上位10個を表示する

with torch.no_grad():
    x_recon = model.decoder(model.encoder(x_tensor))
    
    pos_mae = torch.mean(torch.abs(x_recon[:,0:3] - x_tensor[:,0:3]))
    print("Position AE MAE")
    print(pos_mae.item())  #オートエンコーダーの平均絶対誤差を表示する
x_recon_real = state_scaler.inverse_transform(x_recon.numpy())
x_real = state_scaler.inverse_transform(x_tensor.numpy())
real_pos_mae = np.mean(np.abs(x_recon_real[:,0:3] - x_real[:,0:3]))
print("REAL Position AE MAE")
print(real_pos_mae)  #オートエンコーダーの平均絶対誤差を表示する
print("Position AE MAE =", pos_mae.item())  #オートエンコーダーの平均絶対誤差を表示する
#print(dataset.columns.tolist())  #データセットの列名を表示する
    
print("u min")
print(np.min(u,axis=0))  #制御入力の最小値を表示する
print("u max")
print(np.max(u,axis=0))  #制御入力の最大値を表示する
print("u mean")
print(np.mean(u,axis=0))  #制御入力の平均値を表示する

print("u speed mean")
print(np.mean(u[:,3]))  #制御入力の速度の平均値を表示する
print("u speed max")
print(np.max(u[:,3]))  #制御入力の速度の最大値を表示する
print("u speed min")
print(np.min(u[:,3]))  #制御入力の速度の最小値を表示する

x_sample = x[0]

x_scaled = state_scaler.transform(
    x_sample.reshape(1,-1)
)

x_tensor_test = torch.tensor(
    x_scaled,
    dtype=torch.float32
)

with torch.no_grad():

    x_recon = model.decoder(
        model.encoder(x_tensor_test)
    )

x_recon_real = state_scaler.inverse_transform(
    x_recon.numpy()
)

print("train sample original")
print(x_sample[0:3])

print("train sample recon")
print(x_recon_real[0,0:3])

print("train sample error")
print(
    np.linalg.norm(
        x_sample[0:3]
        - x_recon_real[0,0:3]
    )
)
for col in ["x_16","x_17","x_18","x_19"]:
    print(col)
    print(dataset[col].describe())

print("u_0")
print(dataset["u_0"].describe())

print("u_1")
print(dataset["u_1"].describe())

print("u_2")
print(dataset["u_2"].describe())

print("u_3")
print(dataset["u_3"].describe())

print("13 14 15")
print(dataset[["x_13","x_14","x_15"]].describe())

errors = []

with torch.no_grad():

    for i in range(len(x_tensor)):

        x_sample = x_tensor[i:i+1]

        recon = model.decoder(
            model.encoder(x_sample)
        )

        recon_real = state_scaler.inverse_transform(
            recon.numpy()
        )

        x_real = state_scaler.inverse_transform(
            x_sample.numpy()
        )

        err = np.linalg.norm(
            x_real[0,0:3]
            - recon_real[0,0:3]
        )

        errors.append(err)

print("AE position error stats")
print("mean =", np.mean(errors))
print("max =", np.max(errors))
print("min =", np.min(errors))
print("95% =", np.percentile(errors,95))

errors = []

with torch.no_grad():

    for i in range(len(x_tensor)):
        x_sample = x_tensor[i:i+1]

        recon = model.decoder(
            model.encoder(x_sample)
        )

        recon_real = state_scaler.inverse_transform(
            recon.numpy()
        )

        x_real = state_scaler.inverse_transform(
            x_sample.numpy()
        )

        err = np.linalg.norm(
            x_real[0,0:3]
            - recon_real[0,0:3]
        )

        errors.append(err)
errors = np.array(errors)

idx = np.argmax(errors)

print("GLOBAL WORST")

print("full state")
print(x[idx])
recon = model.decoder(
    model.encoder(
        x_tensor[idx:idx+1]
    )
)

recon_real = state_scaler.inverse_transform(
    recon.detach().numpy()
)

print("recon")
print(recon_real[0])

print("diff")
print(recon_real[0] - x[idx])

print("index =", idx)

print("error =", errors[idx])

print("position")
print(x[idx][0:3])

print("ALL dataset")
print("mean =", np.mean(errors))
print("max =", np.max(errors))
print("95% =", np.percentile(errors,95))

print("dataset size")
print(len(dataset))

idxs = np.argsort(errors)[-20:]

print("worst 20 samples")

for idx in idxs[::-1]:
    print(
        idx,
        errors[idx],
        x[idx][0:3]
    )

print("dataset size")
print(len(dataset))

print("state dim")
print(x.shape)

print("input dim")
print(u.shape)

print("A contribution")

with torch.no_grad():

    z_sample = z[0:1]

    u_sample = u_tensor[0:1]

    Az = model.A(z_sample)

    Bu = model.B(u_sample)

    print(
        torch.norm(Az).item()
    )

    print(
        torch.norm(Bu).item()
    )

with torch.no_grad():

    z_sample = z[0:1]

    u_zero = torch.zeros_like(u_tensor[0:1])

    u_real = u_tensor[0:1]

    diff = (
        model.B(u_real)
        -
        model.B(u_zero)
    )

    print("Bu effect")
    print(torch.norm(diff).item())

z_sample = z[0:1]

u_zero = torch.zeros_like(u_tensor[0:1])

u_max = torch.tensor(
    [[1,1,1,1]],
    dtype=torch.float32
)

with torch.no_grad():

    print(
        "B(0) norm",
        torch.norm(
            model.B(u_zero)
        ).item()
    )

    print(
        "B(max) norm",
        torch.norm(
            model.B(u_max)
        ).item()
    )
