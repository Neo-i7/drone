import numpy as np
import time

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

height = 1.0

INIT_XYZS = np.array([
    [0.0, 0.0, height]
])

env = VelocityAviary(
    gui=True,
    num_drones=1,
    initial_xyzs=INIT_XYZS
)

obs, info = env.reset()

x_history = []
y_history = []

for step in range(1000):

    action = np.array([
        [1.0, 0.0, 0.0, 4.5]
    ])

    obs, reward, terminated, truncated, info = env.step(action)

    pos = obs[0][0:3]

    x_history.append(pos[0])
    y_history.append(pos[1])

    if step % 10 == 0:
        print(
            "step =", step,
            "pos =", pos
        )

    time.sleep(1/60)

    if terminated or truncated:
        break

print()
print("final position")
print(obs[0][0:3])

env.close()