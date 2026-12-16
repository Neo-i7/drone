from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary
import numpy as np

env = VelocityAviary(
    gui=True,
    num_drones=1,
    initial_xyzs=np.array([[0,0,1]])
)

obs, info = env.reset()

action = np.array([[1.0, 0.0, 0.0, 5.0]])

for t in range(500):

    obs, reward, terminated, truncated, info = env.step(action)

    if t % 50 == 0:
        print(t, obs[0][0:3])