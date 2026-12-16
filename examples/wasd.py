import pybullet as p
import time
import numpy as np

from gym_pybullet_drones.envs.VelocityAviary import VelocityAviary

env = VelocityAviary(gui=True,num_drones=1)
obs = env.reset()

while True:
    keys = p.getKeyboardEvents()

    vx = vy = yaw = 0

    vz = 0.5

    if p.B3G_UP_ARROW in keys:
        vx += 10.0
    if p.B3G_DOWN_ARROW in keys:
        vx += -10.0
    if p.B3G_LEFT_ARROW in keys:
        vy += 3.0    
    if p.B3G_RIGHT_ARROW in keys:
        vy += -3.0

    if p.B3G_SPACE in keys:
        vz += 3.0
    

    if p.B3G_SHIFT in keys:
        vz += -2.0

    action = np.array([[vx, vy, vz, vz]])

    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    env.render()

    time.sleep(1./60.)
