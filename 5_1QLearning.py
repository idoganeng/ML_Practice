import gymnasium as gym
import random
import numpy as np

environment = gym.make("FrozenLake-v1", is_slippery = False ,render_mode = "ansi")
environment.reset()

nb_states = environment.observation_space.n
nb_actions = environment.action_space.n
qtable = np.zeros((nb_states , nb_actions))

print("Q-table :" ,qtable)

action = environment.action_space.sample()

'''
sol:0
asagi:1
sag:2
yukari:3
'''

# S1 -> (Action 1) -> S2
new_state , reward , done , info , _ = environment.step(action)

# %%

import gymnasium as gym
import random
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

environment = gym.make("FrozenLake-v1", is_slippery = False ,render_mode = "ansi")
environment.reset()

nb_states = environment.observation_space.n
nb_actions = environment.action_space.n
qtable = np.zeros((nb_states , nb_actions))

print("Q-table :" ,qtable)

episodes = 10000
alpha = 0.5 
gamma = 0.9

outcomes = []

# training

for _ in tqdm(range(episodes)):
    state , _ = environment.reset()
    done = False
    
    outcomes.append("Failure")
    
    while not done:
        
        if np.max(qtable[state]) > 0:
            action = np.argmax(qtable[state])
        else:
            action = environment.action_space.sample()
        new_state , reward , done , info , _ = environment.step(action)
        
        
        qtable[state , action] =  qtable[state ,action ] + alpha * (reward + gamma *np.max(qtable[new_state]) - qtable[state ,action ])

        state = new_state
        
        if reward :
            outcomes [-1] ="Success"

print("Qtable After Training : ")
print(qtable)

plt.bar(range(episodes) , outcomes)

# test

episodes = 10000
nb_success = 0


for _ in tqdm(range(episodes)):
    state , _ = environment.reset()
    done = False
    

    
    while not done:
        
        if np.max(qtable[state]) > 0:
            action = np.argmax(qtable[state])
        else:
            action = environment.action_space.sample()
        new_state , reward , done , info , _ = environment.step(action)
        
        state = new_state
        
        nb_success += reward

print("Success Rate : " , 100 * nb_success / episodes)





































