from iqbeyond.gridworld import GridWorld
env = GridWorld()
print(env.P.shape, env.R.shape)         
print(env.P.sum(axis=2).min(), env.P.sum(axis=2).max())  
print(env.state_reward().reshape(5, 5)) 
print(env.next_state(20, 3))    
print(env.next_state(20, 1))    
print(env.next_state(4, 2))    

env2 = GridWorld(slip=0.3)
print(env2.P[20, 3][[15, 20, 21]].round(2))