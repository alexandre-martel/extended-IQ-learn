import numpy as np

# First baseline, Behavior cloning
def behavioral_cloning(demos, S, A, smoothing=1e-3):
    
    counts = np.zeros((S, A))
    np.add.at(counts, (demos["s"], demos["a"]), 1.0)   
    counts += smoothing     
                                
    return counts / counts.sum(axis=1, keepdims=True) 