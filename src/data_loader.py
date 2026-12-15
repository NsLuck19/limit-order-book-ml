import numpy as np

def load_data(filepath):

    data= np.loadtxt(filepath)

    X= data[:40,:].T                     # price and quantities 
    Y= data[-5:,:].T                     # Prediction Targets

    return X, Y