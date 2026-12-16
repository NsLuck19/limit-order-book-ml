import numpy as np
from data_loader import load_data

def chronological_split(X, Y, train_fraction= 0.8, purge=10):

    num_observations= X.shape[0]

    split_index= int(num_observations * train_fraction)

    X_train= X[:split_index - purge,:]
    X_val = X[split_index:,:]

    
    Y_train= Y[:split_index - purge,:]
    Y_val = Y[split_index:,:]

    return X_train, Y_train, X_val, Y_val

def main():

    X, Y= load_data("data/Train_Dst_NoAuction_DecPre_CF_7.txt")

    X_train, Y_train, X_val, Y_val= chronological_split(X, Y)

    print(X_train.shape)
    print(X_val.shape)
    print(Y_train.shape)
    print(Y_val.shape)
    



if __name__ == "__main__":
    main()






