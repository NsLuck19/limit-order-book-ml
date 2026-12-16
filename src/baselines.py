import numpy as np
from data_loader import load_data
from data_split import chronological_split
from metrics import accuracy
from metrics import recall_for_class

def majority_class(train_y):

    labels, counts= np.unique(train_y, return_counts=True)
    majority= labels[np.argmax(counts)]

    return majority


def majority_predict(majority_label, n_samples):
    return np.full(n_samples, majority_label)


def main():

    X, Y= load_data("data/Train_Dst_NoAuction_DecPre_CF_7.txt")

    X_train, Y_train, X_val, Y_val= chronological_split(X, Y)


    time_horizons= [1, 2, 3, 5, 10]

    


    for col, k in enumerate(time_horizons):

        majority_label= majority_class(Y_train[:, col])

        majority_pred= majority_predict(majority_label, len(Y_val[:,col]))

        accuracy_= accuracy(Y_val[:,col], majority_pred)

        
        print(f"\nStatistics for Time-Horizon k = {k}:")
        print(f"Training majority label: {majority_label}")
        print(f"Validation accuracy    : {accuracy_}")


        recalls= []

        for label in [1, 2, 3]:
                recall= recall_for_class(Y_val[:,col], majority_pred, label)
                print(f"\nRecall for label= {label}: {recall}")
                recalls.append(recall)


        print(f"Mean Recall Value: {np.mean(recalls)}")


    


    


if __name__ == "__main__":
    main()


