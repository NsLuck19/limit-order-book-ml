import numpy as np

def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


def recall_for_class(y_true, y_pred, label):

    true_and_predicted_mask = y_true == y_pred

    actual_class_mask = y_true == label

    if np.sum(actual_class_mask) == 0:
        return np.nan

    else:
        return np.sum(true_and_predicted_mask & actual_class_mask) / np.sum(actual_class_mask)
