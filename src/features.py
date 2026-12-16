import numpy as np

def calculate_imbalance(X, level= 1):
    # Returns the a vector of the order book imbalance at each observation

    offset= 4 * (level - 1)
    best_ask_volumes= X[:, offset + 1]
    best_bid_volumes= X[:, offset + 3]

    denominator_vector = best_ask_volumes + best_bid_volumes

    nan_arr= np.full(denominator_vector.shape, np.nan)

    non_zero= denominator_vector != 0

    nan_arr[non_zero]=  (best_bid_volumes - best_ask_volumes)[non_zero] / denominator_vector[non_zero]
  
    return nan_arr

def calculate_conditional_probabilities(imbalance_vector, movement_prediction_vector, n_bins= 10):

    upward_mask= movement_prediction_vector == 1
    unchanged_mask= movement_prediction_vector == 2
    downward_mask= movement_prediction_vector == 3

    boundaries= np.linspace(-1, 1, n_bins + 1)

    centres= []
    conditional_p_up= []
    conditional_p_unchanged= []
    conditional_p_down= []


    for i in range(n_bins):

        lower= boundaries[i]
        upper= boundaries[i + 1]
        centre= (lower + upper) / 2

        if i < (n_bins - 1):
            bin_mask= (lower <= imbalance_vector) & (imbalance_vector < upper)

        else:
            bin_mask = (lower <= imbalance_vector) & (imbalance_vector <= upper)


        bin_mask_sum= np.sum(bin_mask)

        if bin_mask_sum == 0:
            p_up_given_bin= np.nan
            p_unchanged_given_bin= np.nan
            p_down_given_bin= np.nan

        else:
            p_up_given_bin= np.sum(bin_mask & upward_mask) / bin_mask_sum
            p_unchanged_given_bin= np.sum(bin_mask & unchanged_mask) / bin_mask_sum
            p_down_given_bin= np.sum(bin_mask & downward_mask) / bin_mask_sum

        conditional_p_up.append(p_up_given_bin)
        conditional_p_unchanged.append(p_unchanged_given_bin)
        conditional_p_down.append(p_down_given_bin)
        centres.append(centre)

    return np.asarray(centres), np.asarray(conditional_p_up), np.asarray(conditional_p_unchanged), np.asarray(conditional_p_down)


def main():

    # Testing validity of imbalance function

    X_test = np.array([
    [101, 10, 100, 30],
    [101, 30, 100, 10],
    [101, 20, 100, 20],
    [101,  0, 100,  0]
     ])

    print(calculate_imbalance(X_test))


if __name__ == "__main__":
    main()
