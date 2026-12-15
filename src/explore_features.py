import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_data
from features import calculate_conditional_probabilities
from features import calculate_imbalance



def main():
    X, Y= load_data("data/Train_Dst_NoAuction_DecPre_CF_7.txt") 

    imbalance_vector= calculate_imbalance(X)

    print(imbalance_vector.shape)
    print(imbalance_vector.min())
    print(imbalance_vector.max())
    print(imbalance_vector.mean())
    print(abs(imbalance_vector).mean())
    print(imbalance_vector.std())
    print(np.unique(np.isnan(imbalance_vector)))



    plt.hist(imbalance_vector, bins= 40, density= True)
    plt.ylabel("Probability Density")
    plt.xlabel("Order Book Imbalance Proxy of Observation")
    plt.tight_layout()

    plt.savefig("figures/Imbalance_Distribution.png", dpi= 300)

    plt.show()

    prediction_target_10= Y[:,4]


    _, counts = np.unique(imbalance_vector > 0, return_counts= True)

    No_positive_imbalances= counts[1]
    No_negative_imbalances= counts[0]

    positive_mask= imbalance_vector >= 0
    negative_mask= imbalance_vector < 0

    upward_mask= prediction_target_10 == 1
    unchanged_mask= prediction_target_10 == 2
    downward_mask= prediction_target_10 == 3

    upwards_and_positive_imbalance= np.sum(positive_mask & upward_mask)
    upwards_and_negative_imbalance= np.sum(negative_mask & upward_mask)

 
    p_up_given_positive= (upwards_and_positive_imbalance / np.sum(positive_mask))
    p_up_given_negative= (upwards_and_negative_imbalance / np.sum(negative_mask))


    print(p_up_given_positive)
    print(p_up_given_negative)



# Plotting Mid-Price conditional probability graphs

    time_horizons= [1, 2, 3, 5, 10]

    for col,k in enumerate(time_horizons):

        plt.figure(figsize=(8, 6))
        movement_prediction_vector= Y[:,col]

        centres, p_up, p_unchanged, p_down= calculate_conditional_probabilities(imbalance_vector, movement_prediction_vector)

        plt.plot(centres, p_up, marker= "o", label= "Upwards", color= "green")
        plt.plot(centres, p_unchanged, marker= "o", label= "Unchanged", color= "grey")
        plt.plot(centres, p_down, marker= "o", label= "Downwards", color= "red")

        plt.xlabel("Order-Book Imbalance Proxy")
        plt.ylabel("Conditional Probability")
        plt.ylim(0.1, 0.7)
        plt.title(f"Mid-Price Movement Probability vs Order-Book Imbalance (k= {k})")
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"figures/MidPrice_conditional_probability_k={k}.png", dpi= 300)

        plt.show()
        plt.close()



if __name__ == "__main__":
    main()