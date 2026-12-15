import numpy as np
from data_loader import load_data
import matplotlib.pyplot as plt

def calculate_imbalance(X):
    # Returns the a vector of the order book imbalance at each observation

    best_ask_volumes= X[:, 1]
    best_bid_volumes= X[:, 3]

    return (best_bid_volumes - best_ask_volumes) / (best_bid_volumes + best_ask_volumes)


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
plt.xlabel("Order Book Imbalance of Observation")
plt.tight_layout()

#plt.savefig("figures/Imbalance_Distribution.png", dpi= 300)

plt.show()



prediction_target_10= Y[:,4]


_, counts = np.unique(imbalance_vector > 0, return_counts= True)

No_positive_imbalances= counts[1]
No_negative_imbalances= counts[0]

positive_mask= imbalance_vector > 0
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




print("\nLooking at conditional probability across imbalance bins (for k= 10)")

boundaries= np.linspace(-1, 1, 11)

centres= []
conditional_p_up= []
conditional_p_unchanged= []
conditional_p_down= []

for i in range(len(boundaries) - 1):

    print(f"\n Bin {i + 1} information: ")

    lower= boundaries[i]
    upper= boundaries[i + 1]
    centre= (lower + upper) / 2

    if i < (len(boundaries) - 2):
        bin_mask= (lower <= imbalance_vector) & (imbalance_vector < upper)

    else:
        bin_mask = (lower <= imbalance_vector) & (imbalance_vector <= upper)


    bin_mask_sum= np.sum(bin_mask)


    p_up_given_bin= np.sum(bin_mask & upward_mask) / bin_mask_sum
    p_unchanged_given_bin= np.sum(bin_mask & unchanged_mask) / bin_mask_sum
    p_down_given_bin= np.sum(bin_mask & downward_mask) / bin_mask_sum

    print(f"\n Bin centre: {centre}")
    print(f"P(Upwards prediction | Bin {i + 1}): {p_up_given_bin}")
    print(f"P(Unchanged prediction | Bin {i + 1}): {p_unchanged_given_bin}")
    print(f"P(Downwards prediction | Bin {i + 1}): {p_down_given_bin}")

    centres.append(centre)
    conditional_p_up.append(p_up_given_bin)
    conditional_p_unchanged.append(p_unchanged_given_bin)
    conditional_p_down.append(p_down_given_bin)


plt.plot(centres, conditional_p_up, marker= "o", label= "Upward")   
plt.plot(centres, conditional_p_unchanged, marker= "o", label= "Unchanged ")
plt.plot(centres, conditional_p_down, marker= "o", label= "Downward")
plt.xlabel("Order Book Imbalance proxy")
plt.ylabel("Conditional Probability")
plt.title("Mid-Price Movement Probability vs Order-Book Imbalance (k= 10)")
plt.legend()

plt.tight_layout()
plt.savefig("figures/MidPrice_conditional_probability_k=10", dpi= 300)

plt.show()


# Repeated but for k= 1

prediction_target_1= Y[:,0]
upward_mask1= prediction_target_1 == 1
unchanged_mask1= prediction_target_1 == 2
downward_mask1= prediction_target_1 == 3

centres1= []
conditional_p_up1= []
conditional_p_unchanged1= []
conditional_p_down1= []


for i in range(len(boundaries) - 1):

    print(f"\n Bin {i + 1} information: (k = 1)")

    lower= boundaries[i]
    upper= boundaries[i + 1]
    centre= (lower + upper) / 2

    if i < (len(boundaries) - 2):
        bin_mask= (lower <= imbalance_vector) & (imbalance_vector < upper)

    else:
        bin_mask = (lower <= imbalance_vector) & (imbalance_vector <= upper)


    bin_mask_sum= np.sum(bin_mask)


    p_up_given_bin1= np.sum(bin_mask & upward_mask1) / bin_mask_sum
    p_unchanged_given_bin1= np.sum(bin_mask & unchanged_mask1) / bin_mask_sum
    p_down_given_bin1= np.sum(bin_mask & downward_mask1) / bin_mask_sum

    print(f"\n Bin centre: {centre}")
    print(f"P(Upwards prediction | Bin {i + 1}): {p_up_given_bin1}")
    print(f"P(Unchanged prediction | Bin {i + 1}): {p_unchanged_given_bin1}")
    print(f"P(Downwards prediction | Bin {i + 1}): {p_down_given_bin1}")

    conditional_p_up1.append(p_up_given_bin1)
    conditional_p_unchanged1.append(p_unchanged_given_bin1)
    conditional_p_down1.append(p_down_given_bin1)


plt.plot(centres, conditional_p_up1, marker= "o", label= "Upward")   
plt.plot(centres, conditional_p_unchanged1, marker= "o", label= "Unchanged ")
plt.plot(centres, conditional_p_down1, marker= "o", label= "Downward")
plt.xlabel("Order Book Imbalance proxy")
plt.ylabel("Conditional Probability")
plt.title("Mid-Price Movement Probability vs Order-Book Imbalance (k= 1)")
plt.legend()

plt.tight_layout()
plt.savefig("figures/MidPrice_conditional_probability_k=1", dpi= 300)


plt.show()
