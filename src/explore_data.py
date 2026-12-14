import numpy as np
import matplotlib.pyplot as plt


data= np.loadtxt("data/Train_Dst_NoAuction_DecPre_CF_7.txt")

price_and_quantities= data[:40,:]
prediction_targets= data[-5:,:]   # 149 rows in data, so negative index from -5


X= data[:40,:].T                     # price and quantities 
Y= prediction_targets= data[-5:,:].T # Prediction Targets

# Rows represent observations

print(X.shape)
print(Y.shape)


time_horizons= [1, 2, 3, 5, 10]    # Each corresponds to a column in Y


# In datasets they us: alpha= 0.002, Average future mid-price
# Movements are encoded as: upwards= 1, unchanged= 2, downwards= 3



upwards_proportion = {}
unchanged_proportion= {}
downwards_proportion= {}

for col, k in enumerate(time_horizons):
    obs_k= Y[:,col]

    unique_vals, counts = np.unique(obs_k, return_counts= True)

    p_up= counts[0] / counts.sum()
    p_unchanged= counts[1] / counts.sum()
    p_down= counts[2] / counts.sum()

    upwards_proportion[k]= p_up
    unchanged_proportion[k]= p_unchanged
    downwards_proportion[k]= p_down


print(upwards_proportion)
print(unchanged_proportion)
print(downwards_proportion)


x= np.arange(len(time_horizons))  # x positions of bars
for col, k in enumerate(time_horizons):
    plt.bar(x[col] + 0.2, upwards_proportion[k] * 100, width=0.2, color= "green", label= "Upwards Percentage" if col == 0 else None)
    plt.bar(x[col], unchanged_proportion[k] * 100, width= 0.2, color= "grey", label= "Unchanged Percentage" if col == 0 else None)
    plt.bar(x[col] - 0.2, downwards_proportion[k] * 100, width= 0.2, color= "red", label= "Downwards Percentage" if col == 0 else None)



plt.xticks(x, time_horizons)
plt.xlabel("Time Horizon")
plt.ylabel("Percentage of classification")
plt.legend()
plt.title("Percentage of observations that belong per classification class")

plt.tight_layout()
plt.savefig("figures/class_distribution.png", dpi= 300)

plt.show()
