import numpy as np
from data_loader import load_data
from data_split import chronological_split
from features import calculate_imbalance
from sklearn.linear_model import LogisticRegression

def predict_up_probability(imbalance, w, b):
    z = w * np.asarray(imbalance) + b

    return 1/ (1 + np.exp(-z))

def predict_up_probability_matrix(X_feat, w, b):
    z = X_feat @ w + b

    return 1/(1 + np.exp(-z))

def compute_gradients(imbalance, y, w, b):
    # y is an array of binary values for each observation, 1 means up whilst 0 meanst not up

    p_up= predict_up_probability(imbalance, w, b)

    difference= p_up - y

    dw= np.mean(imbalance * difference)   # Derivative of Loss with respect to w
    db= np.mean(difference)               # Derivative of loss with respect to b

    return dw, db


def compute_gradients_matrix(X_feat, y, w, b):

    p_up= predict_up_probability_matrix(X_feat, w, b)
    
    error= p_up - np.asarray(y)
    
    dw= (X_feat.T @ error) / len(y)
    db= np.mean(error)           
    
    return dw, db


def fit_logistic_regression(imbalance, y, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000):
    w= 0
    b= 0

    for step in range(max_steps):

        dw, db= compute_gradients(imbalance, y, w, b)

        #print(f"Step {step}, w = {w:.6f}, dw= {dw: .6f} , b = {b:.6f}, db = {db: .6f}")

        if max(abs(dw), abs(db)) < gradient_tolerance:
            break

        w -= learning_rate * dw
        b -= learning_rate * db


    return w, b

def fit_logistic_regression_matrix(X_vec, y, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000):
    w= np.zeros(X_vec.shape[1])
    b= 0
    
    for step in range(max_steps):
    
        dw, db= compute_gradients_matrix(X_vec, y, w, b)
    
        #print(f"Step {step}, w = {w}, dw= {dw} , b = {b:.6f}, db = {db: .6f}")
    
        if max(np.max(abs(dw)), abs(db)) < gradient_tolerance:
            break
    
        w -= learning_rate * dw
        b -= learning_rate * db
    

    return w, b


def mean_log_loss(imbalance, y, w, b):
    z= w * np.asarray(imbalance) + b

    observation_loss= np.logaddexp(0, (1 - 2  * np.asarray(y)) * z )

    return np.mean(observation_loss)

def mean_log_loss_matrix(X_vec, y, w, b):

    z= X_vec @ w + b

    observation_loss= np.logaddexp(0, (1 - 2  * np.asarray(y)) * z )

    return np.mean(observation_loss)


def compare_models(X_train, Y_train, X_val, Y_val, target_col):
    y_train_up= Y_train[:, target_col] == 1
    y_val_up= Y_val[:, target_col] == 1

    lvl_1_train= calculate_imbalance(X_train)
    lvl_2_train= calculate_imbalance(X_train, level= 2)

    lvl_1_val= calculate_imbalance(X_val)
    lvl_2_val= calculate_imbalance(X_val, level= 2)

    train_stack= np.column_stack((lvl_1_train, lvl_2_train))
    val_stack= np.column_stack((lvl_1_val, lvl_2_val))

    reference= LogisticRegression(alpha= 0, solver= "lbfgs", tol=1e-10)
    reference.fit(train_stack, y_train_up)

    p_base= np.mean(y_train_up)
    w_base= np.array([0.0])
    b_base= np.log(p_base/(1 - p_base))

    # Fitted parameters: lvl 1 and level 1 + 2

    w1, b1= fit_logistic_regression_matrix(train_stack[:, :1], y_train_up)
    w_1_2, b_1_2= fit_logistic_regression_matrix(train_stack, y_train_up)

    loss_base= mean_log_loss_matrix(val_stack[:,:1], y_val_up, w_base, b_base)

    lvl_1_loss= mean_log_loss_matrix(val_stack[:,:1], y_val_up, w1, b1)

    lvl_1_and_2_loss= mean_log_loss_matrix(val_stack, y_val_up, w_1_2, b_1_2)

    reference_mean_log_loss= mean_log_loss_matrix(val_stack, y_val_up,reference.coef_[0], reference.intercept_[0])

    print(f"Reference Weights: {reference.coef_[0]}")
    print(f"Reference Log Loss: {reference_mean_log_loss}")

    return loss_base, lvl_1_loss, lvl_1_and_2_loss

def main():

    X, Y= load_data("data/Train_Dst_NoAuction_DecPre_CF_7.txt")
    X_train, Y_train, X_val, Y_val= chronological_split(X, Y)

    # imbalance_train= calculate_imbalance(X_train)
    # imbalance_val= calculate_imbalance(X_val)


    # time_horizons = [1, 2, 3, 5 , 10]

    # for col, k in enumerate(time_horizons):


    #     y_train_up = Y_train[:,col] == 1
    #     y_val_up = Y_val[:,col] == 1

    
    #     # Fitting on training imbalance proxies and labels only

    #     w, b= fit_logistic_regression(imbalance_train, y_train_up, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000)

    #     val_loss= mean_log_loss(imbalance_val, y_val_up, w, b)
    #     training_loss= mean_log_loss(imbalance_train, y_train_up, w, b)

    #     p_base = np.mean(y_train_up)
    #     w_base= 0
    #     b_base= np.log(p_base / (1 - p_base))
        
    #     val_loss_base= mean_log_loss(imbalance_val, y_val_up, w_base, b_base)
    #     train_loss_base= mean_log_loss(imbalance_train, y_train_up, w_base, b_base)

    #     print(f"\nTime-Horizon k = {k} log loss statistics: ")
    #     print(f"Fitted w: {w :.6f}, Fitted b: {b :.6f}")
    #     print(f"\nMean validation log loss: {val_loss : .6f}")
    #     print(f"Baseline mean validation log loss: {val_loss_base : .6f}")
    #     print(f"Validation loss (model - baseline): {val_loss - val_loss_base:+.6f}")


    # # Above shows that k= 2 is of interest, being the only time-horizon where the logistic-regression model beats the baseline 

    # X_train_2, Y_train_2, X_val_2, Y_val_2= chronological_split(X_train, Y_train, train_fraction=0.75)

    # imbalance_train_2= calculate_imbalance(X_train_2)
    # imbalance_val_2= calculate_imbalance(X_val_2)


    # y_train_up_2 = Y_train_2[:,1] == 1
    # y_val_up_2 = Y_val_2[:,1] == 1
    
        
            
    # w2, b2= fit_logistic_regression(imbalance_train_2, y_train_up_2, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000)
    
    # val_loss_2= mean_log_loss(imbalance_val_2, y_val_up_2, w2, b2)
    
    # p_base_2 = np.mean(y_train_up_2)
    # w_base= 0
    # b_base_2= np.log(p_base_2 / (1 - p_base_2))
            
    # val_loss_base_2= mean_log_loss(imbalance_val_2, y_val_up_2, w_base, b_base_2)
    

    

    # print("\nTesting Time-Horizon = 2 further")
    
    # print(f"\nTime-Horizon k = 2 log loss statistics ")
    # print(f"Fitted w: {w2 :.6f}, Fitted b: {b2 :.6f}")
    # print(f"\nMean validation log loss: {val_loss_2 : .6f}")
    # print(f"Baseline mean validation log loss: {val_loss_base_2 : .6f}")
    # print(f"Validation loss (model - baseline): {val_loss_2 - val_loss_base_2:+.6f}")
    
    # Toy data
    # X_vec= np.array([-1, 0, 1]).reshape((3,1))
    # y= [0, 0, 1]
    # w= np.array([0.0])
    # b= 0



    # print(compute_gradients_matrix(X_vec, y, w, b))


    # imbalance_train_matrix= calculate_imbalance(X_train)[:,None]
    # imbalance_val_matrix= calculate_imbalance(X_val)[:, None]

    # y_train_up = Y_train[:,1] == 1
    # y_val_up = Y_val[:,1] == 1


    X_train_2, Y_train_2, X_val_2, Y_val_2= chronological_split(X_train, Y_train, train_fraction=0.75)

    
    # lvl_1_imbalance_train_2= calculate_imbalance(X_train_2)
    # lvl_2_imbalance_train_2= calculate_imbalance(X_train_2, level= 2)

    # lvl_1_imbalance_val_2= calculate_imbalance(X_val_2)
    # lvl_2_imbalance_val_2= calculate_imbalance(X_val_2, level= 2)

    # train_stack_2= np.column_stack((lvl_1_imbalance_train_2, lvl_2_imbalance_train_2))
    # val_stack_2= np.column_stack((lvl_1_imbalance_val_2, lvl_2_imbalance_val_2))


    # y_train_up_2 = Y_train_2[:,1] == 1
    # y_val_up_2 = Y_val_2[:,1] == 1
        
            
                
    # w2, b2= fit_logistic_regression_matrix(train_stack_2, y_train_up_2, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000)

    # val_loss2= mean_log_loss_matrix(val_stack_2, y_val_up_2, w2, b2)

    # print(w2)
    # print(val_loss2)

    # lvl_1_train= calculate_imbalance(X_train)
    # lvl_1_val= calculate_imbalance(X_val)
    
    # lvl_2_train= calculate_imbalance(X_train, level= 2)
    # lvl_2_val= calculate_imbalance(X_val, level= 2)
    
    # train_stack= np.column_stack((lvl_1_train, lvl_2_train))
    # val_stack= np.column_stack((lvl_1_val, lvl_2_val))

    # w, b= fit_logistic_regression_matrix(train_stack, y_train_up, learning_rate= 0.1, gradient_tolerance= 1e-5, max_steps= 1000000)

    # val_loss= mean_log_loss_matrix(val_stack, y_val_up, w, b)


    #print(w)
    #print(val_loss)


    losses= compare_models(X_train, Y_train, X_val, Y_val, target_col= 1)
    print(losses)
    losses_2= compare_models(X_train_2, Y_train_2, X_val_2, Y_val_2, target_col= 1)
    print(losses_2)







       

if __name__ == "__main__":
    main()