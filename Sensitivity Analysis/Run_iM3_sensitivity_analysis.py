import numpy as np
import pandas as pd
import itertools
import time
from scipy.integrate import odeint

#This code is itended to run sensitivity analysis of iM3 with wM2

#defined seperately because these also include fixed parameters, for which the two age groups have seperate values for a few (Sm, Se, de)
Young_Bounds = [[50, 200], [5e-8, 5e-7], [9e-7, 3e-6], [100,300], [1e5, 4.98e5], [8e2, 1e3], [1e-2,1], [2.48e3, 2.48e3], [1e-2, 5e-1], [1e-3, 5e-1], [1,150], [1e-4, 3.0e-4], [300,550], [1.1e5, 6e7], [2,2], [20,20], [3.81e5, 3.81e5], [.2, .2], [.011, .011], [1.85e-5, 1.85e-5],[10412, 10412], [.01, .5], [.01, .5] , [110, 110]]

Aged_Bounds = [[50, 200], [5e-8, 5e-7], [9e-7, 3e-6], [100,300], [1e5, 4.98e5], [8e2, 1e3], [1e-2,1], [2.48e3, 2.48e3], [1e-2, 5e-1], [1e-3, 5e-1], [1,150], [1e-4, 3.0e-4], [300,550], [1.1e5, 6e7], [2,2], [20,20], [2.58e5, 2.58e5], [.2, .2], [.012, .012], [1.85e-5, 1.85e-5],[5729, 5729], [.01, .5], [.01, .5] , [110, 110]]

def M2(y,t, kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw):
    U, I, V, M, E, F, T, W = y

    sum1 = T  + V/(a+V)
    R = F/(kf+F)
    X = T/(kw + T)
    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1- dt*(T - bt2*M)
    dW = 100*e*(1-X) - dw*W
    dydt = [dU, dI, dV, dM, dE, dF, dT, dW]

    return dydt

#definig responses of interest
def model_viral_time(x, times, step_res, Y0, threshold = 10):
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw  = x
    
    t = np.linspace(0, times, times*step_res+1)  
    
    model = odeint(M2, Y0, t, args = (kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw))

    valid_indices = np.where(model[:,2] > threshold)

    virus_time = t[valid_indices]

    return virus_time[-1]

def model_time_peak_inflammation(x, times, step_res, Y0, threshold = 0):
    
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw  = x

    t = np.linspace(0, times, times*step_res+1) 
    
    model = odeint(M2, Y0, t, args = (kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw))

    valid_indices = np.where(model[:,6] > threshold)

    inflammation_time = t[valid_indices]
  

    test = np.arange(1, times*step_res+1, 1) 
    for i in test:
        time1 = i 
        time0 = i-1

        if (model[time1,6] > model[time0, 6]):
                max_day = t[time1]
    return max_day 
def model_peak_inflammation(x, times, step_res, Y0,  threshold = 0):
    
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw  = x
  
    t = np.linspace(0, times, times*step_res+1)  
    
    model = odeint(M2, Y0, t, args = (kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw))

    valid_indices = np.where(model[:,6] > threshold)

    inflammation_time = t[valid_indices]


    test = np.arange(1, times*step_res+1, 1) #same length but integers so it will go through each solution at time points
    max_temp = 0
    for i in test:
        time1 = i 
       

        if (model[time1,6] > model[max_temp, 6]):
                max_temp = time1
    max_day = max_temp
    return model[max_day,6]
def model_weight_minimum_day(x, times, step_res ,Y0 ):
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw  = x
    
    t = np.linspace(0, times, times*step_res+1)  
    
    model = odeint(M2, Y0, t, args = (kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw))

    min_day = t[0]

    test = np.arange(1, times*step_res+1, 1)
    min_temp = 0
    for i in test:
        time1 = i 
      

        if (model[time1,7] < model[min_temp, 7]):
                min_temp = time1
    min_day = t[min_temp]
    return min_day 
def model_weight_minimum(x, times, step_res, Y0):
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw  = x
    
    t = np.linspace(0, times, times*step_res+1) 
    
    model = odeint(M2, Y0, t, args = (kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bt1, dt ,a, delta, c, Sm, dm, de, bt2,  Se, e, dw, kw))


    test = np.arange(1, times*step_res+1, 1) #same length but integers so it will go through each solution at time points
    min_temp = 0
    for i in test:
        time1 = i 
  

        if (model[time1,7] < model[min_temp, 7]):
                min_temp = time1
    min_day = min_temp
    return model[min_day,7] 

SAMPLES = 200

ef Create_Param_Samples(bounds, param_idx, samples):
    #need to sample in log.
    lower, upper = bounds[param_idx]
    #print(lower)
    #print(upper)
    #This prevents numerical errors
    if lower == 0:
        lower = 1e-16
    vals = np.linspace(np.log10(lower),np.log10(upper),samples)
    #print(vals)
    return np.power(10.0,vals)

def Run_OAT_SA(model,responses,SAMPLE_SIZE = 16,additional_response_args=None, age = "young"):
    #estimate will take in the estimate of the model.
    if age == "young":
        Model_bounds = Young_Bounds
    if age == "aged":
        Model_bounds = Aged_Bounds

    #pulling the dataframe, model estimates, and defining Y0
    IR_p = pd.read_csv(f'Param_fit_{age}_iM3.csv')

    AW_p = pd.read_csv(f'Param_fit_{age}_dM2.csv')
    df = pd.read_csv(f'{age}_data_master.csv')
    IRP = IR_p.iloc[1:,2:]
    M0 =np.mean(df[df['Day_m']==0]['MAC'])
    E0 = np.mean(df[df['Day_c']==0]['CD8'])
    F0 = np.mean(df[df['Day_f']==0]['IFN-1'])
    T0 = np.mean(df[df['Day_t']==0]['TNF-a'])
    Y0 = [1e7, 0, 25, M0, E0, F0,  T0, 100]
    
    AWP = AW_p.iloc[1:,2:].astype(float)#pulling just the model params out of the df
    combine = pd.concat([IRP, AWP]) 
    estimate = combine['Value'].values 
  
    var_names =['k_F', 'beta', 'delta_{I_2}', 'p',  'b_M', 'k_M', 'r', 'k_E', 'q_{F_1}','q_{F_2}','delta_F', 'b_{T_1}', 'delta_T', 'a',  'delta_{I_1}',  'c', 'Sm', 'dm', 'delta_E',  'bt2',  'Se',  'e', 'delta_W', 'kw' ]
 
    num_vars = len(var_names)

    response_names = []
    response_dicts = []
    for k,v in responses.items():
        response_names.append(k)
        response_dicts.append(v)




    fixed_params_indices = []
    var_params_indices = []
    for i in range(len(Model_bounds)):
        if Model_bounds[i][0] == Model_bounds[i][1]:
  
            fixed_params_indices.append(i)
        else:
            var_params_indices.append(i)

    used_Model_bounds = [Model_bounds[i] for i in var_params_indices]

    
    used_var_names = [var_names[i] for i in var_params_indices]
    num_used_vars = len(used_var_names)






    for param_idx in var_params_indices:
        # Get sample points across range.
        sample_points = Create_Param_Samples(Model_bounds,param_idx,SAMPLE_SIZE)
        temp = estimate.copy()
        samples = []



        for point in sample_points:
            new = temp.copy()
            new[param_idx]=point
            samples.append(new)


        names = [var_names[param_idx], *response_names]
       
        responses = []

       
        
        for sample in samples:
            response = [sample[param_idx],]
            for idx in range(len(response_names)):
                response.append(response_dicts[idx](sample,19,10, Y0))
            responses.append(response)

        df = pd.DataFrame(data=responses,columns=names)
        
        df.to_csv(f"{age}_{var_names[param_idx]}_iM3_LocalSensitivity.csv")

    
Run_OAT_SA(M2,{'Viral Clearance Time':model_viral_time,'Day of peak Inflammation':model_time_peak_inflammation,'Peak Inflammation':model_peak_inflammation,'Day of Min Weight':model_weight_minimum_day, 'Min Weight reached':model_weight_minimum},SAMPLE_SIZE=SAMPLES, age = "young")
 
    
