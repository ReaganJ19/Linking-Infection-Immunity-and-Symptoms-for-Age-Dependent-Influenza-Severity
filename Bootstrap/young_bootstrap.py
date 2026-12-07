import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from collections import Counter
from joblib import Parallel, delayed
import os

############################################################
# Pulling necessary time-series information for ODE solver #
############################################################

def timeseries_pull(data, time_columns):

    # This raises an error if the column name with times is not specified correctly
    if not isinstance(time_columns, list):
        raise ValueError(f"The column name '{time_columns}' isn't recognized... most likely because it does not match what you have in your dataframe. Double-check the name of the column containing the times :)")

    # These two lines are pulling out all instances of the time data (sampleTimes) and the unique timepoints (uniqueTimes) data
    sampleTimes = [data[col].dropna().values.astype(float) for col in time_columns]
    
    uniqueTimes = [np.unique(col) for col in sampleTimes]
    return sampleTimes, uniqueTimes
def observedData_pull(data, data_columns):

    # This raises an error if the column name(s) with the observed data is not specified correctly
    for col in data_columns:
        if col not in data.columns:
            raise ValueError(f"The column name '{col}' isn't recognized... most likely because it does not match what you have in your dataframe. Double-check the name of the column(s) containing the observed data :)")

    # This line puts all extracted columns into a dictionary that we can later iterate through (to keep things generic)
    obs_data = [data[col].dropna().values.astype(float) for col in data_columns]

    return obs_data
    
def CostFunction(params, ODE_model, init_cond, obs_data, sample_times, unique_times, obs_idx=None, return_all=False, threshold = 100):

    
    # This line sets the initial time point to be 0
    t0 = 0

    # This line gets all unique times from the sample times into a list
    t_ode = np.unique(np.concatenate(sample_times))
    
    # This line solves your ODE system
    ODEsolution = odeint(ODE_model, init_cond, t_ode, args=tuple(params))
    # ODEsolution = odeint(ODE_model, init_cond_use, t_ode, args=tuple(params))

    # This line ensures that, if the system has observed variables for all ODEs, then the code can just index through the length of the obs_data list
    if obs_idx is None:
        obs_idx = list(range(len(obs_data)))

    # Error check!
    # This line makes sure that, if observed variables are missing, the length of the obs_idx argument matches the length of the obs_data list
    if len(obs_idx) != len(obs_data):
        raise ValueError("obs_idx should match obs_data in length :)")

    # This line calculates the number of ODE solutions present WITH data
    n_obs_ODE = len(obs_data)
    
    # This line works through the solved ODE equations and pulls the solutions for each equation
    # NOTE: The order of your solutions for your system of equations will match the same exact order of returned equations specifed in your model (ODE_model)
    ODE_outputs = [dict(zip(t_ode, ODEsolution[:, idx])) for idx in obs_idx]

    # This line maps the model predictions to the correct sample times
    map_obs_data = []
    for i in range(n_obs_ODE):
        mapped = np.array([ODE_outputs[i][time] for time in sample_times[i]])
        map_obs_data.append(mapped)

    # This line counts how many of each unique time point you have
    timeFreqs = []    
    for i in range(n_obs_ODE):
        freq = Counter(sample_times[i])
        timeFreqs.append(freq)

    # This line counts the number of sample times for each unique time so the correct RMSE is calculated using the right days
    mapTimeFreqs = [np.array([timeFreqs[i][time] for time in sample_times[i]]) for i in range(n_obs_ODE)]

    # This line adds a small epsilon so that log_10(0) isn't an issue
    eps = 1e-8

    # This line ensures mapped ODE outputs aren't log_10(0)
    map_obs_data = [np.maximum(map_obs_data[i], eps) for i in range(n_obs_ODE)]

    # This line calculates all individual RMSE (root mean squared log error) for each ODE solution
    RMSEs = []
    for i in range(n_obs_ODE):
       if np.any(ODEsolution[9:,0] > threshold): #virus is cleared by day 9, making sure de recapitualates that
           rmse_i  = 1000
       else:
           rmse_i = (np.sqrt(np.sum((((map_obs_data[i]) - (obs_data[i]))**2)/mapTimeFreqs[i])))/(np.max(obs_data[i]) - np.min(obs_data[i]))
            
       RMSEs.append(rmse_i)


    Total_RMSE = sum(RMSEs)
    
        
    return Total_RMSE
    
def boot_run(b, ODE_model, init_cond, obs_data, sample_times, unique_times, obs_idx, bounds, maxiter, tol, rmse_return):

    # These lines create empty lists to store the bootstrap samples in for running in DE
    obs_b = []
    sampleTime_b = []
    uniqueTime_b = []

    # This for loop creates a bootstrapped sample to then run through DE
    for obs_i, sample_i, unique_i in zip(obs_data, sample_times, unique_times):

        # These lines reshape the data so that bootstrapped samples can be taken from the 
        obs_i = np.asarray(obs_i).reshape(-1)
        sample_i = np.asarray(sample_i).reshape(-1)      
        unique_i = np.asarray(unique_i).reshape(-1) 
                
        obs_boot_i = np.array([np.random.choice(obs_i[sample_i == t_i], size=1) for t_i in sample_i]).flatten()
        # obs_boot_i = np.array([np.random.choice(obs_i[sample_i == t_i], size=1) for t_i in unique_i]).flatten()

        obs_b.append(obs_boot_i)
        sampleTime_b.append(sample_i)
        uniqueTime_b.append(unique_i)
    
    # This line runs the bootstraps through Differential Evolution
    optimized_b = differential_evolution(
        lambda params: CostFunction(params, ODE_model, init_cond,
                                    obs_b, sampleTime_b, uniqueTime_b, obs_idx, 
                                    return_all=False),
        bounds=bounds,
        maxiter=maxiter,
        tol=tol)

    return optimized_b.x

def DE_Generalized(ODE_model, init_cond, obs_data, sample_times, unique_times, bounds, n_boot=0, n_jobs=1, obs_idx=None, rmse_return=False, maxiter=10000, tol=1e-5, plot_cost_hist=False, show_usage=False):


    
        # These lines set up the bootstrapping by creating empty lists and calculating the number of parameters we want to estimate
    bootstrap_loop_results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(boot_run)(b, ODE_model, init_cond, obs_data, sample_times,
                              unique_times, obs_idx, bounds, maxiter, tol, rmse_return)
        for b in range(n_boot))

        # These lines specify the number of parameters that are being estimated and how many bootstrap estimates of each parameter there are (for storing)
    n_params = len(bounds)
    boot_params = np.zeros((n_boot, n_params))

        # This for loop works through the bootstrap results and stores each parameter estimate from each bootstrap in the pre-defined list boot_params
    for b, params_b in enumerate(bootstrap_loop_results):
        boot_params[b, :] = params_b

            
    return (boot_params)
def DE_Results(DE_output, ODE_model, init_cond, unique_times, bounds, ic_idx=None, conf_int=(2.5, 97.5), params_trans=None, param_names=None, show_usage=False):



    # These lines default transformations to be linear unless specified otherwise by the user
    if params_trans is None:
        params_trans = ["linear"] * len(bounds)


    # This line puts the full model parameters into a usable form for computing fitted lines
    bounds_display = []
    for (lo,hi) in bounds:
        bounds_display.append((lo,hi))
        

    # This line makes consistent scientific notation formatting in the 'Parameter Table' output
    bounds_display_final = [f"({lo:.3e}, {hi:.3e})" for lo, hi in bounds_display]
    
    # transformed_params_full = tuple(transformed_params_full)
    if ic_idx is None:
        ic_idx = []

    # This line counts how many initial conditions are being estimated
    n_ic = len(ic_idx)
    

    # These lines pull out the bootstrapping results when n_boot > 0
    end_time = max(np.max(max_time) for max_time in unique_times)
    t_list = np.linspace(0, end_time, 1000)
    optParams_boot = np.asarray(DE_output)
    
    n_boot, n_params = optParams_boot.shape

    params_boot = []


    for b in range(n_boot):
        boot_param_vec = []
        for value_boot in optParams_boot[b]:
            boot_param_vec.append(value_boot)
        params_boot.append(boot_param_vec)
    # # This line puts the bootstrapped model parameters into a usable form for computing fitted lines and confidence intervals
    params_boot = np.asarray(params_boot)



    # These lines compute the upper and lower bounds of the confidence interval for each parameter
    CI_l_params = np.percentile(params_boot, conf_int[0], axis=0)
    CI_u_params = np.percentile(params_boot, conf_int[1], axis=0)


    
    # This line creates a dataframe with all of the results when n_boot > 0
    param_est_data = pd.DataFrame({"Parameter": param_names,
                                 "Lower CI": CI_l_params,
                                 "Upper CI": CI_u_params,
                                 "Parameter Bounds": bounds_display_final})


    # This returns a dictionary with the results when n_boot > 0
    return {"time": t_list,
            "Bootstrap ODE Parameter Estimates": params_boot,
            "Lower CI: Parameters": CI_l_params,
            "Upper CI: Parameters": CI_u_params,
            "Parameter Table": param_est_data}

# ---------------------------------------------------------------------------------#


                
data = pd.read_csv('young_data_master.csv')

delta =2
c = 20
Sm = np.mean(data[data['Day_v']==0]['MAC'])
dm = .2
de = .011
bt2 = np.mean(data[data['Day_t']==0]['TNF-a'])/np.mean(data[data['Day_m']==0]['MAC'])
ke = 2.48e3
 
Se = np.mean(data[data['Day_c']==0]['CD8'])*.011
k6 = 110

def ODE_model(y,t, kf, beta, delta_2, p,  bm, km,  r,  q1, q2, df,  bt1, dt,   a,  e, dw):

    V,T, F, M,E,W,U,I = y

    sum1 = T + V/(a+V)
    R = F/(kf +F)
    X = T/(k6+T)
    dV = p*I*(1-R) - c*V

    dT = bt1*M*sum1- dt*(T - bt2*M)
    dF = q1*I + q2*M - df*F
    dM =  bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dW = 100*e*(1-X) - dw*W
    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E

    dydt = [ dV, dT, dF, dM, dE, dW, dU, dI]
       
    
    return dydt
    
obs_data = observedData_pull(data, ['PR8', 'TNF-a','IFN-1', 'MAC', 'CD8', 'Weight'])
sample_times, unique_times = timeseries_pull(data, ['Day_v','Day_t','Day_f','Day_m','Day_c','Day_w'])




kfBounds = 10, 200 
betaBounds = 5e-8, 5e-6#infection rate
delta_2Bounds = 1e-8, 8e-6 #kill rate by t cells
pBounds = 50, 300#viral production
bmBounds = 5e4, 5e5  #Macrophage proliferation
kmBounds = 1e1, 1e3
rBounds = 1e-3, 1e1
keBounds = 2.48e3, 2.48e3#Tcell half activation constant
qBounds = 1e-2, .5 #Ifn produced by infected cells
qmBounds = 1e-3, .5#IFN produced by macrophages
dfBounds = 1, 150#IFN clearance rate
bt1Bounds = 1e-5, 3e-4 #TNF-a production
dtBounds = 300, 700  #TNF-a clearance
aBounds = 1.5e5, 6e7
eBounds = .01,1
dwBounds = .01, 1
bounds = [kfBounds, betaBounds, delta_2Bounds, pBounds, bmBounds, kmBounds, rBounds,  qBounds, qmBounds, dfBounds,  bt1Bounds, dtBounds,  aBounds, eBounds, dwBounds]
Y0 = [25, np.mean(data[data['Day_t']==0]['TNF-a']),np.mean(data[data['Day_f']==0]['IFN-1']),np.mean(data[data['Day_m']==0]['MAC']),np.mean(data[data['Day_c']==0]['CD8']), 100, 1e7, 0]

output_VI = DE_Generalized(ODE_model,                            # ODE model
                                  Y0,                          # Initial conditions
                                  obs_data,   # Observed data
                                  sample_times,         # Sample times
                                  unique_times,         # Unique times
                                  bounds,                              # Parameter bounds 
                                  n_boot=400,                          # Number of bootstraps-never sure I'm doing enough
                                  n_jobs=os.cpu_count() ,          # Number of CPU processors to use for bootstraps
                                  obs_idx=[0,1,2,3,4,5], #tells you which    # Parameter transformations
                                  rmse_return=True,                  # Return total and individual RMSEs
                                  maxiter=9000,                      # Iterations
                                  tol=1e-5,                           # Error tolerance
                                  plot_cost_hist=False,                # Plots cost hist               # Provides names for each ODE equation
                                  show_usage=False)   
VI_results = DE_Results(output_VI, ODE_model,Y0, unique_times, bounds, # Parameter transformations
                               param_names= ['k_F','beta', 'delta_{I_2}', 'p', 'b_M', 'k_M',  'r' ,  'q_{F_1}', 'q_{F_2}', 'd_F',  'b_{T_1}',  'd_T', 'a', 'e','d_W'],              # Parameter names
                               show_usage=False)  


param_table = pd.DataFrame(VI_results['Parameter Table'])

param_range = pd.DataFrame(VI_results["Bootstrap ODE Parameter Estimates"])
param_range.columns = ['k_F','beta', 'delta_{I_2}', 'p', 'b_M', 'k_M',  'r' ,  'q_{F_1}', 'q_{F_2}', 'd_F',  'b_{T_1}',  'd_T', 'a', 'e','d_W']  
param_range.to_csv('young_param_result.csv', index= False)
param_table.to_csv('young_CI.csv', index = False)
