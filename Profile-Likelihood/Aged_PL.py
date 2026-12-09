
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from collections import Counter
from joblib import Parallel, delayed
import os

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

    # This line counts the number of sample times for each unique time so the correct RMSLE is calculated using the right days
    mapTimeFreqs = [np.array([timeFreqs[i][time] for time in sample_times[i]]) for i in range(n_obs_ODE)]

    # This line adds a small epsilon so that log_10(0) isn't an issue
    eps = 1e-8

    # This line ensures mapped ODE outputs aren't log_10(0)
    map_obs_data = [np.maximum(map_obs_data[i], eps) for i in range(n_obs_ODE)]

    # This line calculates all individual RMSLE (root mean squared log error) for each ODE solution
    RMSLEs = []
    for i in range(n_obs_ODE):
       if np.any(ODEsolution[11:,0] > threshold): #virus is cleared by day 11, making sure de recapitualates that
           rmsle_i  = 1000
       else:
           rmsle_i = (np.sqrt(np.sum((((map_obs_data[i]) - (obs_data[i]))**2)/mapTimeFreqs[i])))/(np.max(obs_data[i]) - np.min(obs_data[i]))
            
       RMSLEs.append(rmsle_i)


    Total_RMSLE = sum(RMSLEs)
    
        
    return Total_RMSLE



def fit_one_point(i, p_val, ODE_model, init_cond, obs_data, sample_times, unique_times, bounds, maxiter, tol):

    # This line pulls out the parameter bounds from the original bounds provided in the argument line
    new_bounds = list(bounds)

    # This line fixes the parameter that the profile likelihood is being obtained for
    new_bounds[i] = p_val, p_val

    # This line calculates the solution to the ODE system with the one fixed parameter and remaining free parameters
    optimized_pl = differential_evolution(
        lambda params: CostFunction(params, ODE_model, init_cond,
                       obs_data, sample_times, unique_times,
                       return_all=False),
        bounds=new_bounds,
        maxiter=maxiter,
        tol=tol)

    return optimized_pl.fun


def DE_profile_likelihood(ODE_model, init_cond, obs_data, sample_times, unique_times, bounds, n_points=10, obs_idx=None, ic_idx=None, params_trans=None, param_names=None, maxiter=9000, tol=1e-5, n_jobs=1):

    # This line calculates the number of parameters to calculate the profile likelihoods for
    n_params = len(bounds)

    # These lines default transformation to be linear unless specified otherwise by the user
    if params_trans is None:
        params_trans = ["linear"] * n_params

    # These lines default the names of parameters to be numerical if a list of parameter names where not provided
    if param_names is None:
        param_names = [f"param_{i+1}" for i in range(n_params)]

    # These lines build the list of all (parameter index, fixed value) pairs.
    # Grid is geometric (evenly spaced per decade) for "log" parameters, linear otherwise.
    tasks = []
    for i in range(n_params):
        param_min, param_max = bounds[i]
        if params_trans[i] == "log":
            param_vals = np.geomspace(param_min, param_max, n_points)
        else:
            param_vals = np.linspace(param_min, param_max, n_points)
        tasks += [(i, p_val) for p_val in param_vals]

    # This line runs all DE fits in parallel (n_jobs at a time); results keep the order of tasks
    errors = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(fit_one_point)(i, p_val, ODE_model, init_cond, obs_data, sample_times, unique_times, bounds, maxiter, tol)
        for i, p_val in tasks)

    # This line stores the parameter names, values, and associated errors in a dataframe for plotting the profile likelihoods
    pl_summary = pd.DataFrame({'Parameter': [param_names[i] for i, _ in tasks],
                               'Value':     [p_val for _, p_val in tasks],
                               'Error':     errors})

    return pl_summary
 
                
data = pd.read_csv('aged_data_master.csv')

delta =2
c = 20
Sm = np.mean(data[data['Day_v']==0]['MAC'])
dm = .2
de = .012
bt2 = np.mean(data[data['Day_t']==0]['TNF-a'])/np.mean(data[data['Day_m']==0]['MAC'])
ke = 2.48e3
 
Se = np.mean(data[data['Day_c']==0]['CD8'])*.012
kw = 110

def ODE_model(y,t, kf, beta, delta_2, p,  bm, km,  r,  q, qm, df,  bt1, dt,   a,  e, dw):

    V,T, F, M,E,W,U,I = y

    sum1 = T + V/(a+V)
    R = F/(kf +F)
    X = T/(kw+T)
    dV = p*I*(1-R) - c*V

    dT = bt1*M*sum1- dt*(T - bt2*M)
    dF = q*I + qm*M - df*F
    dM =  bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dW = 100*e*(1-X) - dw*W
    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E

    dydt = [ dV, dT, dF, dM, dE, dW, dU, dI]
       
    
    return dydt
    
obs_data = observedData_pull(data, ['PR8', 'TNF-a','IFN-1', 'MAC', 'CD8', 'Weight'])
sample_times, unique_times = timeseries_pull(data, ['Day_v','Day_t','Day_f','Day_m','Day_c','Day_w'])




kfBounds = 10, 200 #price
betaBounds = 5e-8, 5e-6#infection rate
delta_2Bounds = 1e-8, 8e-6 #kill rate by t cells
pBounds = 50, 300#viral production
bmBounds = 5e4, 5e5  #Macrophage proliferation
kmBounds = 1e1, 1e3
rBounds = 1e-2, 1
keBounds = 2.48e3, 2.48e3 #1e0, 1e7#Tcell half activation constant
qBounds = 1e-2, .5 #Ifn produced by infected cells
qmBounds = 1e-3, .5#IFN produced by macrophages
dfBounds = 1, 150#IFN clearance rate
bt1Bounds = 1e-5, 3e-4 ##TNF-a production
dtBounds = 300, 600 #TNF-a clearance
aBounds = 1.5e5, 6e7
eBounds = .01,1
dwBounds = .01, 1
bounds = [kfBounds, betaBounds, delta_2Bounds, pBounds, bmBounds, kmBounds, rBounds,  qBounds, qmBounds, dfBounds,  bt1Bounds, dtBounds,  aBounds, eBounds, dwBounds]
Y0 = [25, np.mean(data[data['Day_t']==0]['TNF-a']),np.mean(data[data['Day_f']==0]['IFN-1']),np.mean(data[data['Day_m']==0]['MAC']),np.mean(data[data['Day_c']==0]['CD8']), 100, 1e7, 0]



if __name__ == "__main__":

    # Number of parallel DE runs = CPUs given by Slurm (falls back to 1 when run outside Slurm)
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    param_names  = ['k_F',  'beta', 'delta_{I_2}', 'p',   'b_M',  'k_M',  'r',   'q_{F_1}',   'q_{F_2}',  'delta_F',  'b_{T_1}', 'delta_T',     'a',   'e',   'delta_W']
    params_trans = ['linear', 'log',  'log',     'linear', 'log', 'log', 'log', 'log', 'log', 'log', 'log', 'linear', 'log', 'linear', 'linear']

    pl_data = DE_profile_likelihood(ODE_model, Y0, obs_data, sample_times, unique_times, bounds, n_points=10, params_trans=params_trans, param_names=param_names, maxiter=11000, tol=1e-5, n_jobs=n_cpus)

    pl_data.to_csv("Aged_PL.csv", index = False)
 
