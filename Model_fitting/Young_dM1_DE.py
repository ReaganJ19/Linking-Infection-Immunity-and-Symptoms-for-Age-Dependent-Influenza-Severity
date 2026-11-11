import pandas as pd
import numpy as np
import scipy
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from collections import Counter
data = pd.read_csv('young_data_master.csv')

IR_p = pd.read_csv('Param_fit_young_iM3.csv')
IRP = IR_p.iloc[1:,2:]
IR_values = IRP['Value'].values

WeightData = df['Weight'].dropna().values

sampleDaysW = df['Day_w'].dropna().values

timesW = np.unique(sampleDaysW)

def M1(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se, l, tau, w, dw):
    U, I, V, M, T, F, Tn, X,  W = y

    sum1 = T + V/(a+V)
    R = F/(kf+F) 
 
    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1 - dt*(T - bt2*M)
    dX = (l*Tn - X)/tau 
    dW = 100*w*(1-X) - dw*W
    
    dydt = [dU, dI, dV, dM, dE, dF,dT, dX,  dW]

    return dydt
    
M0 =np.mean(data[data['Day_m']==0]['MAC'])
E0 = np.mean(data[data['Day_c']==0]['CD8'])
F0 = np.mean(data[data['Day_f']==0]['IFN-1'])
T0 = np.mean(data[data['Day_t']==0]['TNF-a'])

def costFunction1(params1): 

    l, tau, w, dw = params1
  
    kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,a, delta, c, Sm, dm, de,  bt2,  Se = IR_values #15 free

    Y0 = [1e7, 0, 25, M0, E0, F0,  T0, 0, 100]
   
    ODEsol = odeint(M1, Y0, timesW, args = (kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se,l, tau, w, dw))
    
    


    WeightLoad = ODEsol[-timesW.size:,8]

    dictDaysW = dict(zip(timesW, WeightLoad))
    mapWeightLoad = np.array([dictDaysW[day] for day in sampleDaysW])
    dayFreqW = Counter(sampleDaysW)
    mapDayFreqW = np.array([dayFreqW[day] for day in sampleDaysW])

    RMSEW = (np.sqrt(np.sum((((mapWeightLoad) - (WeightData))**2)/mapDayFreqW)))/(np.max(WeightData) -np.min(WeightData))
    
    return RMSEW
    
lBounds = 1e-4, 1
tauBounds = .1, 2
wBounds = .01, 1
dwBounds = .01, 1

bounds = [lBounds, tauBounds, wBounds, dwBounds]

optimized1 = differential_evolution(costFunction1, bounds, strategy = 'best1bin', maxiter = 15000, popsize = 25, tol = .001, mutation = (.5, 1), recombination = 0.7)
optparams = optimized1.x

Param_name2 = pd.Series(['l', 'tau', 'w', 'dw'])

result = pd.DataFrame({'Parameter': Param_name2, 'Value': optparams})
fit = pd.DataFrame({'NRMSE': optimized1.fun}, index = [0])

young_weight_param = pd.concat([fit, result], axis = 0)

young_weight_param.to_csv('Param_fit_young_dM1.csv', index = False) 
