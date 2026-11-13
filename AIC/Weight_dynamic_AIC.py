import pandas as pd
import numpy as np
import scipy as sp
from scipy.integrate import odeint
from collections import Counter

#this is set up for weight models that were attached to the iM3 model not the others

def M1(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se,  l, tau, e, dw):
    U, I, V, M, E, F, T, W, X = y

    sum1 = T + V/(a+V)
    R = F/(kf+F) 

    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1 - dt*(T - bt2*M)
    dW = 100*e/(1+X) - dw*W #flipped so I dont have to redefine it in the loop
    dX = (l*T - X)/tau 
    dydt = [dU, dI, dV, dM, dE, dF, dT, dW, dX]

    return dydt

def M2(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se, e, dw, kw):
    U, I, V, M, E, F, T, W = y

    sum1 = T + V/(a+V)
    R = F/(kf+F) 
    X = T/(kw+T)
    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1 - dt*(T - bt2*M)
    dW = 100*e*(1-X) - dw*W
    dydt = [dU, dI, dV, dM, dE, dF, dT, dW]

    return dydt


def AICc(age, version, save= True):
    data = pd.read_csv(f"{age}_data_master.csv")
    IR_p = pd.read_csv(f"Param_fit_{age}_iM3.csv")
    AW_p = pd.read_csv(f'Param_fit_{age}_{version}.csv')
    IRP = IR_p.iloc[1:,2:]
    IR_values = IRP['Value'].values 
    AWP = AW_p.iloc[1:,2:].astype(float)#pulling just the M1 model params out of the df
    AW_values = AWP['Value'].values 
    
     #caluculating values needed for RSS and

    WData = data['Weight'].dropna().values
    sampleDaysW = data['Day_w'].dropna().values

    M0 =np.mean(data[data['Day_m']==0]['MAC'])
    E0 = np.mean(data[data['Day_c']==0]['CD8'])
    F0 = np.mean(data[data['Day_f']==0]['IFN-1'])
    T0 = np.mean(data[data['Day_t']==0]['TNF-a'])
    W0 = np.mean(data[data['Day_w']==0]['Weight'])

    times = np.unique(sampleDaysW)
    kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se = IR_values
    if version == "wM1":
        Y0 = [1e7, 0, 25, M0, E0, F0, T0, 100, 0]
        fixed_params = 0

        l, tau, e, dw = AW_values
        
        ODESol = odeint(M1, Y0, times, args =(kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se,  l, tau, e, dw))



   
    
    else: 
        Y0 = [1e7, 0, 25, M0, E0, F0,  T0, 100]
        
        fixed_params = 1
        e, dw, k6 = AW_values
        
        ODESol = odeint(M2, Y0, times, args = (kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se, e, dw, k6))
        





    WLoad = ODESol[-times.size:,7]

    dictDaysW = dict(zip(times, WLoad))
    mapWLoad = np.array([dictDaysW[day] for day in sampleDaysW])
    dayFreqW = Counter(sampleDaysW)
    mapDayFreqW = np.array([dayFreqW[day] for day in sampleDaysW])

    WRSS = np.sum((WData - mapWLoad)**2)


    k = len(AW_values) - fixed_params 

    n = len(data['Weight'].dropna())



    AICc = n*np.log(WRSS/n) +2*k*n/(n-k-1)

    res = pd.DataFrame({'Age': [age], "Model": [version], "AICc": AICc})
    res.to_csv("Weight_dynamic_mechanism_AICc.csv", index = False , mode = 'a')
    print(AICc)

AICc("aged", "wM1")
