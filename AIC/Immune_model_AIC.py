import pandas as pd
import numpy as np
import scipy as sp
from scipy.integrate import odeint
from collections import Counter


#input age and model version, this runs for the immune response models only 

def M3(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a, Se):
    U, I, V, M, E, F, T, W = y

    sum1 = T + V/(a+V)
    R = F/(kf+F) 

    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1 - dt*(T - bt2*M)

    
    dydt = [dU, dI, dV, dM, dE, dF,dT]

    return dydt

def M2(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a1, a2, Se):
    U, I, V, M, E, F, T, W = y

    sum1 = a1*T + V/(a2+V)
    R = F/(kf+F) 

    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
    dT = bt1*M*sum1 - dt*(T - bt2*M)

    
    dydt = [dU, dI, dV, dM, dE, dF,dT]

    return dydt


#come back to this one and the iM2
def M1(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df, bl1, kl, dl,bl2, bt1, kt, dt, bt2, a1, a2, Se ):
    U, I, V, M, E, F, T, L = y

    sum1 = a1*T + V/(a2+V)#unsure how fixed this should be
    R = F/(arf+F) #keeping this fixed

    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F
 #uncertain about keeping it like this - helped model but a lot of params
    dTn = bt1*M*sum1*(kt/(kt + L)) - dt*(T - bt2*M)
    dL = bl1*M*sum1*(kl/(kl+L)) - dl*(L - bl2*(1-R)*U)

    dydt = [dU, dI, dV, dM, dE, dF, dT, dL]

    return dydt




def AICc(age, version, save= True):
    data = pd.read_csv(f"{age}_data_master.csv")
    IR_p = pd.read_csv(f"Param_fit_{age}_{version}.csv")
    IRP = IR_p.iloc[1:,2:]
    IR_values = IRP['Value'].values 
     #caluculating values needed for RSS and
    PR8Data = data['PR8'].dropna().values 
    CD8Data = data['CD8'].dropna().values
    TNFData = data['TNF-a'].dropna().values
    IL10Data = data['IL-10'].dropna().values
    IFNData = data['IFN-1'].dropna().values
    MACData = data['MAC'].dropna().values

    sampleDaysV = data['Day_v'].dropna().values
    sampleDaysT = data['Day_c'].dropna().values
    sampleDaysTn = data['Day_t'].dropna().values
    sampleDaysIL = data['Day_l'].dropna().values
    sampleDaysF = data['Day_f'].dropna().values
    sampleDaysM = data['Day_m'].dropna().values

    M0 =np.mean(data[data['Day_m']==0]['MAC'])
    T0 = np.mean(data[data['Day_c']==0]['CD8'])
    F0 = np.mean(data[data['Day_f']==0]['IFN-1'])
    Tn0 = np.mean(data[data['Day_t']==0]['TNF-a'])
    L0 = np.mean(data[data['Day_l']==0]['IL-10'])

    times = np.unique(sampleDaysV)
    if version == "iM1":
        Y0 = [1e7, 0, 25, M0, T0, F0, Tn0, L0]
        fixed_params = ['delta', 'c', 'Sm', 'dm', 'de', 'bl2', 'bt2', 'Se', 'ke']

        kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bl1, kl, dl, bt1, kt, dt,a1,  a2, delta, c, Sm, dm, de, bl2, bt2,  Se = IR_values
        
        ODESol = odeint(M1, Y0, times, args = ( kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df, bl1, kl, dl,bl2, bt1, kt, dt, bt2, a1, a2, Se))

        LLoad = ODESol[-times.size:,7]

        dictDaysL = dict(zip(times, LLoad))
        mapLLoad = np.array([dictDaysL[day] for day in sampleDaysIL])
        dayFreqL = Counter(sampleDaysIL)
        mapDayFreqL = np.array([dayFreqL[day] for day in sampleDaysIL])

        LRSS = np.sum((IL10Data - mapLLoad)**2)

        RSS = LRSS
        cols = ['PR8', 'IFN-1', 'TNF-a', 'IL-10', 'MAC', 'CD8']
   
    
    else: 
        Y0 = [1e7, 0, 25, M0, E0, F0,  T0]
        fixed_params = ['delta', 'c', 'Sm', 'dm', 'de',  'bt2', 'Se', 'ke']
        if version == "iM3"

          kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,a, delta, c, Sm, dm, de,  bt2,  Se = IR_values
        
          ODESol = odeint(M3, Y0, times, args = (kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,a, delta, c, Sm, dm, de,  bt2,  Se)
        
        else:
            kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,a1, a2, delta, c, Sm, dm, de,  bt2,  Se = IR_values
                          
            ODESol = odeint(M2, Y0, times, args = (kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,a1, a2, delta, c, Sm, dm, de,  bt2,  Se)

                            
        RSS = 0 
        cols = ['PR8', 'IFN-1', 'TNF-a',  'MAC', 'CD8']

    viralLoad = ODESol[-times.size:,2]

    dictDaysV = dict(zip(times, viralLoad))
    mapViralLoad = np.array([dictDaysV[day] for day in sampleDaysV])
    dayFreqV = Counter(sampleDaysV)
    mapDayFreqV = np.array([dayFreqV[day] for day in sampleDaysV])

    vRSS = np.sum((PR8Data - mapViralLoad)**2)

    MacLoad = ODESol[-times.size:,3]

    dictDaysM = dict(zip(times, MacLoad))
    mapMacLoad = np.array([dictDaysM[day] for day in sampleDaysM])
    dayFreqM = Counter(sampleDaysM)
    mapDayFreqM = np.array([dayFreqM[day] for day in sampleDaysM])

    mRSS = np.sum((MACData - mapMacLoad)**2)

    TLoad = ODESol[-times.size:,4]

    dictDaysT = dict(zip(times, TLoad))
    mapTLoad = np.array([dictDaysT[day] for day in sampleDaysT])
    dayFreqT = Counter(sampleDaysT)
    mapDayFreqT = np.array([dayFreqT[day] for day in sampleDaysT])

    tRSS = np.sum((CD8Data - mapTLoad)**2)

    FLoad = ODESol[-times.size:,5]

    dictDaysF = dict(zip(times, FLoad))
    mapFLoad = np.array([dictDaysF[day] for day in sampleDaysF])
    dayFreqF = Counter(sampleDaysF)
    mapDayFreqF = np.array([dayFreqF[day] for day in sampleDaysF])

    fRSS = np.sum((IFNData - mapFLoad)**2)




    TnLoad = ODESol[-times.size:,6]

    dictDaysTn = dict(zip(times, TnLoad))
    mapTnLoad = np.array([dictDaysTn[day] for day in sampleDaysTn])
    dayFreqTn = Counter(sampleDaysTn)
    mapDayFreqTn = np.array([dayFreqTn[day] for day in sampleDaysTn])

    tnRSS = np.sum((TNFData - mapTnLoad)**2)

    RSS += (vRSS + mRSS + tRSS + fRSS + tnRSS) 
    k = len(IR_values) - len(fixed_params) 

    n = 0 

    for col in cols:
        n+= len(data[col].dropna())

    AICc = n*np.log(RSS/n) +2*k*n/(n-k-1)

    res = pd.DataFrame({'Age': [age], "Model": [version], "AICc": AICc})
    res.to_csv("Model_AICc.csv", index = False , mode = 'a')
    print(AICc)

  AICc("aged", "iM3")
