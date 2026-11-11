import pandas as pd
import numpy as np
import scipy
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from collections import Counter

data = pd.read_csv('aged_data_master.csv')


PR8Data = data['PR8'].dropna().values 
CD8Data = data['CD8'].dropna().values
TNFData = data['TNF-a'].dropna().values
IFNData = data['IFN-1'].dropna().values
MACData = data['MAC'].dropna().values

sampleDaysV = data['Day_v'].dropna().values
sampleDaysE = data['Day_c'].dropna().values
sampleDaysT = data['Day_t'].dropna().values
sampleDaysF = data['Day_f'].dropna().values
sampleDaysM = data['Day_m'].dropna().values

times = np.unique(sampleDaysV)

def M1(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a1, a2, Se):
    U, I, V, M, E, F, T= y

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
M0 =np.mean(data[data['Day_m']==0]['MAC'])
E0 = np.mean(data[data['Day_c']==0]['CD8'])
F0 = np.mean(data[data['Day_f']==0]['IFN-1'])
T0 = np.mean(data[data['Day_t']==0]['TNF-a'])
    
def costFunction1(params1, threshold = 100): #ideally this would be 50, but the model doesnt work well with it'
 
    kf, beta, delta_2, p, bm, km, r, ke,q1,q2, df, bt1, dt,  a1,a2 = params1 #15 free
    delta, c, Sm, dm, de,  bt2,  Se = fixed_params1 
    Y0 = [1e7, 0, 25, M0, E0, F0,  T0]
   
    ODEsol = odeint(M1, Y0, times, args = (kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df,  bt1, dt, bt2,  a1, a2, Se))
    
    

    viralLoad = ODEsol[-times.size:,2]

    dictDaysV = dict(zip(times, viralLoad))
    mapViralLoad = np.array([dictDaysV[day] for day in sampleDaysV])
    dayFreqV = Counter(sampleDaysV)
    mapDayFreqV = np.array([dayFreqV[day] for day in sampleDaysV])
    if np.any(ODEsol[6:,2] > threshold): #virus is cleared by day 9, penalizes solutions that don't at all make that 
        RMSEV = 1000
    else:
        RMSEV = (np.sqrt(np.sum((((mapViralLoad) - (PR8Data))**2)/mapDayFreqV)))/(np.max(PR8Data) -np.min(PR8Data))

    MacLoad = ODEsol[-times.size:,3]

    dictDaysM = dict(zip(times, MacLoad))
    mapMacLoad = np.array([dictDaysM[day] for day in sampleDaysM])
    dayFreqM = Counter(sampleDaysM)
    mapDayFreqM = np.array([dayFreqM[day] for day in sampleDaysM])

    RMSEM = (np.sqrt(np.sum((((mapMacLoad) - (MACData))**2)/mapDayFreqM)))/(np.max(MACData) -np.min(MACData))

    
    ELoad = ODEsol[-times.size:,4]

    dictDaysE = dict(zip(times, ELoad))
    mapELoad = np.array([dictDaysE[day] for day in sampleDaysE])
    dayFreqE = Counter(sampleDaysE)
    mapDayFreqE = np.array([dayFreqE[day] for day in sampleDaysE])

    RMSEE = (np.sqrt(np.sum((((mapELoad) - (CD8Data))**2)/mapDayFreqE)))/(np.max(CD8Data)-np.min(CD8Data))  
    
    FLoad = ODEsol[-times.size:,5]

    dictDaysF = dict(zip(times, FLoad))
    mapFLoad = np.array([dictDaysF[day] for day in sampleDaysF])
    dayFreqF = Counter(sampleDaysF)
    mapDayFreqF = np.array([dayFreqF[day] for day in sampleDaysF])

    RMSEF =  (np.sqrt(np.sum(((mapFLoad - IFNData)**2)/mapDayFreqF)))/(np.max(IFNData)-np.min(IFNData)) 

    TLoad = ODEsol[-times.size:,6]

    dictDaysT = dict(zip(times, TLoad))
    mapTLoad = np.array([dictDaysT[day] for day in sampleDaysT])
    dayFreqT = Counter(sampleDaysT)
    mapDayFreqT = np.array([dayFreqT[day] for day in sampleDaysT])

    RMSET = (np.sqrt(np.sum(((mapTLoad - TNFData)**2)/mapDayFreqT)))/(np.max(TNFData)-np.min(TNFData)) 





    
    
    RMSE = RMSEV  + RMSEE + RMSEF + RMSET  + RMSEM 

    return RMSE
    
fixed_params1 = (2, 20,np.mean(data[data['Day_m']==0]['MAC']), .2,  .012, np.mean(data[data['Day_t']==0]['TNF-a'])/np.mean(data[data['Day_m']==0]['MAC']), np.mean(data[data['Day_c']==0]['CD8'])*.012)

kfBounds = 10, 200 #price
betaBounds = 5e-8, 5e-6#infection rate
delta_2Bounds = 1e-8, 8e-6 #kill rate by t cells
pBounds = 50, 300#viral production
bmBounds = 5e4, 5e5  #Macrophage proliferation
kmBounds = 1e1, 1e3
rBounds = 1e-3, 1e1
keBounds = 2.48e3, 2.48e3 #1e0, 1e7#Tcell half activation constant
qBounds = 1e-2, .5 #Ifn produced by infected cells
qmBounds = 1e-3, .5#.5#IFN produced by macrophagesF
dfBounds = 1, 150#IFN clearance rate

bt1Bounds = 1e-5, 3e-4 # 2e-3, 3#TNF-a production

dtBounds = 300, 700 #100, 500 #TNF-a clearance

a1Bounds = 5.5e-5, 2.2e-2
a2Bounds = 1.5e5, 6e7
bounds1 = [kfBounds, betaBounds, delta_2Bounds, pBounds, bmBounds, kmBounds, rBounds, keBounds, qBounds, qmBounds, dfBounds,  bt1Bounds, dtBounds, a1Bounds, a2Bounds]

optimized1 = differential_evolution(costFunction1,  bounds1, strategy = 'best1bin', maxiter=15000, popsize=25, tol = 0.001, mutation=(0.5,1), recombination = 0.7, workers = -1)
optParams1 = optimized1.x
kf, beta, delta_2, p, bm, km, r, ke,q1, q2, df, bt1,  dt,  a1, a2= optParams1 #15 free
delta, c, Sm, dm, de,  bt2,  Se = fixed_params1

Param_name1 = pd.Series(['kf','beta', 'delta_2', 'p', 'bm', 'km',  'r' , 'ke', 'q1', 'q2', 'df',  'bt1',  'dt','a1', 'a2'])



Fixed_param = pd.Series([ 'delta', 'c' ,'Sm' ,'dm',  'de',  'bt2','Se'])
f_param = pd.DataFrame({'Parameter' : Fixed_param, 'Value' : fixed_params1})
results1 = pd.DataFrame({'Parameter' : Param_name1, 'Value': optParams1})
fit = pd.DataFrame({'NRMSE' : optimized1.fun}, index = [0])
over_all_res = pd.concat([fit, results1, f_param], axis = 0)
over_all_res.to_csv("Param_fit_aged_iM2.csv", index = False)
