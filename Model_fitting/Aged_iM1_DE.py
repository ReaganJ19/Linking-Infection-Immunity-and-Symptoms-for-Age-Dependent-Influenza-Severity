import pandas as pd
import numpy as np
import scipy
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from collections import Counter
df = pd.read_csv('aged_data_master.csv')

PR8Data = df['PR8'].dropna().values 
CD8Data = df['CD8'].dropna().values
TNFData = df['TNF-a'].dropna().values
IL10Data = df['IL-10'].dropna().values
IFNData = df['IFN-1'].dropna().values
MACData = df['MAC'].dropna().values

sampleDaysV = df['Day_v'].dropna().values
sampleDaysE = df['Day_c'].dropna().values
sampleDaysT = df['Day_t'].dropna().values
sampleDaysIL = df['Day_l'].dropna().values
sampleDaysF = df['Day_f'].dropna().values
sampleDaysM = df['Day_m'].dropna().values

times = np.unique(sampleDaysV)

M0 =np.mean(df[df['Day_m']==0]['MAC'])
E0 = np.mean(df[df['Day_c']==0]['CD8'])
F0 = np.mean(df[df['Day_f']==0]['IFN-1'])
T = np.mean(df[df['Day_t']==0]['TNF-a'])
L0 = np.mean(df[df['Day_l']==0]['IL-10'])

def IL(y,t, kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r, ke, de, q1, q2, df, bl1, kl, dl,bl2, bt1, kt, dt, bt2, a1, a3, Se ):
    U, I, V, M, E, F, T, L = y

    sum1 = a1*Tn + V/(a3+V)#unsure how fixed this should be
    R = F/(kf+F) #keeping this fixed

    dU = -beta*U*V
    dI = beta*U*V - delta*I - delta_2*I*E
    dV = p*I*(1-R) - c*V
    dM = bm*(I)/(km +I) -dm*(M-Sm)
    dE = Se+ r*E*V/(ke+V) - de*E
    dF = q1*I +q2*M -df*F

    dT = bt1*M*sum1*(kt/(kt + L)) - dt*(Tn - bt2*M)
    dL = bl1*M*sum1*(kl/(kl+L)) - dl*(L - bl2*(1-R)*U)

    dydt = [dU, dI, dV, dM, dE, dF, dT, dL]

    return dydt
    
def costFunction1(params1, threshold = 100): #ideally this would be 50, but the model doesnt work well with it'
 
    kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bl1, kl, dl, bt1, kt, dt,a1,  a3 = params1 #15 free
    delta, c, Sm, dm, de, bl2, bt2,  Se = fixed_params1 
    
 
    Y0 = [1e7, 0, 25, M0, E0, F0,  T0, L0]
   
    ODEsol = odeint(IL, Y0, times, args = (kf, beta, delta, delta_2, p, c, Sm, bm, km, dm, r,ke, de, q1, q2, df, bl1, kl, dl,bl2, bt1, kt, dt, bt2, a1, a3, Se))
    
    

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

    
    TLoad = ODEsol[-times.size:,4]

    dictDaysT = dict(zip(times, TLoad))
    mapTLoad = np.array([dictDaysT[day] for day in sampleDaysT])
    dayFreqT = Counter(sampleDaysT)
    mapDayFreqT = np.array([dayFreqT[day] for day in sampleDaysT])

    RMSET = (np.sqrt(np.sum((((mapTLoad) - (CD8Data))**2)/mapDayFreqT)))/(np.max(CD8Data)-np.min(CD8Data))  
    
    FLoad = ODEsol[-times.size:,5]

    dictDaysF = dict(zip(times, FLoad))
    mapFLoad = np.array([dictDaysF[day] for day in sampleDaysF])
    dayFreqF = Counter(sampleDaysF)
    mapDayFreqF = np.array([dayFreqF[day] for day in sampleDaysF])

    RMSEF =  (np.sqrt(np.sum(((mapFLoad - IFNData)**2)/mapDayFreqF)))/(np.max(IFNData)-np.min(IFNData)) 

    TnLoad = ODEsol[-times.size:,6]

    dictDaysTn = dict(zip(times, TnLoad))
    mapTnLoad = np.array([dictDaysTn[day] for day in sampleDaysTn])
    dayFreqTn = Counter(sampleDaysTn)
    mapDayFreqTn = np.array([dayFreqTn[day] for day in sampleDaysTn])

    RMSETn = (np.sqrt(np.sum(((mapTnLoad - TNFData)**2)/mapDayFreqTn)))/(np.max(TNFData)-np.min(TNFData)) 
    
    ILLoad = ODEsol[-times.size:,7]

    dictDaysIL = dict(zip(times, ILLoad))
    mapILLoad = np.array([dictDaysIL[day] for day in sampleDaysIL])
    dayFreqIL = Counter(sampleDaysIL)
    mapDayFreqIL = np.array([dayFreqIL[day] for day in sampleDaysIL])

    RMSEL = (np.sqrt(np.sum(((mapILLoad - IL10Data)**2)/mapDayFreqIL)))/(np.max(IL10Data)-np.min(IL10Data)) 




    
    
    RMSE = RMSEV  + RMSET + RMSEF + RMSETn  + RMSEM +RMSEL

    return RMSE


fixed_params1 = (2, 20,np.mean(df[df['Day_v']==0]['MAC']), .2,  .012,np.mean(df[df['Day_l']==0]['IL-10'])/1e7 , np.mean(df[df['Day_v']==0]['TNF-a'])/np.mean(df[df['Day_v']==0]['MAC']), np.mean(df[df['Day_v']==0]['CD8'])*.012)

kfBounds = 10, 200 
betaBounds = 5e-8, 5e-6#infection rate
delta_2Bounds = 1e-8, 8e-6 #kill rate by t cells
pBounds = 50, 300#viral production
bmBounds = 5e4, 5e5  #Macrophage proliferation
kmBounds = 1e1, 1e3
rBounds = 1e-3, 1e1
keBounds = 2.48e3, 2.48e3 #1e0, 1e7#Tcell half activation constant
qBounds = 1e-2, .5 #Ifn produced by infected cells
qmBounds = 1e-3, .5 #IFN produced by macrophages
dfBounds = 1, 150#IFN clearance rate
bl1Bounds = 2e-2, 3 #Il-10 production
klBounds = 100, 400#half activation constant for IL-10
dlBounds = 1.8, 14#IL-10 clearance rate #price doesnt work for the agedl.
bt1Bounds = 1e-5, 2e-2 #TNF-a production
ktBounds  = 100, 400
dtBounds = 200, 700  #TNF-a clearance
a1Bounds = 1e-3, 1e-1 

a3Bounds = 1.5e5, 6e7
bounds1 = [kfBounds, betaBounds, delta_2Bounds, pBounds, bmBounds, kmBounds, rBounds, keBounds, qBounds, qmBounds, dfBounds, bl1Bounds, klBounds, dlBounds,  bt1Bounds, ktBounds, dtBounds, a1Bounds, a3Bounds]

optimized1 = differential_evolution(costFunction1,  bounds1, strategy = 'best1bin', maxiter=15000, popsize=25, tol = 0.001, mutation=(0.5,1), recombination = 0.7, workers = -1)
optParams1 = optimized1.x
kf, beta, delta_2, p, bm, km, r, ke, q1, q2, df, bl1, kl, dl, bt1, kt, dt,a1,  a3 = optParams1 #15 free
delta, c, Sm, dm, de, bl2, bt2,  Se  = fixed_params1

Param_name1 = pd.Series(['kf','beta', 'delta_2', 'p', 'bm', 'km',  'r' , 'ke', 'q1', 'q2', 'df', 'bl1', 'kl', 'dl', 'bt1', 'kt',  'dt','a1', 'a3'])


Fixed_param = pd.Series([ 'delta', 'c' ,'Sm' ,'dm',  'dt', 'bl2', 'bt2','Se'])

f_param = pd.DataFrame({'Parameter' : Fixed_param, 'Value' : fixed_params1})
results1 = pd.DataFrame({'Parameter' : Param_name1, 'Value': optParams1})
fit = pd.DataFrame({'NRMSE' : optimized1.fun}, index = [0])
over_all_res = pd.concat([fit, results1, f_param], axis = 0)
over_all_res.to_csv("Param_fit_aged_iM1.csv", index = False)
