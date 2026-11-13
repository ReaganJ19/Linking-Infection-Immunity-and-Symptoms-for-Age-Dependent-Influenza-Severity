import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
params = ['k_F', 'beta', 'delta_{I_2}', 'p',  'b_M', 'k_M', 'r', 'q_{F_1}','q_{F_2}','delta_F', 'b_{T_1}', 'delta_T', 'a',   'e', 'delta_W' ]

OUTCOMES = ['Viral Clearance Time', 'Day of peak Inflammation','Peak Inflammation','Day of Min Weight', 'Min Weight reached']
param_des = ['IFN-I half-saturation constant', 'Rate of infection', 'Rate of infected cell death by CD8$^+$ T cells', 'Viral production ','Macrophage recruitment ', 'Half saturation constant for macrophage recruitment', 'CD8$^+$T cell proliferation', 'Infected cell IFN-I production','Macrophage IFN-I production', 'IFN-I clearance ', r'Macrophage TNF-$\alpha$ production', r'TNF-$\alpha$ clearance','Half saturation for viral inflammatory signal','Energy intake', 'Energy use'] 
param_care = ['delta_{I_2}', 'r', 'b_{T_1}', 'b_M', 'e', 'delta_W']
for param, des in zip(params, param_des):
    df1 = pd.read_csv(f"young_{param}_iM3_LocalSensitivity.csv")
    df2 = pd.read_csv(f"aged_{param}_iM3_LocalSensitivity.csv")
    fig, ax = plt.subplots(5, 1, figsize = (5,20), layout = "constrained")

    #for proper labelling and axis scales where needed
    log_list = ["delta_{I_2}" , "beta", "b_{T_1}", "b_M", 'r']
    delta_list = ["beta","delta_{I_2}" , "delta_F", "delta_W", "delta_T"] #other params with delta in name are fixed so they won't be included in analysis
    for j in range(0, len(OUTCOMES)):
 
        ax[j].plot(df1[param], df1[OUTCOMES[j]], label = 'young')
        
        ax[j].plot(df2[param], df2[OUTCOMES[j]], color = 'deeppink', linestyle = '--', label = 'aged')
        ax[j].set_ylabel(f"{OUTCOMES[j]}", fontsize = 15)

        ax[j].legend()

        if param in log_list:
            
            ax[j].set_xscale('log')
            ax[j].tick_params(axis = 'both', which = "major", labelsize = 12)

        if OUTCOMES[j] != "Peak Inflammation" and OUTCOMES[j] != "Min Weight reached":
            ax[j].set_ylim(-.1, 19.9)
        if OUTCOMES[j] == "Min Weight reached":
            ax[j].set_ylim(0, 102)
        if OUTCOMES[j] == "Peak Inflammation":
            ax[j].set_ylim(1, 400) 
        if j == (len(OUTCOMES) -1):
            if param in delta_list:
                ax[j].set_xlabel(f"$\\{param}$: {des}", fontsize = 15)
      
            else:
                ax[j].set_xlabel(f"${param}$: {des}", fontsize = 15)
   

    plt.savefig(f"{param}_iM3_LocalSensitivityPlot.png") 
    plt.show()
