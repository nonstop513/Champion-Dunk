import multiprocessing
import numpy as np
import time
import math
import threading
import pandas as pd
import matplotlib.pyplot as plt

# config
window_size = 3
window_size_FG = 4
window_size_FG_super = 6
reel_num = 5

#Bet
payline = 100

#倍數區間
threshold = np.array([0,0.5,1,2,3,4,5,6,7,8,9,10,15,20,25,30,35,40,45,50,60,70,80,90,100
             ,125,150,175,200,225,250,275,300,325,350,375,400,425,450,475,500,600,700,800,
             900,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,9999999],np.float64)

#################################################################################
combo1_weight = np.array([[0,	65,	65,	50,	55],
[2,	2,	4,	3,	7],
[10,	20,	20,	4,	30],
[10,	20,	20,	10,	35],
[20,	20,	20,	36,	45],
[5,	5,	5,	5,	5],
[8,	5,	5,	5,	5],
[5,	5,	5,	5,	5],
[20,	5,	5,	10,	10],
[20,	5,	5,	10,	10],
[20,	5,	3,	10,	10]], np.float64)  # 10M9
  
combo2_weight = np.array([[0,	85,	85,	45,	55],
[3,	2,	4,	3,	3],
[30,	15,	20,	20,	10],
[25,	10,	20,	20,	10],
[35,	0,	0,	0,	0],
[10,	5,	10,	1,	1],
[10,	5,	10,	1,	1],
[10,	5,	10,	1,	1],
[15,	10,	5,	10,	2],
[15,	10,	5,	10,	2],
[15,	10,	5,	10,	2]], np.float64)  # 10M9

combo5_weight = np.array([[0,	40,	45,	36,	35],
[7,	2,	5,	5,	10],
[30,	3,	20,	10,	15],
[30,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[15,	5,	8,	1,	17],
[15,	5,	8,	1,	17],
[15,	5,	8,	1,	17],
[15,	5,	8,	17,	1],
[15,	8,	8,	17,	1],
[15,	5,	8,	17,	1]
], np.float64)  # 10M9

combo10_weight = np.array([[0,	15,	5,	7,	10],
[3,	2,	3,	5,	10],
[3,	0,	0,	0,	0],
[5,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[23,	3,	4,	15,	15],
[10,	27,	12,	19,	15],
[3,	3,	26,	3,	8],
[29,	1,	3,	19,	15],
[3,	35,	5,	20,	20],
[3,	2,	35,	1,	5]
], np.float64)  # 10M9

combo26_weight = np.array([[0,	0,	0,	3,	3],
[3,	2,	2,	2,	3],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[22,	1,	0,	1,	4],
[0,	33,	1,	1,	4],
[1,	0,	28,	1,	4],
[23,	1,	0,	4,	1],
[0,	34,	1,	4,	1],
[1,	0,	30,	4,	1]], np.float64)  # 10M9

temp = pd.DataFrame(combo1_weight)
temp.to_excel('combo_weight/'+'combo1_weight.xlsx',index=False)
temp = pd.DataFrame(combo2_weight)
temp.to_excel('combo_weight/'+'combo2_weight.xlsx',index=False)
temp = pd.DataFrame(combo5_weight)
temp.to_excel('combo_weight/'+'combo5_weight.xlsx',index=False)
temp = pd.DataFrame(combo10_weight)
temp.to_excel('combo_weight/'+'combo10_weight.xlsx',index=False)
temp = pd.DataFrame(combo26_weight)
temp.to_excel('combo_weight/'+'combo26_weight.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_special = np.array([[0,	65,	65,	50,	55],
[1,	1,	1,	1,	1],
[10,	20,	20,	4,	30],
[10,	20,	20,	10,	35],
[20,	20,	20,	36,	45],
[5,	5,	5,	5,	5],
[8,	5,	5,	5,	5],
[5,	5,	5,	5,	5],
[20,	5,	5,	10,	10],
[20,	5,	5,	10,	10],
[20,	5,	3,	10,	10]
], np.float64)  # 10M9

combo2_weight_FG_special = np.array([[0,	85,	85,	45,	55],
[1,	1,	1,	1,	1],
[30,	15,	20,	20,	10],
[25,	10,	20,	20,	10],
[35,	0,	0,	0,	0],
[10,	5,	10,	1,	1],
[10,	5,	10,	1,	1],
[10,	5,	10,	1,	1],
[15,	10,	5,	10,	2],
[15,	10,	5,	10,	2],
[15,	10,	5,	10,	2]
], np.float64)  # 10M9


combo5_weight_FG_special = np.array([[0,	40,	45,	36,	35],
[1,	1,	1,	1,	1],
[30,	3,	20,	10,	15],
[30,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[15,	5,	8,	1,	17],
[15,	5,	8,	1,	17],
[15,	5,	8,	1,	17],
[15,	5,	8,	17,	1],
[15,	8,	8,	17,	1],
[15,	5,	8,	17,	1]
], np.float64)  # 10M9



combo10_weight_FG_special = np.array([[0,	32,	27,	19,	24],
[1,	1,	1,	1,	1],
[30,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[10,	8,	6,	1,	0],
[15,	2,	7,	1,	4],
[15,	5,	1,	1,	6],
[10,	7,	7,	3,	5],
[10,	0,	7,	3,	5],
[10,	7,	0,	3,	5]], np.float64)  # 10M9


combo26_weight_FG_special = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[5,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[23,	3,	4,	15,	15],
[2,	27,	1,	19,	15],
[1,	1,	26,	1,	5],
[29,	1,	3,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]], np.float64)  # 10M9


temp = pd.DataFrame(combo1_weight_FG_special)
temp.to_excel('combo_weight/'+'combo1_weight_FG_special.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_special)
temp.to_excel('combo_weight/'+'combo2_weight_FG_special.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_special)
temp.to_excel('combo_weight/'+'combo5_weight_FG_special.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_special)
temp.to_excel('combo_weight/'+'combo10_weight_FG_special.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_special)
temp.to_excel('combo_weight/'+'combo26_weight_FG_special.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_high = np.array([[0,	48,	48,	14,	0],
[1,	1,	1,	1,	1],
[3,	3,	3,	4,	3],
[18,	8,	8,	10,	12],
[25,	15,	15,	36,	60],
[34,	30,	26,	0,	110],
[27,	21,	24,	10,	110],
[26,	24,	23,	10,	110],
[11,	17,	10,	132,	10],
[16,	11,	17,	122,	10],
[17,	14,	16,	122,	10]], np.float64)  # 10M9

combo2_weight_FG_high = np.array([[0,	60,	60,	41,	41],
[1,	1,	1,	1,	1],
[15,	15,	1,	15,	0],
[15,	4,	15,	15,	5],
[35,	0,	0,	0,	0],
[10,	20,	25,	1,	25],
[20,	18,	25,	1,	25],
[25,	20,	20,	1,	25],
[15,	10,	15,	20,	6],
[15,	10,	15,	20,	6],
[15,	10,	15,	20,	6]], np.float64)  # 10M9

combo5_weight_FG_high = np.array([[0,	20,	27,	21,	25],
[1,	1,	1,	1,	1],
[2,	3,	10,	10,	15],
[30,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[22,	1,	2,	1,	17],
[1,	19,	2,	1,	17],
[1,	1,	10,	1,	17],
[4,	2,	1,	17,	1],
[4,	14,	1,	17,	1],
[4,	2,	10,	17,	1]], np.float64)  # 10M9

combo10_weight_FG_high = np.array([[0,	22,	27,	19,	24],
[1,	1,	1,	1,	1],
[20,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[10,	8,	6,	1,	0],
[15,	2,	7,	1,	4],
[15,	5,	1,	1,	6],
[0,	7,	7,	12,	8],
[10,	0,	7,	12,	8],
[10,	7,	0,	12,	8]], np.float64)  # 10M9

combo26_weight_FG_high = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[5,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[23,	3,	4,	15,	15],
[2,	27,	1,	19,	15],
[1,	1,	26,	1,	5],
[29,	1,	3,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]], np.float64)

temp = pd.DataFrame(combo1_weight_FG_high)
temp.to_excel('combo_weight/'+'combo1_weight_FG_high.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_high)
temp.to_excel('combo_weight/'+'combo2_weight_FG_high.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_high)
temp.to_excel('combo_weight/'+'combo5_weight_FG_high.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_high)
temp.to_excel('combo_weight/'+'combo10_weight_FG_high.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_high)
temp.to_excel('combo_weight/'+'combo26_weight_FG_high.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_mid = np.array([[0,	24,	48,	14,	0],
[1,	1,	1,	1,	1],
[3,	3,	3,	4,	3],
[18,	8,	8,	10,	12],
[25,	15,	15,	36,	60],
[34,	30,	26,	0,	110],
[27,	21,	24,	10,	110],
[26,	24,	23,	10,	110],
[11,	25,	10,	132,	10],
[16,	38,	17,	122,	10],
[17,	26,	16,	122,	10]], np.float64)  # 10M9

combo2_weight_FG_mid = np.array([[0,	40,	15,	26,	1],
[2,	2,	2,	2,	2],
[0,	1,	1,	1,	0],
[4,	4,	10,	4,	5],
[26,	0,	0,	0,	0],
[10,	20,	25,	1,	54],
[30,	18,	25,	1,	54],
[25,	20,	20,	1,	54],
[48,	33,	15,	59,	6],
[30,	30,	15,	59,	6],
[30,	33,	15,	59,	6]], np.float64)  # 10M9

combo5_weight_FG_mid = np.array([[0,	10,	7,	3,	1],
[2,	2,	2,	3,	3],
[2,	3,	0,	4,	0],
[3,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[22,	0,	2,	1,	17],
[1,	19,	0,	1,	17],
[1,	0,	35,	1,	17],
[24,	2,	1,	17,	1],
[4,	14,	1,	17,	1],
[4,	2,	35,	17,	1]], np.float64)  # 10M9

combo10_weight_FG_mid = np.array([[0,	6,	6,	1,	0],
[1,	1,	1,	1,	1],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[0,	8,	6,	1,	0],
[23,	0,	7,	1,	4],
[24,	5,	0,	1,	6],
[0,	7,	7,	12,	8],
[29,	0,	7,	12,	8],
[29,	7,	0,	12,	8]], np.float64)  # 10M9

combo26_weight_FG_mid = np.array([[0,	0,	0,	3,	3],
[3,	1,	2,	2,	3],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[23,	1,	0,	15,	15],
[0,	27,	1,	19,	15],
[1,	0,	26,	1,	5],
[29,	1,	0,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]], np.float64)  # 10M9

temp = pd.DataFrame(combo1_weight_FG_mid)
temp.to_excel('combo_weight/'+'combo1_weight_FG_mid.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_mid)
temp.to_excel('combo_weight/'+'combo2_weight_FG_mid.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_mid)
temp.to_excel('combo_weight/'+'combo5_weight_FG_mid.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_mid)
temp.to_excel('combo_weight/'+'combo10_weight_FG_mid.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_mid)
temp.to_excel('combo_weight/'+'combo26_weight_FG_mid.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_low = np.array([[0,	48,	48,	14,	0],
[5,	5,	5,	1,	1],
[3,	3,	3,	4,	3],
[18,	8,	8,	10,	12],
[25,	15,	15,	36,	60],
[34,	30,	26,	0,	110],
[27,	21,	24,	10,	110],
[26,	24,	23,	10,	110],
[11,	17,	10,	132,	10],
[16,	11,	17,	122,	10],
[17,	14,	16,	122,	10]], np.float64)  # 10M9

combo2_weight_FG_low = np.array([[0,	60,	60,	6,	1],
[3,	3,	3,	2,	2],
[0,	1,	1,	1,	0],
[4,	4,	10,	4,	5],
[26,	0,	0,	0,	0],
[10,	20,	25,	1,	54],
[30,	18,	25,	1,	54],
[25,	20,	20,	1,	54],
[48,	33,	40,	59,	6],
[30,	30,	40,	59,	6],
[30,	33,	34,	59,	6]], np.float64)  # 10M9

combo5_weight_FG_low = np.array([[0,	20,	19,	3,	1],
[2,	2,	2,	3,	3],
[2,	3,	0,	4,	0],
[3,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[22,	1,	2,	1,	17],
[1,	19,	2,	1,	17],
[1,	1,	35,	1,	17],
[24,	2,	1,	17,	1],
[4,	14,	1,	17,	1],
[4,	2,	35,	17,	1]], np.float64)  # 10M9

combo10_weight_FG_low = np.array([[0,	21,	19,	9,	0],
[1,	1,	1,	1,	1],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[0,	8,	6,	1,	0],
[23,	0,	7,	1,	4],
[24,	5,	0,	1,	6],
[0,	7,	7,	12,	8],
[29,	0,	7,	12,	8],
[29,	7,	0,	12,	8]], np.float64)  # 10M9

combo26_weight_FG_low = np.array([[0,	0,	0,	3,	3],
[3,	1,	2,	2,	3],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[23,	1,	0,	15,	15],
[0,	27,	1,	19,	15],
[1,	0,	26,	1,	5],
[29,	1,	0,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]], np.float64)  # 10M9

temp = pd.DataFrame(combo1_weight_FG_low)
temp.to_excel('combo_weight/'+'combo1_weight_FG_low.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_low)
temp.to_excel('combo_weight/'+'combo2_weight_FG_low.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_low)
temp.to_excel('combo_weight/'+'combo5_weight_FG_low.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_low)
temp.to_excel('combo_weight/'+'combo10_weight_FG_low.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_low)
temp.to_excel('combo_weight/'+'combo26_weight_FG_low.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_special_s = np.array([[0,	20,	20,	14,	0],
[1,	1,	1,	1,	1],
[3,	3,	3,	4,	3],
[18,	8,	8,	10,	12],
[25,	15,	15,	36,	60],
[34,	30,	26,	0,	110],
[27,	21,	24,	10,	110],
[26,	24,	23,	10,	110],
[11,	17,	10,	132,	10],
[16,	11,	17,	122,	10],
[17,	14,	16,	122,	10]
], np.float64)  # 10M9

combo2_weight_FG_special_s = np.array([[0,	60,	60,	41,	41],
[1,	1,	1,	1,	1],
[15,	15,	1,	15,	0],
[15,	4,	15,	15,	5],
[35,	0,	0,	0,	0],
[10,	20,	25,	1,	25],
[20,	18,	25,	1,	25],
[25,	20,	20,	1,	25],
[15,	10,	15,	20,	6],
[15,	10,	15,	20,	6],
[15,	10,	15,	20,	6]
], np.float64)  # 10M9


combo5_weight_FG_special_s = np.array([[0,	20,	27,	21,	25],
[1,	1,	1,	1,	1],
[2,	3,	10,	10,	15],
[30,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[22,	1,	2,	1,	17],
[1,	19,	2,	1,	17],
[1,	1,	10,	1,	17],
[4,	2,	1,	17,	1],
[4,	14,	1,	17,	1],
[4,	2,	10,	17,	1]
], np.float64)  # 10M9

combo10_weight_FG_special_s = np.array([[0,	22,	27,	19,	24],
[0,	0,	0,	0,	0],
[5,	0,	0,	0,	0],
[10,	0,	0,	0,	0],
[20,	0,	0,	0,	0],
[10,	8,	6,	1,	0],
[15,	2,	7,	1,	4],
[15,	5,	1,	1,	6],
[0,	7,	7,	12,	8],
[10,	0,	7,	12,	8],
[10,	7,	0,	12,	8]
], np.float64)  # 10M9


combo26_weight_FG_special_s = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[5,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[23,	3,	4,	15,	15],
[2,	27,	1,	19,	15],
[1,	1,	26,	1,	5],
[29,	1,	3,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]
], np.float64)  # 10M9


temp = pd.DataFrame(combo1_weight_FG_special_s)
temp.to_excel('combo_weight/'+'combo1_weight_FG_special_s.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_special_s)
temp.to_excel('combo_weight/'+'combo2_weight_FG_special_s.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_special_s)
temp.to_excel('combo_weight/'+'combo5_weight_FG_special_s.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_special_s)
temp.to_excel('combo_weight/'+'combo10_weight_FG_special_s.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_special_s)
temp.to_excel('combo_weight/'+'combo26_weight_FG_special_s.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_high_s = np.array([[0,	24,	48,	14,	0],
[1,	1,	1,	1,	1],
[3,	3,	3,	4,	3],
[18,	8,	8,	10,	12],
[25,	15,	15,	36,	60],
[34,	30,	26,	0,	110],
[27,	21,	24,	10,	110],
[26,	24,	23,	10,	110],
[11,	25,	10,	132,	10],
[16,	38,	17,	122,	10],
[17,	26,	16,	122,	10]
], np.float64)  # 10M9

combo2_weight_FG_high_s = np.array([[0,	40,	15,	26,	1],
[1,	1,	1,	1,	1],
[0,	1,	1,	1,	0],
[4,	4,	10,	4,	5],
[26,	0,	0,	0,	0],
[10,	20,	25,	1,	54],
[30,	18,	25,	1,	54],
[25,	20,	20,	1,	54],
[48,	33,	15,	59,	6],
[30,	30,	15,	59,	6],
[30,	33,	15,	59,	6]
], np.float64)  # 10M9

combo5_weight_FG_high_s = np.array([[0,	10,	7,	3,	1],
[0,	0,	0,	0,	0],
[2,	3,	0,	4,	0],
[3,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[22,	0,	2,	1,	17],
[1,	19,	0,	1,	17],
[1,	0,	35,	1,	17],
[24,	2,	1,	17,	1],
[4,	14,	1,	17,	1],
[4,	2,	35,	17,	1]
], np.float64)  # 10M9

combo10_weight_FG_high_s = np.array([[0,	6,	6,	1,	0],
[0,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[0,	8,	6,	1,	0],
[23,	0,	7,	1,	4],
[24,	5,	0,	1,	6],
[0,	7,	7,	12,	8],
[29,	0,	7,	12,	8],
[29,	7,	0,	12,	8]
], np.float64)  # 10M9

combo26_weight_FG_high_s = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[23,	1,	0,	15,	15],
[0,	27,	1,	19,	15],
[1,	0,	26,	1,	5],
[29,	1,	0,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]
], np.float64)

temp = pd.DataFrame(combo1_weight_FG_high_s)
temp.to_excel('combo_weight/'+'combo1_weight_FG_high_s.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_high_s)
temp.to_excel('combo_weight/'+'combo2_weight_FG_high_s.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_high_s)
temp.to_excel('combo_weight/'+'combo5_weight_FG_high_s.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_high_s)
temp.to_excel('combo_weight/'+'combo10_weight_FG_high_s.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_high_s)
temp.to_excel('combo_weight/'+'combo26_weight_FG_high_s.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_mid_s = np.array([[0,	288,	288,	84,	0],
[1,	1,	1,	1,	1],
[18,	18,	18,	24,	18],
[108,	48,	48,	60,	72],
[150,	90,	90,	216,	360],
[204,	180,	156,	0,	660],
[162,	126,	144,	60,	660],
[156,	144,	138,	60,	660],
[66,	102,	60,	792,	60],
[96,	66,	102,	732,	60],
[102,	84,	96,	732,	60]
], np.float64)  # 10M9

combo2_weight_FG_mid_s = np.array([[0,	90,	75,	30,	3],
[1,	0,	1,	0,	1],
[0,	3,	3,	3,	0],
[18,	12,	30,	12,	15],
[60,	0,	0,	0,	0],
[30,	60,	75,	3,	162],
[100,	54,	75,	3,	162],
[75,	60,	60,	3,	162],
[144,	99,	120,	177,	18],
[90,	90,	120,	177,	18],
[90,	99,	102,	177,	18]
], np.float64)  # 10M9

combo5_weight_FG_mid_s = np.array([[0,	10,	9,	3,	1],
[0,	0,	0,	0,	0],
[2,	3,	0,	4,	0],
[5,	0,	0,	0,	0],
[10,	0,	0,	0,	0],
[22,	1,	2,	1,	17],
[5,	19,	30,	1,	17],
[1,	30,	35,	1,	17],
[24,	25,	1,	17,	1],
[1,	14,	28,	17,	1],
[4,	2,	35,	17,	1]
], np.float64)  # 10M9

combo10_weight_FG_mid_s = np.array([[0,	11,	9,	6,	0],
[0,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[0,	8,	6,	1,	0],
[23,	0,	7,	1,	4],
[24,	5,	0,	1,	6],
[0,	7,	7,	12,	8],
[29,	0,	7,	12,	8],
[29,	7,	0,	12,	8]
], np.float64)  # 10M9

combo26_weight_FG_mid_s = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[23,	1,	0,	15,	15],
[0,	27,	1,	19,	15],
[1,	0,	26,	1,	5],
[29,	1,	0,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]
], np.float64)  # 10M9

temp = pd.DataFrame(combo1_weight_FG_mid_s)
temp.to_excel('combo_weight/'+'combo1_weight_FG_mid_s.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_mid_s)
temp.to_excel('combo_weight/'+'combo2_weight_FG_mid_s.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_mid_s)
temp.to_excel('combo_weight/'+'combo5_weight_FG_mid_s.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_mid_s)
temp.to_excel('combo_weight/'+'combo10_weight_FG_mid_s.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_mid_s)
temp.to_excel('combo_weight/'+'combo26_weight_FG_mid_s.xlsx',index=False)

#################################################################################
#%%
combo1_weight_FG_low_s = np.array([[0,	10,	15,	14,	0],
[2,	2,	2,	1,	1],
[3,	15,	3,	0,	0],
[18,	8,	8,	10,	12],
[25,	0,	15,	36,	60],
[34,	30,	26,	0,	110],
[0,	21,	24,	10,	110],
[26,	0,	23,	10,	110],
[11,	17,	10,	132,	10],
[16,	11,	17,	122,	10],
[17,	14,	16,	122,	10]
], np.float64)  # 10M9

combo2_weight_FG_low_s = np.array([[0,	13,	11,	5,	1],
[2,	2,	2,	1,	1],
[0,	15,	1,	1,	0],
[4,	4,	10,	4,	5],
[26,	0,	0,	0,	0],
[10,	5,	25,	1,	54],
[30,	5,	25,	1,	54],
[25,	5,	30,	1,	54],
[48,	33,	5,	59,	6],
[30,	30,	5,	59,	6],
[30,	33,	5,	59,	6]
], np.float64)  # 10M9

combo5_weight_FG_low_s = np.array([[0,	0,	0,	0,	0],
[1,	1,	1,	1,	1],
[2,	3,	0,	4,	0],
[3,	0,	0,	0,	0],
[8,	0,	0,	0,	0],
[22,	1,	20,	1,	17],
[1,	29,	2,	1,	17],
[1,	1,	35,	1,	17],
[24,	2,	20,	17,	1],
[4,	24,	1,	17,	1],
[15,	2,	35,	17,	1]
], np.float64)  # 10M9

combo10_weight_FG_low_s = np.array([[0,	0,	0,	0,	0],
[0,	0,	0,	0,	0],
[1,	0,	0,	0,	0],
[1,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[1,	20,	0,	4,	0],
[23,	0,	15,	0,	4],
[15,	10,	0,	4,	6],
[1,	15,	15,	7,	8],
[29,	0,	15,	7,	8],
[29,	15,	0,	7,	8]
], np.float64)  # 10M9

combo26_weight_FG_low_s = np.array([[0,	0,	0,	3,	3],
[0,	0,	0,	0,	0],
[2,	0,	0,	0,	0],
[3,	0,	0,	0,	0],
[4,	0,	0,	0,	0],
[23,	1,	0,	15,	15],
[0,	27,	1,	19,	15],
[1,	0,	26,	1,	5],
[29,	1,	0,	19,	15],
[0,	35,	1,	20,	20],
[1,	0,	35,	1,	5]
], np.float64)  # 10M9

temp = pd.DataFrame(combo1_weight_FG_low_s)
temp.to_excel('combo_weight/'+'combo1_weight_FG_low_s.xlsx',index=False)
temp = pd.DataFrame(combo2_weight_FG_low_s)
temp.to_excel('combo_weight/'+'combo2_weight_FG_low_s.xlsx',index=False)
temp = pd.DataFrame(combo5_weight_FG_low_s)
temp.to_excel('combo_weight/'+'combo5_weight_FG_low_s.xlsx',index=False)
temp = pd.DataFrame(combo10_weight_FG_low_s)
temp.to_excel('combo_weight/'+'combo10_weight_FG_low_s.xlsx',index=False)
temp = pd.DataFrame(combo26_weight_FG_low_s)
temp.to_excel('combo_weight/'+'combo26_weight_FG_low_s.xlsx',index=False)

#################################################################################
### BG ###
#%%
combo1_prob = np.zeros((11,5), np.float64)
for i in range(combo1_weight.shape[0]):
    for j in range(reel_num):
        combo1_prob[i,j] = (np.sum(combo1_weight[:i+1,j])/np.sum(combo1_weight[:,j]))
        
combo2_prob = np.zeros((11,5), np.float64)
for i in range(combo2_weight.shape[0]):
    for j in range(reel_num):
        combo2_prob[i,j] = (np.sum(combo2_weight[:i+1,j])/np.sum(combo2_weight[:,j]))
combo5_prob = np.zeros((11,5), np.float64)
for i in range(combo5_weight.shape[0]):
    for j in range(reel_num):
        combo5_prob[i,j] = (np.sum(combo5_weight[:i+1,j])/np.sum(combo5_weight[:,j]))
combo10_prob = np.zeros((11,5), np.float64)
for i in range(combo10_weight.shape[0]):
    for j in range(reel_num):
        combo10_prob[i,j] = (np.sum(combo10_weight[:i+1,j])/np.sum(combo10_weight[:,j]))
combo26_prob = np.zeros((11,5), np.float64)
for i in range(combo26_weight.shape[0]):
    for j in range(reel_num):
        combo26_prob[i,j] = (np.sum(combo26_weight[:i+1,j])/np.sum(combo26_weight[:,j]))

#################################################################################
### FG ###
#%%
combo1_prob_FG_special = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_special.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_special[i,j] = (np.sum(combo1_weight_FG_special[:i+1,j])/np.sum(combo1_weight_FG_special[:,j]))
combo2_prob_FG_special = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_special.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_special[i,j] = (np.sum(combo2_weight_FG_special[:i+1,j])/np.sum(combo2_weight_FG_special[:,j]))
combo5_prob_FG_special = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_special.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_special[i,j] = (np.sum(combo5_weight_FG_special[:i+1,j])/np.sum(combo5_weight_FG_special[:,j]))
combo10_prob_FG_special = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_special.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_special[i,j] = (np.sum(combo10_weight_FG_special[:i+1,j])/np.sum(combo10_weight_FG_special[:,j]))
combo26_prob_FG_special = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_special.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_special[i,j] = (np.sum(combo26_weight_FG_special[:i+1,j])/np.sum(combo26_weight_FG_special[:,j]))

#%%
combo1_prob_FG_high = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_high.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_high[i,j] = (np.sum(combo1_weight_FG_high[:i+1,j])/np.sum(combo1_weight_FG_high[:,j]))
combo2_prob_FG_high = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_high.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_high[i,j] = (np.sum(combo2_weight_FG_high[:i+1,j])/np.sum(combo2_weight_FG_high[:,j]))
combo5_prob_FG_high = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_high.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_high[i,j] = (np.sum(combo5_weight_FG_high[:i+1,j])/np.sum(combo5_weight_FG_high[:,j]))
combo10_prob_FG_high = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_high.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_high[i,j] = (np.sum(combo10_weight_FG_high[:i+1,j])/np.sum(combo10_weight_FG_high[:,j]))
combo26_prob_FG_high = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_high.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_high[i,j] = (np.sum(combo26_weight_FG_high[:i+1,j])/np.sum(combo26_weight_FG_high[:,j]))

#%%
combo1_prob_FG_mid = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_mid.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_mid[i,j] = (np.sum(combo1_weight_FG_mid[:i+1,j])/np.sum(combo1_weight_FG_mid[:,j]))

combo2_prob_FG_mid = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_mid.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_mid[i,j] = (np.sum(combo2_weight_FG_mid[:i+1,j])/np.sum(combo2_weight_FG_mid[:,j]))
combo5_prob_FG_mid = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_mid.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_mid[i,j] = (np.sum(combo5_weight_FG_mid[:i+1,j])/np.sum(combo5_weight_FG_mid[:,j]))
combo10_prob_FG_mid = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_mid.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_mid[i,j] = (np.sum(combo10_weight_FG_mid[:i+1,j])/np.sum(combo10_weight_FG_mid[:,j]))
combo26_prob_FG_mid = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_mid.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_mid[i,j] = (np.sum(combo26_weight_FG_mid[:i+1,j])/np.sum(combo26_weight_FG_mid[:,j]))

#%%
combo1_prob_FG_low = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_low.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_low[i,j] = (np.sum(combo1_weight_FG_low[:i+1,j])/np.sum(combo1_weight_FG_low[:,j]))
combo2_prob_FG_low = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_low.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_low[i,j] = (np.sum(combo2_weight_FG_low[:i+1,j])/np.sum(combo2_weight_FG_low[:,j]))
combo5_prob_FG_low = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_low.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_low[i,j] = (np.sum(combo5_weight_FG_low[:i+1,j])/np.sum(combo5_weight_FG_low[:,j]))
combo10_prob_FG_low = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_low.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_low[i,j] = (np.sum(combo10_weight_FG_low[:i+1,j])/np.sum(combo10_weight_FG_low[:,j]))
combo26_prob_FG_low = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_low.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_low[i,j] = (np.sum(combo26_weight_FG_low[:i+1,j])/np.sum(combo26_weight_FG_low[:,j]))

#################################################################################
### Super Feature Buy ###
#%%
combo1_prob_FG_special_s = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_special_s.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_special_s[i,j] = (np.sum(combo1_weight_FG_special_s[:i+1,j])/np.sum(combo1_weight_FG_special_s[:,j]))
combo2_prob_FG_special_s = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_special_s.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_special_s[i,j] = (np.sum(combo2_weight_FG_special_s[:i+1,j])/np.sum(combo2_weight_FG_special_s[:,j]))
combo5_prob_FG_special_s = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_special_s.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_special_s[i,j] = (np.sum(combo5_weight_FG_special_s[:i+1,j])/np.sum(combo5_weight_FG_special_s[:,j]))
combo10_prob_FG_special_s = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_special_s.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_special_s[i,j] = (np.sum(combo10_weight_FG_special_s[:i+1,j])/np.sum(combo10_weight_FG_special_s[:,j]))
combo26_prob_FG_special_s = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_special_s.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_special_s[i,j] = (np.sum(combo26_weight_FG_special_s[:i+1,j])/np.sum(combo26_weight_FG_special_s[:,j]))

#%%
combo1_prob_FG_high_s = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_high_s.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_high_s[i,j] = (np.sum(combo1_weight_FG_high_s[:i+1,j])/np.sum(combo1_weight_FG_high_s[:,j]))
combo2_prob_FG_high_s = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_high_s.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_high_s[i,j] = (np.sum(combo2_weight_FG_high_s[:i+1,j])/np.sum(combo2_weight_FG_high_s[:,j]))
combo5_prob_FG_high_s = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_high_s.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_high_s[i,j] = (np.sum(combo5_weight_FG_high_s[:i+1,j])/np.sum(combo5_weight_FG_high_s[:,j]))
combo10_prob_FG_high_s = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_high_s.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_high_s[i,j] = (np.sum(combo10_weight_FG_high_s[:i+1,j])/np.sum(combo10_weight_FG_high_s[:,j]))
combo26_prob_FG_high_s = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_high_s.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_high_s[i,j] = (np.sum(combo26_weight_FG_high_s[:i+1,j])/np.sum(combo26_weight_FG_high_s[:,j]))

#%%
combo1_prob_FG_mid_s = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_mid_s.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_mid_s[i,j] = (np.sum(combo1_weight_FG_mid_s[:i+1,j])/np.sum(combo1_weight_FG_mid_s[:,j]))

combo2_prob_FG_mid_s = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_mid_s.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_mid_s[i,j] = (np.sum(combo2_weight_FG_mid_s[:i+1,j])/np.sum(combo2_weight_FG_mid_s[:,j]))
combo5_prob_FG_mid_s = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_mid_s.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_mid_s[i,j] = (np.sum(combo5_weight_FG_mid_s[:i+1,j])/np.sum(combo5_weight_FG_mid_s[:,j]))
combo10_prob_FG_mid_s = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_mid_s.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_mid_s[i,j] = (np.sum(combo10_weight_FG_mid_s[:i+1,j])/np.sum(combo10_weight_FG_mid_s[:,j]))
combo26_prob_FG_mid_s = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_mid_s.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_mid_s[i,j] = (np.sum(combo26_weight_FG_mid_s[:i+1,j])/np.sum(combo26_weight_FG_mid_s[:,j]))

#%%
combo1_prob_FG_low_s = np.zeros((11,5), np.float64)
for i in range(combo1_weight_FG_low_s.shape[0]):
    for j in range(reel_num):
        combo1_prob_FG_low_s[i,j] = (np.sum(combo1_weight_FG_low_s[:i+1,j])/np.sum(combo1_weight_FG_low_s[:,j]))
combo2_prob_FG_low_s = np.zeros((11,5), np.float64)
for i in range(combo2_weight_FG_low_s.shape[0]):
    for j in range(reel_num):
        combo2_prob_FG_low_s[i,j] = (np.sum(combo2_weight_FG_low_s[:i+1,j])/np.sum(combo2_weight_FG_low_s[:,j]))
combo5_prob_FG_low_s = np.zeros((11,5), np.float64)
for i in range(combo5_weight_FG_low_s.shape[0]):
    for j in range(reel_num):
        combo5_prob_FG_low_s[i,j] = (np.sum(combo5_weight_FG_low_s[:i+1,j])/np.sum(combo5_weight_FG_low_s[:,j]))
combo10_prob_FG_low_s = np.zeros((11,5), np.float64)
for i in range(combo10_weight_FG_low_s.shape[0]):
    for j in range(reel_num):
        combo10_prob_FG_low_s[i,j] = (np.sum(combo10_weight_FG_low_s[:i+1,j])/np.sum(combo10_weight_FG_low_s[:,j]))
combo26_prob_FG_low_s = np.zeros((11,5), np.float64)
for i in range(combo26_weight_FG_low_s.shape[0]):
    for j in range(reel_num):
        combo26_prob_FG_low_s[i,j] = (np.sum(combo26_weight_FG_low_s[:i+1,j])/np.sum(combo26_weight_FG_low_s[:,j]))


#################################################################################
paytable = np.array([[0, 0, 0, 0, 0], #WW
                     [0, 0, 0, 0, 0], #C1
                     [0, 0, 150, 500,2000],  # 2M1
                     [0, 0, 50, 150, 500],  # 3M2
                     [0, 0, 50, 100, 300],  # 4M3
                     [0, 0, 20, 40, 100],  # 5M4
                     [0, 0, 20, 40, 100],  # 6M5
                     [0, 0, 20, 40, 100],  # 7M6
                     [0, 0, 10, 20, 50],  # 8M7
                     [0, 0, 10, 20, 50],  # 9M8
                     [0, 0, 10, 20, 50]], np.int64)  # 10M9

# paytable = np.array([[0, 0, 0, 0, 0], #WW
#                      [0, 0, 0, 0, 0], #C1
#                      [0, 0, 100, 300,1000],  # 2M1
#                      [0, 0, 50, 150, 500],  # 3M2
#                      [0, 0, 50, 100, 300],  # 4M3
#                      [0, 0, 20, 40, 100],  # 5M4
#                      [0, 0, 20, 40, 100],  # 6M5
#                      [0, 0, 20, 40, 100],  # 7M6
#                      [0, 0, 10, 20, 50],  # 8M7
#                      [0, 0, 10, 20, 50],  # 9M8
#                      [0, 0, 10, 20, 50]], np.int64)  # 10M9
"""
paytable = np.array([[0, 0, 0, 0, 0], #WW
                     [0, 0, 0, 0, 0], #C1
                     [0, 0, 50, 250,2500],  # 2M1
                     [0, 0, 25, 75, 250],  # 3M2
                     [0, 0, 20, 50, 150],  # 4M3
                     [0, 0, 10, 20, 50],  # 5M4
                     [0, 0, 10, 20, 50],  # 6M5
                     [0, 0, 10, 20, 50],  # 7M6
                     [0, 0, 5, 10, 25],  # 8M7
                     [0, 0, 5, 10, 25],  # 9M8
                     [0, 0, 5, 10, 25]], np.int64)  # 10M9
"""
#%%
#tool function
def make_multithread(inner_func,row,colume,dtTotalRound):
    multithread_bc = 10000

    def func_mt(*args):
        if dtTotalRound > multithread_bc:
            numthreads = multiprocessing.cpu_count()
            print('Multi-Thread Mode: On (%d Thread)' % (numthreads))
        else:
            numthreads = 1
            print('Multi-Thread Mode: Off')
        threadSpins = dtTotalRound // numthreads

        result = np.zeros((numthreads, row, colume), np.float64)  # array for return

        chunks = []
        if numthreads == 1:
            chunks.append((result[0], numthreads, threadSpins) + args)
        else:
            for int_thread in range(numthreads-1):
                chunks.append(
                    (result[int_thread], int_thread, threadSpins) + args)
            chunks.append((result[numthreads-1], numthreads-1,
                          dtTotalRound - threadSpins * (numthreads-1)) + args)
        threads = [threading.Thread(target=inner_func, args=chunks[t])
                   for t in range(len(chunks))]

        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        return result
    return func_mt


def timefunc(s, func, *args, **kwargs):
    print('---start at--- %s' % (time.ctime()))
    time1 = time.time()
    res = func(*args, **kwargs)
    time2 = time.time()
    minutes, seconds = divmod(time2 - time1, 60)
    hours, minutes = divmod(minutes, 60)
    print(s + '%s hours, %s minutes, %s seconds' %
          (math.floor(hours), math.floor(minutes), math.floor(seconds)))
    return res, time2 - time1


def strip_generator(dirr, option):
    data = pd.read_excel(dirr, sheet_name=str(option))
    R1 = data.R1.dropna().values
    R2 = data.R2.dropna().values
    R3 = data.R3.dropna().values
    R4 = data.R4.dropna().values
    R5 = data.R5.dropna().values
    return R1, R2, R3, R4, R5



def plot(record,title,flag=True):
    threshold_str = []
    for i in range(len(threshold)):
        if i==0:
            threshold_str.append('0')
        else:
            threshold_str.append(str(threshold[i-1])+'< '+'X'+' <='+str(threshold[i]))
    plot = []
    for key in record:
        plot.append(key)
    
    plt.figure(figsize=(15,8))
    plt.plot([i for i in range(len(plot))],plot, marker='o')
    plt.ylabel('Freq', fontsize=16)
    plt.xlabel('Multiple', fontsize=16)
    plt.xticks([i for i in range(len(plot))],threshold_str,rotation=80)
    plt.title(title,fontsize=16)
    plt.grid()
    #plt.savefig('record/'+title+'.png')
    plt.show()
    
    final = pd.DataFrame(plot,columns=['Multiplier'])
    final['Range'] = threshold_str
    if flag:
        final.to_excel('record/'+title+'.xlsx',index=False)
    else:
        pass