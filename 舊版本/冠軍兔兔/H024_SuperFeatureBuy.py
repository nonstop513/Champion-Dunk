import numpy as np
from numba import jit
import multiprocessing
from Tool.S021_Box import strip_generator
from Tool.S021_Box import paytable
from Tool.S021_Box import window_size,window_size_FG_super,reel_num,payline,threshold
from Tool.S021_Box import make_multithread,timefunc,plot
from Tool.S021_Box import combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
from Tool.S021_Box import combo1_prob_FG_special_s,combo2_prob_FG_special_s,combo5_prob_FG_special_s,combo10_prob_FG_special_s,combo26_prob_FG_special_s
from Tool.S021_Box import combo1_prob_FG_high_s,combo2_prob_FG_high_s,combo5_prob_FG_high_s,combo10_prob_FG_high_s,combo26_prob_FG_high_s
from Tool.S021_Box import combo1_prob_FG_mid_s,combo2_prob_FG_mid_s,combo5_prob_FG_mid_s,combo10_prob_FG_mid_s,combo26_prob_FG_mid_s
from Tool.S021_Box import combo1_prob_FG_low_s,combo2_prob_FG_low_s,combo5_prob_FG_low_s,combo10_prob_FG_low_s,combo26_prob_FG_low_s
import pandas as pd

global window_size,reel_num,payline,window_size_FG_super
global combo1_prob_FG_special_s,combo2_prob_FG_special_s,combo5_prob_FG_special_s,combo10_prob_FG_special_s,combo26_prob_FG_special_s
global combo1_prob_FG_high_s,combo2_prob_FG_high_s,combo5_prob_FG_high_s,combo10_prob_FG_high_s,combo26_prob_FG_high_s
global combo1_prob_FG_mid_s,combo2_prob_FG_mid_s,combo5_prob_FG_mid_s,combo10_prob_FG_mid_s,combo26_prob_FG_mid_s
global combo1_prob_FG_low_s,combo2_prob_FG_low_s,combo5_prob_FG_low_s,combo10_prob_FG_low_s,combo26_prob_FG_low_s
global combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
global paytable
global threshold

global R1, R2, R3, R4, R5
global R1_F_special, R2_F_special, R3_F_special, R4_F_special, R5_F_special
global R1_F_high, R2_F_high, R3_F_high, R4_F_high, R5_F_high
global R1_F_mid, R2_F_mid, R3_F_mid, R4_F_mid, R5_F_mid
global R1_F_low, R2_F_low, R3_F_low, R4_F_low, R5_F_low
global R1_len, R2_len, R3_len, R4_len, R5_len
global int_cpu

#Processing information
int_cpu = multiprocessing.cpu_count()

R1_len,R2_len,R3_len,R4_len,R5_len = np.zeros(5, np.int64),np.zeros(5, np.int64),np.zeros(5, np.int64),np.zeros(5, np.int64),np.zeros(5, np.int64)

dirr = 'game.xlsx'
R1, R2, R3, R4, R5 = strip_generator(dirr, 'BaseGame')
R1_len[0] = R1.shape[0]
R2_len[0] = R2.shape[0]
R3_len[0] = R3.shape[0]
R4_len[0] = R4.shape[0]
R5_len[0] = R5.shape[0]

R1_F_special, R2_F_special, R3_F_special, R4_F_special, R5_F_special = strip_generator(dirr, "FreeGame_special_super")
R1_len[1] = R1_F_special.shape[0]
R2_len[1] = R2_F_special.shape[0]
R3_len[1] = R3_F_special.shape[0]
R4_len[1] = R4_F_special.shape[0]
R5_len[1] = R5_F_special.shape[0]

R1_F_high, R2_F_high, R3_F_high, R4_F_high, R5_F_high = strip_generator(dirr, "FreeGame_high_super")
R1_len[2] = R1_F_high.shape[0]
R2_len[2] = R2_F_high.shape[0]
R3_len[2] = R3_F_high.shape[0]
R4_len[2] = R4_F_high.shape[0]
R5_len[2] = R5_F_high.shape[0]

R1_F_mid, R2_F_mid, R3_F_mid, R4_F_mid, R5_F_mid = strip_generator(dirr, "FreeGame_mid_super")
R1_len[3] = R1_F_mid.shape[0]
R2_len[3] = R2_F_mid.shape[0]
R3_len[3] = R3_F_mid.shape[0]
R4_len[3] = R4_F_mid.shape[0]
R5_len[3] = R5_F_mid.shape[0]

R1_F_low, R2_F_low, R3_F_low, R4_F_low, R5_F_low = strip_generator(dirr, "FreeGame_low_super")
R1_len[4] = R1_F_low.shape[0]
R2_len[4] = R2_F_low.shape[0]   
R3_len[4] = R3_F_low.shape[0]
R4_len[4] = R4_F_low.shape[0]
R5_len[4] = R5_F_low.shape[0]

#%% 抽籤系統相關函數 (numba compatible)
@jit('int64[:](int64)', nopython=True)
def create_initial_ticket_pool(scatter_count):
    """根據scatter數量創建初始籤桶"""
    if scatter_count == 3:
        # 3個scatter: 2A, 3B, 5C, 10D (總共20支籤)
        pool = np.array([1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
        # pool = np.array([1, 1, 1, 3, 3,
        #                  3, 3, 3, 3, 3], dtype=np.int64)
    elif scatter_count == 4:
        # 4個scatter: 2A, 4B, 6C, 13D (總共25支籤)
        pool = np.array([1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
        # pool = np.array([1, 1, 1, 3, 3,
                        #  3, 3, 3, 3, 3,
                        #  3, 3, 3, 3, 3], dtype=np.int64)
    elif scatter_count >= 5:
        # 5+個scatter: 2A, 5B, 7C, 16D (總共30支籤)
        pool = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
        # pool = np.array([1, 1, 1, 3, 3,
                        #  3, 3, 3, 3, 3,
                        #  3, 3, 3, 3, 3,
                        #  3, 3, 3, 3, 3], dtype=np.int64)
    else:
        # 預設情況，全部使用D表
        pool = np.array([4, 4, 4, 4, 4], dtype=np.int64)
    return pool

@jit('int64[:](int64)', nopython=True)
def get_retrigger_tickets_new(scatter_count):
    """根據retrigger的scatter數量返回新增的籤"""
    if scatter_count == 3:
        # 3個scatter retrigger: 1A, 2B, 2C, 5D (總共10支籤)
        new_tickets = np.array([1, 2, 2, 3, 3, 4, 4, 4, 4, 4], dtype=np.int64)
        # new_tickets = np.array([3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3], dtype=np.int64)
    elif scatter_count == 4:
        # 4個scatter retrigger: 1A, 2B, 3C, 9D (總共15支籤)
        new_tickets = np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
        # new_tickets = np.array([3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3], dtype=np.int64)
    elif scatter_count >= 5:
        # 5+個scatter retrigger: 1A, 3B, 5C, 11D (總共20支籤)
        new_tickets = np.array([1, 2, 2, 2, 3, 
                                3, 3, 3, 3, 4, 
                                4, 4, 4, 4, 4, 
                                4, 4, 4, 4, 4], dtype=np.int64)
        # new_tickets = np.array([3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3,
                                # 3, 3, 3, 3, 3], dtype=np.int64)
    else:
        # 預設只加入D表
        new_tickets = np.array([4, 4, 4, 4, 4], dtype=np.int64)
    return new_tickets

@jit('int64(int64[:], int64, int64)', nopython=True)
def draw_single_ticket(ticket_pool, pool_size, rng_state):
    """從籤桶中抽取一支籤 (numba compatible)"""
    if pool_size <= 0:
        return 4  # 籤桶空了，返回D表
    
    # 簡化版隨機數生成
    rng_state = (rng_state * 1103515245 + 12345) % (2**31)
    draw_index = rng_state % pool_size
    
    # 抽取籤並移除
    ticket = ticket_pool[draw_index]
    # 將最後一個籤移到被抽中的位置
    ticket_pool[draw_index] = ticket_pool[pool_size - 1]
    
    return ticket

@jit('int64(int64)', nopython=True)
def ticket_to_reel_state(ticket):
    """將籤號轉換為轉盤狀態"""
    if ticket == 1:  # A表 → special
        return 1
    elif ticket == 2:  # B表 → high  
        return 2
    elif ticket == 3:  # C表 → mid
        return 3
    else:  # D表 → low
        return 4

#%%
@jit('void(float64[:,:],int64,int64)', nopython=True, nogil=True)
def FreeSpin(arr_output_data, int_thread, N):
    rng = np.zeros(reel_num, np.int64)
    arr_result = np.zeros((window_size, reel_num), np.int64)
    arr_result_FG = np.zeros((window_size_FG_super, reel_num), np.int64)
    
    record_win_basegame = arr_output_data[0]
    record_win_freegame = arr_output_data[1]
    record_win_overall = arr_output_data[2]
    #record_win[0] = 0X
    #record_win[1] = 0~0.5X
    #...
    count_free_game = arr_output_data[3]
    
    coin_out = arr_output_data[4]
    power_of_x = arr_output_data[5]
    x_sum = arr_output_data[6]
    base_game_total_win = arr_output_data[7]  # 新增：基本遊戲總贏分
    free_game_total_win = arr_output_data[8]  # 新增：免費遊戲總贏分
    fg_3c1_total_win = arr_output_data[9]  # 新增：3C1免費遊戲總贏分
    fg_3c1_count = arr_output_data[10]  # 新增：3C1免費遊戲觸發次數
    fg_4c1_total_win = arr_output_data[11]  # 新增：4C1免費遊戲總贏分
    fg_4c1_count = arr_output_data[12]  # 新增：4C1免費遊戲觸發次數
    fg_5c1_total_win = arr_output_data[13]  # 新增：5C1免費遊戲總贏分
    fg_5c1_count = arr_output_data[14]  # 新增：5C1免費遊戲觸發次數
    
    # 新增：詳細區間統計 - 累積得分 (從第15行開始)
    base_interval_scores = arr_output_data[15]  # Base Game各區間累積得分
    free_interval_scores = arr_output_data[16]  # Free Game各區間累積得分  
    overall_interval_scores = arr_output_data[17]  # Overall各區間累積得分
    
    # 新增：Base Game C1統計 (從第18行開始)
    bg_c1_3plus_count = arr_output_data[18]  # Base Game C1>=3的次數
    bg_c1_3plus_total_win = arr_output_data[19]  # Base Game C1>=3時的總贏分
    
    def record_func_with_score(record_, interval_scores_, score):
        """記錄得分並累積到對應區間"""
        for i in range(threshold.shape[0]-1):
            if (score)<=threshold[i]:
                record_[i] += 1
                interval_scores_[i] += score
                break
            elif threshold[i]<(score) and (score)<=threshold[i+1]:
                record_[i+1] += 1
                interval_scores_[i+1] += score
                break
            else:
                pass
    
    def record_func(record_,score):
        for i in range(threshold.shape[0]-1):
            if (score)<=threshold[i]:
                record_[i] += 1
                break
            elif threshold[i]<(score) and (score)<=threshold[i+1]:
                record_[i+1] += 1
                break
            else:
                pass    

    def RNG_generator(state):
        rng[0] = np.random.randint(R1_len[state])
        rng[1] = np.random.randint(R2_len[state])
        rng[2] = np.random.randint(R3_len[state])
        rng[3] = np.random.randint(R4_len[state])
        rng[4] = np.random.randint(R5_len[state])

    def arr_result_generator(state):
        if state==0:
            for i in range(window_size):
                arr_result[i, 0] = R1[(rng[0]+i) % R1_len[0]]
                arr_result[i, 1] = R2[(rng[1]+i) % R2_len[0]]
                arr_result[i, 2] = R3[(rng[2]+i) % R3_len[0]]
                arr_result[i, 3] = R4[(rng[3]+i) % R4_len[0]]
                arr_result[i, 4] = R5[(rng[4]+i) % R5_len[0]]
        elif state==1:
            for i in range(window_size_FG_super):
                arr_result_FG[i, 0] = R1_F_special[(rng[0]+i) % R1_len[1]]
                arr_result_FG[i, 1] = R2_F_special[(rng[1]+i) % R2_len[1]]
                arr_result_FG[i, 2] = R3_F_special[(rng[2]+i) % R3_len[1]]
                arr_result_FG[i, 3] = R4_F_special[(rng[3]+i) % R4_len[1]]
                arr_result_FG[i, 4] = R5_F_special[(rng[4]+i) % R5_len[1]]
        elif state==2:
            for i in range(window_size_FG_super):
                arr_result_FG[i, 0] = R1_F_high[(rng[0]+i) % R1_len[2]]
                arr_result_FG[i, 1] = R2_F_high[(rng[1]+i) % R2_len[2]]
                arr_result_FG[i, 2] = R3_F_high[(rng[2]+i) % R3_len[2]]
                arr_result_FG[i, 3] = R4_F_high[(rng[3]+i) % R4_len[2]]
                arr_result_FG[i, 4] = R5_F_high[(rng[4]+i) % R5_len[2]]
        elif state==3:
            for i in range(window_size_FG_super):
                arr_result_FG[i, 0] = R1_F_mid[(rng[0]+i) % R1_len[3]]
                arr_result_FG[i, 1] = R2_F_mid[(rng[1]+i) % R2_len[3]]
                arr_result_FG[i, 2] = R3_F_mid[(rng[2]+i) % R3_len[3]]
                arr_result_FG[i, 3] = R4_F_mid[(rng[3]+i) % R4_len[3]]
                arr_result_FG[i, 4] = R5_F_mid[(rng[4]+i) % R5_len[3]]
        elif state==4:
            for i in range(window_size_FG_super):
                arr_result_FG[i, 0] = R1_F_low[(rng[0]+i) % R1_len[4]]
                arr_result_FG[i, 1] = R2_F_low[(rng[1]+i) % R2_len[4]]
                arr_result_FG[i, 2] = R3_F_low[(rng[2]+i) % R3_len[4]]
                arr_result_FG[i, 3] = R4_F_low[(rng[3]+i) % R4_len[4]]
                arr_result_FG[i, 4] = R5_F_low[(rng[4]+i) % R5_len[4]]

    def Combo_calculator(combo,reel):
        if combo==1:
            combo_prob = combo1_prob
        elif combo>=2 and combo<5:
            combo_prob = combo2_prob
        elif combo>=5 and combo<10:
            combo_prob = combo5_prob
        elif combo>=10 and combo<26:
            combo_prob = combo10_prob
        elif combo>=26:
            combo_prob = combo26_prob
        else:
            combo_prob = combo1_prob
            print('YO~~~')
            
        p = np.random.rand()
        if p <= combo_prob[0,reel]:
            symbol = 0
        elif p <= combo_prob[1,reel]:
            symbol = 1
        elif p <= combo_prob[2,reel]:
            symbol = 2
        elif p <= combo_prob[3,reel]:
            symbol = 3
        elif p <= combo_prob[4,reel]:
            symbol = 4
        elif p <= combo_prob[5,reel]:
            symbol = 5
        elif p <= combo_prob[6,reel]:
            symbol = 6
        elif p <= combo_prob[7,reel]:
            symbol = 7
        elif p <= combo_prob[8,reel]:
            symbol = 8
        elif p <= combo_prob[9,reel]:
            symbol = 9
        else:
            symbol = 10
        return symbol
    
    def Combo_calculator_FG(combo,reel,state):
        if state == 1:  # special FreeGame模式
            combo1_prob_FG = combo1_prob_FG_special_s
            combo2_prob_FG = combo2_prob_FG_special_s
            combo5_prob_FG = combo5_prob_FG_special_s
            combo10_prob_FG = combo10_prob_FG_special_s
            combo26_prob_FG = combo26_prob_FG_special_s
        elif state == 2:  # high FreeGame模式
            combo1_prob_FG = combo1_prob_FG_high_s
            combo2_prob_FG = combo2_prob_FG_high_s
            combo5_prob_FG = combo5_prob_FG_high_s
            combo10_prob_FG = combo10_prob_FG_high_s
            combo26_prob_FG = combo26_prob_FG_high_s
        elif state == 3:  # mid FreeGame模式
            combo1_prob_FG = combo1_prob_FG_mid_s
            combo2_prob_FG = combo2_prob_FG_mid_s
            combo5_prob_FG = combo5_prob_FG_mid_s
            combo10_prob_FG = combo10_prob_FG_mid_s
            combo26_prob_FG = combo26_prob_FG_mid_s
        elif state == 4:  # low FreeGame模式
            combo1_prob_FG = combo1_prob_FG_low_s
            combo2_prob_FG = combo2_prob_FG_low_s
            combo5_prob_FG = combo5_prob_FG_low_s
            combo10_prob_FG = combo10_prob_FG_low_s
            combo26_prob_FG = combo26_prob_FG_low_s
        else:
            combo1_prob_FG = combo1_prob_FG_low_s
            combo2_prob_FG = combo2_prob_FG_low_s
            combo5_prob_FG = combo5_prob_FG_low_s
            combo10_prob_FG = combo10_prob_FG_low_s
            combo26_prob_FG = combo26_prob_FG_low_s


        if combo==1:
            combo_prob = combo1_prob_FG
        elif combo>=2 and combo<5:
            combo_prob = combo2_prob_FG
        elif combo>=5 and combo<10:
            combo_prob = combo5_prob_FG
        elif combo>=10 and combo<26:
            combo_prob = combo10_prob_FG
        elif combo>=26:
            combo_prob = combo26_prob_FG
        else:
            combo_prob = combo1_prob_FG
            print('YO~~~')
            
        p = np.random.rand()
        if p <= combo_prob[0,reel]:
            symbol = 0
        elif p <= combo_prob[1,reel]:
            symbol = 1
        elif p <= combo_prob[2,reel]:
            symbol = 2
        elif p <= combo_prob[3,reel]:
            symbol = 3
        elif p <= combo_prob[4,reel]:
            symbol = 4
        elif p <= combo_prob[5,reel]:
            symbol = 5
        elif p <= combo_prob[6,reel]:
            symbol = 6
        elif p <= combo_prob[7,reel]:
            symbol = 7
        elif p <= combo_prob[8,reel]:
            symbol = 8
        elif p <= combo_prob[9,reel]:
            symbol = 9
        else:
            symbol = 10
        return symbol

    def Combo_change(combo,hit_array):
        for i in range(reel_num):
            check_C1 = (arr_result[:,i]==1).sum()
            for j in range(window_size):
                if hit_array[j][i]==1:
                    symbol = Combo_calculator(combo,i)
                    while check_C1>=1 and symbol==1:
                        symbol = Combo_calculator(combo,i)
                    arr_result[j][i] = symbol
                    check_C1 = (arr_result[:,i]==1).sum()

    def Combo_change_FG(combo,hit_array,state):
        for i in range(reel_num):
            check_C1 = (arr_result_FG[:,i]==1).sum()
            for j in range(window_size_FG_super):
                if hit_array[j][i]==1 and state != 0:

                    symbol = Combo_calculator_FG(combo,i,state)
                    while check_C1>=1 and symbol==1:
                        symbol = Combo_calculator_FG(combo,i,state)
 
                    arr_result_FG[j][i] = symbol

    def Feature_change(state,combo):
        combo = combo
        symbol = np.array([0])
        if combo>=2 and combo<5:
            #print("Combo 2觸發")
            symbol = np.array([4])
        elif combo>=5 and combo<10:
            #print("Combo 5觸發")
            symbol = np.array([4,3])
        elif combo>=10:
            #print("Combo 10觸發")
            symbol = np.array([4,3,2])   
            
        if state==0:  # BaseGame
            for i in range(reel_num-1):
                for j in range(window_size):
                    if arr_result[j][i+1] in symbol:
                        arr_result[j][i+1] = 0
        elif state==1 or state==2 or state==3 or state==4:  # FreeGame高級或低級
            for i in range(reel_num-1):
                for j in range(window_size_FG_super):
                    if arr_result_FG[j][i+1] in symbol:
                        arr_result_FG[j][i+1] = 0

    def calculate_win(array):
        pay = 0
        col_first = np.unique(array[:, 0])
        hit_array = np.zeros((window_size,reel_num),np.int64)
        combo_flag = False

        for symbol in col_first:
            if symbol!= 1:
                mul_ = 1
                line = 0
                for i in range(reel_num):
                    check_list = array[:, i]
                    if symbol in check_list or 0 in check_list:
                        mul = (check_list == symbol).sum() + (check_list == 0).sum()
                        line += 1
                        mul_ *= mul
                    else:
                        break
                if line >= 3 and paytable[symbol][line-1]>0:
                    combo_flag = True
                    pay += paytable[symbol][line-1]*mul_
                    #print(symbol,mul_,line)
                    for i in range(line):
                        for j in range(window_size):
                            if (array[j][i]==0 or array[j][i]==symbol) and array[j][i]!=1:
                                hit_array[j][i] = 1
            else:
                pass
                            

        return pay,combo_flag,hit_array
    
    def calculate_win_FG(array):
        pay = 0
        col_first = np.unique(array[:, 0])
        hit_array = np.zeros((window_size_FG_super, reel_num),np.int64)
        combo_flag = False

        for symbol in col_first:
            if symbol!= 1:
                mul_ = 1
                line = 0
                for i in range(reel_num):
                    check_list = array[:, i]
                    if symbol in check_list or 0 in check_list:
                        mul = (check_list == symbol).sum() + (check_list == 0).sum()
                        line += 1
                        mul_ *= mul
                    else:
                        break
                if line >= 3 and paytable[symbol][line-1]>0:
                    combo_flag = True
                    pay += paytable[symbol][line-1]*mul_
                    #print(symbol,mul_,'條',line,'連線')
                    for i in range(line):
                        for j in range(window_size_FG_super):
                            if (array[j][i]==0 or array[j][i]==symbol) and array[j][i]!=1:
                                hit_array[j][i] = 1
            else:
                pass
                            
        return pay,combo_flag,hit_array
    
    def BaseGame():

        RNG_generator(0)
        arr_result_generator(0)
        
        #print(arr_result)
        
        win,combo_flag,hit_array = calculate_win(arr_result)
        #print('================')
        
        combo_count = 0
        while combo_flag:
            combo_count+=1
            
            Combo_change(combo_count,hit_array)
            Feature_change(0,combo_count)
            combo_win,combo_flag,hit_array = calculate_win(arr_result)
            win += combo_win
            
        C1_num = (arr_result==1).sum()

        return win,C1_num
    
    def FreeGame(c1_num):
        # 初始化抽籤系統
        ticket_pool = create_initial_ticket_pool(c1_num)
        pool_size = len(ticket_pool)
        max_pool_size = 100
        rng_state = np.int64(12345)  # 隨機種子
        
        # 擴展籤桶以支持 retrigger
        extended_pool = np.zeros(max_pool_size, dtype=np.int64)
        extended_pool[:pool_size] = ticket_pool
        ticket_pool = extended_pool
        
        total_win = 0
        
        # 根據C1數量決定免費次數
        if c1_num==3:
            inin_game = 10
        elif c1_num==4:
            inin_game = 15
        elif c1_num==5:
            inin_game = 20
        else:
            return 0
        
        max_game = 50   # 最大retrigger場次數
        current_spin = 0
        
        while current_spin < inin_game and current_spin < max_game:
            current_spin += 1
            
            # 從籤桶抽取一支籤決定轉盤類型
            rng_state = (rng_state * 1103515245 + 12345) % (2**31)
            ticket = draw_single_ticket(ticket_pool, pool_size, rng_state)
            pool_size -= 1  # 更新籤桶大小
            
            # 將籤號轉換為轉盤狀態
            reel_state = ticket_to_reel_state(ticket)
            
            #print('Free Spin',current_spin,'/',inin_game,'  抽到籤:',ticket,'  使用Reel',reel_state)
            
            RNG_generator(reel_state)
            arr_result_generator(reel_state)
            
            win,combo_flag,hit_array = calculate_win_FG(arr_result_FG)
            
            combo_count = 0
            while combo_flag:
                combo_count+=1
                #print('Combo : ',combo_count)
                
                Combo_change_FG(combo_count,hit_array,reel_state)
                Feature_change(reel_state,combo_count)
                combo_win,combo_flag,hit_array = calculate_win_FG(arr_result_FG)

                #print(combo_win)
                win += combo_win
                
            # 檢查是否再次觸發免費遊戲
            C1_num = (arr_result_FG==1).sum()
            if C1_num >= 3:
                # 添加免費遊戲次數
                if C1_num==3:
                    if inin_game + 10 <= max_game: 
                        inin_game += 10
                    else:
                        inin_game = max_game
                elif C1_num==4:
                    if inin_game + 15 <= max_game:
                        inin_game += 15
                    else:
                        inin_game = max_game
                elif C1_num>=5:
                    if inin_game + 20 <= max_game:
                        inin_game += 20
                    else:
                        inin_game = max_game
                
                # 添加 retrigger 籤到籤桶
                retrigger_tickets = get_retrigger_tickets_new(C1_num)
                retrigger_size = len(retrigger_tickets)
                
                # 將 retrigger 籤加入籤桶
                for i in range(retrigger_size):
                    if pool_size < max_pool_size:
                        ticket_pool[pool_size] = retrigger_tickets[i]
                        pool_size += 1
            
            total_win += win
            
        return total_win
    feature_buy_cost_multiplier = 200  # 假設的投注成本倍率
    for k in range(N):
        checkpoint = N // 10
        if int_thread == int_cpu-1 and k % checkpoint == 0:  # print進度
            print((k // checkpoint)*10, '%')

        freegame_bool = 0
        for i in range(10000):

            base_win, freegame_bool = BaseGame()

            if freegame_bool >= 3:
                break

        base_multiplier = base_win/(payline*feature_buy_cost_multiplier)
        
        # 使用新的記錄函數記錄Base Game得分和區間
        record_func_with_score(record_win_basegame, base_interval_scores, base_multiplier)
        
        # 統計Base Game C1>=3的情況
        if freegame_bool >= 3:
            bg_c1_3plus_count += 1
            bg_c1_3plus_total_win += base_win

        free_win = 0
        if freegame_bool>=3:
            count_free_game += 1
            free_win += FreeGame(freegame_bool)
            free_multiplier = free_win/payline
            
            # 使用新的記錄函數記錄Free Game得分和區間  
            record_func_with_score(record_win_freegame, free_interval_scores, free_multiplier)
                
        coin_out += (free_win+base_win)
        base_game_total_win += base_win  # 累積基本遊戲贏分
        free_game_total_win += free_win  # 累積免費遊戲贏分
        if freegame_bool==3:
            fg_3c1_total_win += free_win
            fg_3c1_count += 1
        elif freegame_bool==4:
            fg_4c1_total_win += free_win
            fg_4c1_count += 1
        elif freegame_bool==5:
            fg_5c1_total_win += free_win
            fg_5c1_count += 1
        
        multiplier = (base_win+free_win)/payline
        
        power_of_x += (multiplier)**2
        x_sum += (multiplier)
        
        # 使用新的記錄函數記錄Overall得分和區間
        record_func_with_score(record_win_overall, overall_interval_scores, multiplier)
    
    # 保存新增的總贏分追蹤變數
    arr_output_data[7] = base_game_total_win
    arr_output_data[8] = free_game_total_win
    arr_output_data[9] = fg_3c1_total_win
    arr_output_data[10] = fg_3c1_count
    arr_output_data[11] = fg_4c1_total_win
    arr_output_data[12] = fg_4c1_count
    arr_output_data[13] = fg_5c1_total_win
    arr_output_data[14] = fg_5c1_count
    # 保存新增的區間得分統計
    arr_output_data[15] = base_interval_scores
    arr_output_data[16] = free_interval_scores
    arr_output_data[17] = overall_interval_scores
    # 保存新增的Base Game C1統計
    arr_output_data[18] = bg_c1_3plus_count
    arr_output_data[19] = bg_c1_3plus_total_win
#%%
# TotalRound = 10000*10000
TotalRound = 100000
func_nb_mt = make_multithread(FreeSpin,65,len(threshold),TotalRound)  # 增加到65行來追蹤Base Game C1統計
finalReport, finialDuration = timefunc("Duration: ", func_nb_mt)
#%%
# 多執行緒結果匯集
if len(finalReport) > 1:  # 如果有多個執行緒
    # 匯集所有執行緒的結果
    for j in range(1, len(finalReport)):
        # 匯集基本遊戲和總體統計 (histogram arrays)
        finalReport[0][0] += finalReport[j][0]
        finalReport[0][2] += finalReport[j][2]
        
        # 匯集總投注額、變異數統計等 (scalar values)
        finalReport[0][4] += finalReport[j][4]  # coin_out總計
        finalReport[0][5] += finalReport[j][5]  # power_of_x總計
        finalReport[0][6] += finalReport[j][6]  # x_sum總計
        finalReport[0][7] += finalReport[j][7]  # base_game_total_win總計
        finalReport[0][8] += finalReport[j][8]  # free_game_total_win總計
        finalReport[0][9] += finalReport[j][9]  # fg_3c1_total_win總計
        finalReport[0][10] += finalReport[j][10]  # fg_3c1_count總計
        finalReport[0][11] += finalReport[j][11]  # fg_4c1_total_win總計
        finalReport[0][12] += finalReport[j][12]  # fg_4c1_count總計
        finalReport[0][13] += finalReport[j][13]  # fg_5c1_total_win總計
        finalReport[0][14] += finalReport[j][14]  # fg_5c1_count總計
        
        # 匯集區間得分統計 (新增)
        finalReport[0][15] += finalReport[j][15]  # base_interval_scores總計
        finalReport[0][17] += finalReport[j][17]  # overall_interval_scores總計
        
        # 匯集Base Game C1統計 (新增)
        finalReport[0][18] += finalReport[j][18]  # bg_c1_3plus_count總計
        finalReport[0][19] += finalReport[j][19]  # bg_c1_3plus_total_win總計
    
    # 匯集免費遊戲統計和觸發次數
    for i in range(len(finalReport)):
        if finalReport[i][3][0] > 0:  # 如果該執行緒有免費遊戲資料
            if i == 0:
                continue  # 跳過第一個（匯總目標）
            else:
                # 直接相加免費遊戲統計 (修正：使用相加而非加權平均)
                finalReport[0][1] += finalReport[i][1]  # 免費遊戲分布直接相加
                finalReport[0][3] += finalReport[i][3]  # 累加免費遊戲觸發次數
                finalReport[0][16] += finalReport[i][16]  # free_interval_scores總計 (新增)

finalReport = finalReport[0]

base_record = finalReport[0]/TotalRound
free_record = finalReport[1]/finalReport[3][0]
all_record = finalReport[2]/TotalRound

std = ((finalReport[5]-((finalReport[6])**2/TotalRound))/TotalRound)**0.5
#%%
plot(base_record,"Base Game",True)
plot(free_record,"Free Game",True)
plot(all_record,"Overall",True)

mean_rtp = finalReport[4]/TotalRound/payline
#%%
print('========================================================')
print("RTP : ","{:.4%}".format(mean_rtp[0]))
print("Base Game RTP : ","{:.4%}".format(finalReport[7][0]/(TotalRound*payline)))
print("Free Game RTP : ","{:.4%}".format(finalReport[8][0]/(TotalRound*payline)))
print("Free Game觸發率 : ","{:.4%}".format(finalReport[3][0]/TotalRound))
print("3C1 Free Game RTP : ","{:.4%}".format(finalReport[9][0]/(finalReport[10][0]*payline)) if finalReport[10][0]>0 else "N/A")
print("3C1 Free Game 觸發率 : ","{:.4%}".format(finalReport[10][0]/TotalRound))
print("4C1 Free Game RTP : ","{:.4%}".format(finalReport[11][0]/(finalReport[12][0]*payline)) if finalReport[12][0]>0 else "N/A")
print("4C1 Free Game 觸發率 : ","{:.4%}".format(finalReport[12][0]/TotalRound))
print("5C1 Free Game RTP : ","{:.4%}".format(finalReport[13][0]/(finalReport[14][0]*payline)) if finalReport[14][0]>0 else "N/A")
print("5C1 Free Game 觸發率 : ","{:.4%}".format(finalReport[14][0]/TotalRound))
print('========================================================')
print("Base Game C1>=3 觸發次數 : ","{:,}".format(int(finalReport[18][0])))
print("Base Game C1>=3 觸發率 : ","{:.4%}".format(finalReport[18][0]/TotalRound))
print("Base Game C1>=3 平均贏分 : ","{:.4f}".format(finalReport[19][0]/finalReport[18][0]/payline) if finalReport[18][0]>0 else "N/A")
print("Base Game C1>=3 RTP : ","{:.4%}".format(finalReport[19][0]/(finalReport[18][0]*payline)) if finalReport[18][0]>0 else "N/A")
print('========================================================')
print("Standard Deviation : ","{:.4}".format(std[0]))
print("Volatility Index : ","{:.4}".format(std[0]*1.96))
print("Coefficient of Variation : ","{:.4}".format(std[0]/mean_rtp[0]))

#%% Excel輸出功能 - 使用真實區間得分統計
def calculate_interval_averages_real(record_counts, interval_scores, data_type):
    """使用真實累積得分計算各倍率區間的準確平均倍數"""
    interval_data = []
    
    for i in range(len(record_counts)):
        # 根據record_func邏輯計算正確的區間範圍
        if i == 0:
            # 第一個區間：score <= threshold[0] (通常threshold[0]=0，所以是 score <= 0)
            lower_bound = "≤"
            upper_bound = threshold[0] if i < len(threshold) else 0
            interval_display = f"≤{upper_bound:.2f}"
        elif i < len(threshold):
            # 正常區間：threshold[i-1] < score <= threshold[i]
            lower_bound = threshold[i-1]
            upper_bound = threshold[i]
            interval_display = f"{lower_bound:.2f}~{upper_bound:.2f}"
        else:
            # 超出threshold定義的區間，估算更高的區間
            if i == len(threshold):
                lower_bound = threshold[-1]
                upper_bound = threshold[-1] * 2  # 估算
            else:
                # 更高的區間，按比例估算
                base_interval = threshold[-1] - threshold[-2] if len(threshold) > 1 else threshold[-1]
                lower_bound = threshold[-1] + base_interval * (i - len(threshold))
                upper_bound = lower_bound + base_interval
            interval_display = f"{lower_bound:.2f}~{upper_bound:.2f}+"
        
        # 實際觸發次數和累積得分
        count = int(record_counts[i])
        total_score = float(interval_scores[i])
        
        # 計算真實平均倍數
        if count > 0:
            real_avg_multiplier = total_score / count  # 實際平均倍數
        else:
            real_avg_multiplier = 0
        
        interval_data.append({
            '區間': interval_display,
            '區間下限': lower_bound if isinstance(lower_bound, (int, float)) else 0,
            '區間上限': upper_bound,
            '觸發次數': count,
            '累積得分': round(total_score, 4),
            '平均倍數': round(real_avg_multiplier, 4),
            '觸發機率': f"{count/sum(record_counts)*100:.2f}%" if sum(record_counts) > 0 else "0.00%"
        })
    
    return interval_data

# 計算各遊戲模式的區間數據 (使用真實累積得分)
base_interval_data = calculate_interval_averages_real(
    finalReport[0], finalReport[15], "Base Game"
)
free_interval_data = calculate_interval_averages_real(
    finalReport[1], finalReport[16], "Free Game"  
)
overall_interval_data = calculate_interval_averages_real(
    finalReport[2], finalReport[17], "Overall"
)

# 創建Excel檔案並輸出
with pd.ExcelWriter('Interval_Analysis_Report.xlsx', engine='openpyxl') as writer:
    # Base Game工作表
    base_df = pd.DataFrame(base_interval_data)
    base_df.to_excel(writer, sheet_name='Base Game', index=False)
    
    # Free Game工作表
    free_df = pd.DataFrame(free_interval_data)
    free_df.to_excel(writer, sheet_name='Free Game', index=False)
    
    # Overall工作表
    overall_df = pd.DataFrame(overall_interval_data)
    overall_df.to_excel(writer, sheet_name='Overall', index=False)
    
    # 統計摘要工作表
    summary_data = {
        '遊戲模式': ['Base Game', 'Free Game', 'Overall', 'Base Game C1>=3'],
        'RTP': [f"{finalReport[7][0]/(TotalRound*payline):.4%}", 
                f"{finalReport[8][0]/(TotalRound*payline):.4%}",
                f"{mean_rtp[0]:.4%}",
                f"{finalReport[19][0]/(finalReport[18][0]*payline):.4%}" if finalReport[18][0]>0 else "N/A"],
        '觸發率': [f"{(TotalRound-finalReport[3][0])/TotalRound:.4%}",
                  f"{finalReport[3][0]/TotalRound:.4%}",
                  "100.00%",
                  f"{finalReport[18][0]/TotalRound:.4%}"],
        '總次數': [f"{TotalRound}",
                  f"{int(finalReport[3][0])}",
                  f"{TotalRound}",
                  f"{int(finalReport[18][0])}"],
        '總得分': [f"{finalReport[15].sum():.2f}",
                  f"{finalReport[16].sum():.2f}",
                  f"{finalReport[17].sum():.2f}",
                  f"{finalReport[19][0]:.2f}"],
        'Standard Deviation': [f"{std[0]:.4f}", "N/A", f"{std[0]:.4f}", "N/A"],
        'Volatility Index': [f"{std[0]*1.96:.4f}", "N/A", f"{std[0]*1.96:.4f}", "N/A"]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='統計摘要', index=False)

print("已輸出Excel報告：Interval_Analysis_Report_super.xlsx")
print("包含工作表：Base Game、Free Game、Overall、統計摘要")
#%%
"""
print((np.arctan((finalReport[3][0]*100/TotalRound-0.78)*25)+1.7)*100/3.4)

winStopRate = np.sum(free_record[29:])*100
Continuity = np.sum(free_record[17:27])*100
print((Continuity*0.7+winStopRate*0.3-15)*100/60)

WL = np.sum(free_record[4:])*100*0.4778+np.sum(base_record[3:])*100*0.4837
print((WL/0.96-15)*100/75)

FR = 0.4778/0.4837
print((FR-0.35)*85/0.65)

print((std[0]/mean_rtp[0]-3)*100/15)

GB = 162.5-12.5
print((GB)*90/250)
"""