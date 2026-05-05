import numpy as np
from numba import jit
import multiprocessing
from Tool.S021_Box import strip_generator
from Tool.S021_Box import paytable
from Tool.S021_Box import window_size,window_size_FG,reel_num,payline,threshold
from Tool.S021_Box import make_multithread,timefunc,plot
from Tool.S021_Box import combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo11_prob
from Tool.S021_Box import combo1_prob_FG_special,combo2_prob_FG_special,combo5_prob_FG_special,combo10_prob_FG_special,combo11_prob_FG_special
from Tool.S021_Box import combo1_prob_FG_high,combo2_prob_FG_high,combo5_prob_FG_high,combo10_prob_FG_high,combo11_prob_FG_high
from Tool.S021_Box import combo1_prob_FG_mid,combo2_prob_FG_mid,combo5_prob_FG_mid,combo10_prob_FG_mid,combo11_prob_FG_mid
from Tool.S021_Box import combo1_prob_FG_low,combo2_prob_FG_low,combo5_prob_FG_low,combo10_prob_FG_low,combo11_prob_FG_low

global window_size_FG,reel_num,payline,window_size
global combo1_prob_FG_special,combo2_prob_FG_special,combo5_prob_FG_special,combo10_prob_FG_special,combo11_prob_FG_special
global combo1_prob_FG_high,combo2_prob_FG_high,combo5_prob_FG_high,combo10_prob_FG_high,combo11_prob_FG_high
global combo1_prob_FG_mid,combo2_prob_FG_mid,combo5_prob_FG_mid,combo10_prob_FG_mid,combo11_prob_FG_mid
global combo1_prob_FG_low,combo2_prob_FG_low,combo5_prob_FG_low,combo10_prob_FG_low,combo11_prob_FG_low
global combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo11_prob
global paytable
global threshold

global R1, R2, R3, R4, R5
global R1_F_special, R2_F_special, R3_F_special, R4_F_special, R5_F_special
global R1_F_high, R2_F_high, R3_F_high, R4_F_high, R5_F_high
global R1_F_mid, R2_F_mid, R3_F_mid, R4_F_mid, R5_F_mid
global R1_F_low, R2_F_low, R3_F_low, R4_F_low, R5_F_low
global R1_len, R2_len, R3_len, R4_len, R5_len
global int_cp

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

R1_F_special, R2_F_special, R3_F_special, R4_F_special, R5_F_special = strip_generator(dirr, "FreeGame_special")
R1_len[1] = R1_F_special.shape[0]
R2_len[1] = R2_F_special.shape[0]
R3_len[1] = R3_F_special.shape[0]
R4_len[1] = R4_F_special.shape[0]
R5_len[1] = R5_F_special.shape[0]

R1_F_high, R2_F_high, R3_F_high, R4_F_high, R5_F_high = strip_generator(dirr, "FreeGame_high")
R1_len[2] = R1_F_high.shape[0]
R2_len[2] = R2_F_high.shape[0]
R3_len[2] = R3_F_high.shape[0]
R4_len[2] = R4_F_high.shape[0]
R5_len[2] = R5_F_high.shape[0]

R1_F_mid, R2_F_mid, R3_F_mid, R4_F_mid, R5_F_mid = strip_generator(dirr, "FreeGame_mid")
R1_len[3] = R1_F_mid.shape[0]
R2_len[3] = R2_F_mid.shape[0]
R3_len[3] = R3_F_mid.shape[0]
R4_len[3] = R4_F_mid.shape[0]
R5_len[3] = R5_F_mid.shape[0]

R1_F_low, R2_F_low, R3_F_low, R4_F_low, R5_F_low = strip_generator(dirr, "FreeGame_low")
R1_len[4] = R1_F_low.shape[0]
R2_len[4] = R2_F_low.shape[0]   
R3_len[4] = R3_F_low.shape[0]
R4_len[4] = R4_F_low.shape[0]
R5_len[4] = R5_F_low.shape[0]

#%% 抽籤系統相關函數
@jit('int64[:](int64)', nopython=True)
def initialize_ticket_pool(c1_num):
    """根據scatter數量初始化籤池"""
    if c1_num == 3:
        # 總共20支籤: 2支A表(1), 3支B表(2), 5支C表(3), 10支D表(4)
        ticket_pool = np.array([1,1, 2,2,2, 3,3,3,3,3, 4,4,4,4,4,4,4,4,4,4], dtype=np.int64)
    elif c1_num == 4:
        # 總共30支籤: 3支A表(1), 4支B表(2), 8支C表(3), 15支D表(4)
        ticket_pool = np.array([1,1,1, 2,2,2,2, 3,3,3,3,3,3,3,3, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4], dtype=np.int64)
    elif c1_num == 5:
        # 總共40支籤: 4支A表(1), 6支B表(2), 10支C表(3), 20支D表(4)
        a_tickets = np.ones(4, dtype=np.int64)
        b_tickets = np.full(6, 2, dtype=np.int64)
        c_tickets = np.full(10, 3, dtype=np.int64)
        d_tickets = np.full(20, 4, dtype=np.int64)
        ticket_pool = np.concatenate((a_tickets, b_tickets, c_tickets, d_tickets))
    else:
        ticket_pool = np.array([4], dtype=np.int64)  # 默認使用D表
    
    return ticket_pool

@jit('int64[:](int64)', nopython=True)
def get_retrigger_tickets(c1_num):
    """獲取retrigger時要添加的籤"""
    if c1_num == 3:
        # 加入2支B表、2支C表、6支D表
        return np.array([2,2, 3,3, 4,4,4,4,4,4], dtype=np.int64)
    elif c1_num == 4:
        # 加入3支B表、3支C表、9支D表
        return np.array([2,2,2, 3,3,3, 4,4,4,4,4,4,4,4,4], dtype=np.int64)
    elif c1_num == 5:
        # 加入4支B表、4支C表、12支D表
        b_tickets = np.full(4, 2, dtype=np.int64)
        c_tickets = np.full(4, 3, dtype=np.int64)
        d_tickets = np.full(12, 4, dtype=np.int64)
        return np.concatenate((b_tickets, c_tickets, d_tickets))
    else:
        return np.array([4], dtype=np.int64)

@jit('int64(int64)', nopython=True)
def get_pick_count(c1_num):
    """獲取每輪要抽取的籤數"""
    if c1_num == 3:
        return 10
    elif c1_num == 4:
        return 15
    elif c1_num == 5:
        return 20
    else:
        return 1

@jit('UniTuple(int64[:], 2)(int64[:], int64)', nopython=True)
def draw_tickets(ticket_pool, pick_count):
    """從籤池中抽取指定數量的籤"""
    drawn_tickets = np.empty(pick_count, dtype=np.int64)
    remaining_pool = ticket_pool.copy()
    
    for i in range(pick_count):
        if remaining_pool.shape[0] == 0:
            break
        idx = np.random.randint(remaining_pool.shape[0])
        drawn_tickets[i] = remaining_pool[idx]
        # 移除已抽取的籤
        remaining_pool = np.concatenate((remaining_pool[:idx], remaining_pool[idx+1:]))
    
    return drawn_tickets, remaining_pool

#%%
@jit('void(float64[:,:],int64,int64)', nopython=True, nogil=True)
def FreeSpin(arr_output_data, int_thread, N):
    rng = np.zeros(reel_num, np.int64)
    arr_result = np.zeros((window_size, reel_num), np.int64)
    arr_result_FG = np.zeros((window_size_FG, reel_num), np.int64)
    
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
            for i in range(window_size_FG):
                arr_result_FG[i, 0] = R1_F_special[(rng[0]+i) % R1_len[1]]
                arr_result_FG[i, 1] = R2_F_special[(rng[1]+i) % R2_len[1]]
                arr_result_FG[i, 2] = R3_F_special[(rng[2]+i) % R3_len[1]]
                arr_result_FG[i, 3] = R4_F_special[(rng[3]+i) % R4_len[1]]
                arr_result_FG[i, 4] = R5_F_special[(rng[4]+i) % R5_len[1]]
        elif state==2:
            for i in range(window_size_FG):
                arr_result_FG[i, 0] = R1_F_high[(rng[0]+i) % R1_len[2]]
                arr_result_FG[i, 1] = R2_F_high[(rng[1]+i) % R2_len[2]]
                arr_result_FG[i, 2] = R3_F_high[(rng[2]+i) % R3_len[2]]
                arr_result_FG[i, 3] = R4_F_high[(rng[3]+i) % R4_len[2]]
                arr_result_FG[i, 4] = R5_F_high[(rng[4]+i) % R5_len[2]]
        elif state==3:
            for i in range(window_size_FG):
                arr_result_FG[i, 0] = R1_F_mid[(rng[0]+i) % R1_len[3]]
                arr_result_FG[i, 1] = R2_F_mid[(rng[1]+i) % R2_len[3]]
                arr_result_FG[i, 2] = R3_F_mid[(rng[2]+i) % R3_len[3]]
                arr_result_FG[i, 3] = R4_F_mid[(rng[3]+i) % R4_len[3]]
                arr_result_FG[i, 4] = R5_F_mid[(rng[4]+i) % R5_len[3]]
        elif state==4:
            for i in range(window_size_FG):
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
        elif combo==10:
            combo_prob = combo10_prob
        elif combo>=11:
            combo_prob = combo11_prob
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
            combo1_prob_FG = combo1_prob_FG_special
            combo2_prob_FG = combo2_prob_FG_special
            combo5_prob_FG = combo5_prob_FG_special
            combo10_prob_FG = combo10_prob_FG_special
            combo11_prob_FG = combo11_prob_FG_special
        elif state == 2:  # high FreeGame模式
            combo1_prob_FG = combo1_prob_FG_high
            combo2_prob_FG = combo2_prob_FG_high
            combo5_prob_FG = combo5_prob_FG_high
            combo10_prob_FG = combo10_prob_FG_high
            combo11_prob_FG = combo11_prob_FG_high
        elif state == 3:  # mid FreeGame模式
            combo1_prob_FG = combo1_prob_FG_mid
            combo2_prob_FG = combo2_prob_FG_mid
            combo5_prob_FG = combo5_prob_FG_mid
            combo10_prob_FG = combo10_prob_FG_mid
            combo11_prob_FG = combo11_prob_FG_mid
        elif state == 4:  # low FreeGame模式
            combo1_prob_FG = combo1_prob_FG_low
            combo2_prob_FG = combo2_prob_FG_low
            combo5_prob_FG = combo5_prob_FG_low
            combo10_prob_FG = combo10_prob_FG_low
            combo11_prob_FG = combo11_prob_FG_low
        else:  
            combo1_prob_FG = combo1_prob_FG_low
            combo2_prob_FG = combo2_prob_FG_low
            combo5_prob_FG = combo5_prob_FG_low
            combo10_prob_FG = combo10_prob_FG_low
            combo11_prob_FG = combo11_prob_FG_low


        if combo==1:
            combo_prob = combo1_prob_FG
        elif combo>=2 and combo<5:
            combo_prob = combo2_prob_FG
        elif combo>=5 and combo<10:
            combo_prob = combo5_prob_FG
        elif combo==10:
            combo_prob = combo10_prob_FG
        elif combo>=11:
            combo_prob = combo11_prob_FG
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
            for j in range(window_size_FG):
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
                for j in range(window_size_FG):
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
        hit_array = np.zeros((window_size_FG,reel_num),np.int64)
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
                        for j in range(window_size_FG):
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
            
            # 前三場使用 high 表 (state=2)，之後使用 mid 表 (state=3)
            if current_spin <= 3:
                reel_state = 2  # high 表
            else:
                reel_state = 3  # mid 表
            
            #print('Free Spin',current_spin,'/',inin_game,'  使用Reel',reel_state)
            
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
            elif C1_num==5:
                if inin_game + 20 <= max_game:
                    inin_game += 20
                else:
                    inin_game = max_game
            
            total_win += win
            
        return total_win

    for k in range(N):
        checkpoint = N // 10
        if int_thread == int_cpu-1 and k % checkpoint == 0:  # print進度
            print((k // checkpoint)*10, '%')
            
        base_win,freegame_bool = BaseGame()
        
        record_func(record_win_basegame,base_win/payline)

        free_win = 0
        if freegame_bool>=3:
            count_free_game += 1
            free_win += FreeGame(freegame_bool)
            record_func(record_win_freegame,free_win/payline)
                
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
        
        record_func(record_win_overall,multiplier)
    
    # 保存新增的總贏分追蹤變數
    arr_output_data[7] = base_game_total_win
    arr_output_data[8] = free_game_total_win
    arr_output_data[9] = fg_3c1_total_win
    arr_output_data[10] = fg_3c1_count
    arr_output_data[11] = fg_4c1_total_win
    arr_output_data[12] = fg_4c1_count
    arr_output_data[13] = fg_5c1_total_win
    arr_output_data[14] = fg_5c1_count
#%%
TotalRound = 100000*10000 
# TotalRound = 10000000
#TotalRound = 100
func_nb_mt = make_multithread(FreeSpin,60,len(threshold),TotalRound)  # 增加到15行來追蹤更多數據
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
    
    # 匯集免費遊戲統計和觸發次數
    for i in range(len(finalReport)):
        if finalReport[i][3][0] > 0:  # 如果該執行緒有免費遊戲資料
            if i == 0:
                continue  # 跳過第一個（匯總目標）
            else:
                # 加權平均免費遊戲統計
                weight = finalReport[i][3][0] / (finalReport[0][3][0] + finalReport[i][3][0])
                for k in range(len(finalReport[0][1])):
                    finalReport[0][1][k] = finalReport[0][1][k] * (1-weight) + finalReport[i][1][k] * weight
                finalReport[0][3] += finalReport[i][3]  # 累加免費遊戲觸發次數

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
print("Standard Deviation : ","{:.4}".format(std[0]))
print("Volatility Index : ","{:.4}".format(std[0]*1.96))
print("Coefficient of Variation : ","{:.4}".format(std[0]/mean_rtp[0]))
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