import numpy as np
from numba import jit
import multiprocessing
from Tool.S021_Box import strip_generator
from Tool.S021_Box import paytable
from Tool.S021_Box import window_size,reel_num,payline,threshold
from Tool.S021_Box import make_multithread,timefunc,plot
from Tool.S021_Box import combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
import pandas as pd

global window_size,reel_num,payline
global combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
global paytable
global threshold

global R1, R2, R3, R4, R5
global R1_len, R2_len, R3_len, R4_len, R5_len
global int_cp

#Processing information
int_cpu = multiprocessing.cpu_count()


dirr = 'game.xlsx'
R1, R2, R3, R4, R5 = strip_generator(dirr, 'BaseGame')
R1_len = R1.shape[0]
R2_len = R2.shape[0]
R3_len = R3.shape[0]
R4_len = R4.shape[0]
R5_len = R5.shape[0]

symbol_str = ['WW','C1','M1','M2','M3','M4','M5','M6','M7','M8','M9']


def BaseGame_spin(N):
    rng = np.zeros(reel_num, np.int64)
    arr_result = np.zeros((window_size, reel_num), np.int64)
    

    def RNG_generator():
        rng[0] = np.random.randint(R1_len)
        rng[1] = np.random.randint(R2_len)
        rng[2] = np.random.randint(R3_len)
        rng[3] = np.random.randint(R4_len)
        rng[4] = np.random.randint(R5_len)

    def arr_result_generator():
        for i in range(window_size):
            arr_result[i, 0] = R1[(rng[0]+i) % R1_len]
            arr_result[i, 1] = R2[(rng[1]+i) % R2_len]
            arr_result[i, 2] = R3[(rng[2]+i) % R3_len]
            arr_result[i, 3] = R4[(rng[3]+i) % R4_len]
            arr_result[i, 4] = R5[(rng[4]+i) % R5_len]

    def Combo_calculator(combo,reel):
        # print('REEL : ',reel+1)
        if combo==1:
            combo_prob = combo1_prob
            # print('使用第1權重表')
        elif combo>=2 and combo<5:
            combo_prob = combo2_prob
            # print('使用第2權重表')
        elif combo>=5 and combo<10:
            combo_prob = combo5_prob
            # print('使用第3權重表')
        elif combo>=10 and combo<26:
            combo_prob = combo10_prob
            # print('使用第4權重表')
        elif combo>=26:
            combo_prob = combo26_prob
            # print('使用第5權重表')
        else:
            combo_prob = combo1_prob
            # print('YO~~~')
            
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
                        #print('啊啊啊啊有C1')
                        symbol = Combo_calculator(combo,i)
                    arr_result[j][i] = symbol

    def Feature_change(combo):
        combo = combo
        symbol = np.array([0])
        if combo>=2 and combo<5:
            # print("Combo 2觸發")
            symbol = np.array([4])
        elif combo>=5 and combo<10:
            # print("Combo 5觸發")
            symbol = np.array([4,3])
        elif combo>=10:
            # print("Combo 10觸發")
            symbol = np.array([4,3,2])   
        for i in range(reel_num-1):
            for j in range(window_size):
                if arr_result[j][i+1] in symbol:
                    arr_result[j][i+1] = 0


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
                if line >= 3:
                    combo_flag = True
                    pay += paytable[symbol][line-1]*mul_
                    # print("Symbol:",symbol_str[symbol],mul_,"條",line,"連線")
                    for i in range(line):
                        for j in range(window_size):
                            if (array[j][i]==0 or array[j][i]==symbol) and array[j][i]!=1:
                                hit_array[j][i] = 1
            else:
                pass
                            

        return pay,combo_flag,hit_array
    
    for k in range(N):        
        RNG_generator()
        arr_result_generator()
        # print('============== SPIN:',k+1,'===============')
        # print("原輪帶:")
        # print(arr_result)
        
        win,combo_flag,hit_array = calculate_win(arr_result)
        
        # print("贏分:",win)
        
        combo_count = 0
        print(k)
        while combo_flag:
            combo_count+=1
            Feature_change(combo_count)
            Combo_change(combo_count,hit_array)
            # print("*****")
            # print("Combo : ",combo_count)
            print(arr_result)
            combo_win,combo_flag,hit_array = calculate_win(arr_result)
            win += combo_win
            # print("贏分:",combo_win)

            
        C1_num = (arr_result==1).sum()
        if C1_num>=3:
            print("***中Free Game啦***")
        else:
            pass
#%%
@jit('void(float64[:,:],int64,int64)', nopython=True, nogil=True)
def BaseGame(arr_output_data, int_thread, N):
    rng = np.zeros(reel_num, np.int64)
    arr_result = np.zeros((window_size, reel_num), np.int64)
    
    record_win = arr_output_data[0]
    #record_win[0] = 0X
    #record_win[1] = 0~0.5X
    #...
    count_free_game = arr_output_data[1]
    combo_record = arr_output_data[2]
    
    coin_out = arr_output_data[3]
    
    feature_count = arr_output_data[4]
    feature_combo = arr_output_data[5]
    
    # 新增：每次spin的區間統計 (從第6行開始)
    spin_interval_counts = arr_output_data[6]  # 每次spin的倍率區間出現次數
    spin_interval_scores = arr_output_data[7]  # 每次spin的倍率區間總贏分
    
    # 新增：Base Game C1>=3統計 (從第8行開始)
    bg_c1_3plus_count = arr_output_data[8]  # Base Game C1>=3的次數
    bg_c1_3plus_total_win = arr_output_data[9]  # Base Game C1>=3時的總贏分
    
    
    def record_func(record_,score):
        for i in range(threshold.shape[0]-1):
            if (score)<=threshold[i]:
                record_win[i] += 1
                break
            elif threshold[i]<(score) and (score)<=threshold[i+1]:
                record_win[i+1] += 1
                break
            else:
                pass
    
    def record_spin_interval(spin_counts_, spin_scores_, score):
        """記錄每次spin的倍率區間"""
        for i in range(threshold.shape[0]-1):
            if (score)<=threshold[i]:
                spin_counts_[i] += 1
                spin_scores_[i] += score
                break
            elif threshold[i]<(score) and (score)<=threshold[i+1]:
                spin_counts_[i+1] += 1
                spin_scores_[i+1] += score
                break
            else:
                pass    

    def RNG_generator():
        rng[0] = np.random.randint(R1_len)
        rng[1] = np.random.randint(R2_len)
        rng[2] = np.random.randint(R3_len)
        rng[3] = np.random.randint(R4_len)
        rng[4] = np.random.randint(R5_len)

    def arr_result_generator():
        for i in range(window_size):
            arr_result[i, 0] = R1[(rng[0]+i) % R1_len]
            arr_result[i, 1] = R2[(rng[1]+i) % R2_len]
            arr_result[i, 2] = R3[(rng[2]+i) % R3_len]
            arr_result[i, 3] = R4[(rng[3]+i) % R4_len]
            arr_result[i, 4] = R5[(rng[4]+i) % R5_len]

    def Combo_calculator(combo,reel):
        if combo>=1 and combo<2:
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
            # print('YO~~~')
            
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
                    while check_C1==1 and symbol==1:
                        symbol = Combo_calculator(combo,i)
                    arr_result[j][i] = symbol
                    check_C1 = (arr_result[:,i]==1).sum()

    def Feature_change(combo):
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
        for i in range(reel_num-1):
            for j in range(window_size):
                if arr_result[j][i+1] in symbol:
                    arr_result[j][i+1] = 0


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
                if line >= 3:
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

    
    for k in range(N):
        checkpoint = N // 10
        if int_thread == int_cpu-1 and k % checkpoint == 0:  # print進度
            print((k // checkpoint)*10, '%')

        RNG_generator()
        arr_result_generator()
        #print('================================')
        #print(arr_result)
        combo_count = 0

        win,combo_flag,hit_array = calculate_win(arr_result)
        #print(win)
        #print(hit_array)     
        while combo_flag:
            combo_count+=1
            Feature_change(combo_count)
            Combo_change(combo_count,hit_array)
            #print("Combo : ",combo_count)
            #print(arr_result)
            combo_win,combo_flag,hit_array = calculate_win(arr_result)
            #print(hit_array)
            #print(combo_win)
            
            win += combo_win
            
            if combo_win>0:
                feature_count[combo_count-1]+=1
            
            feature_combo[combo_count-1] += 1
            
        if combo_count>=1:
            combo_record[0] += 1
        if combo_count>=2:
            combo_record[1] += 1
        if combo_count>=5:
            combo_record[2] += 1
        if combo_count>=10:
            combo_record[3] += 1
        if combo_count>=26:
            combo_record[4] += 1
            
        C1_num = (arr_result==1).sum()
        
        # 統計Base Game C1>=3的情況
        if C1_num>=3:
            count_free_game += 1
            bg_c1_3plus_count += 1
            bg_c1_3plus_total_win += win
        else:
            pass
                
        coin_out += win
        multiplier = win/payline
        
        record_func(record_win,multiplier)
        
        # 記錄每次spin的區間統計
        record_spin_interval(spin_interval_counts, spin_interval_scores, multiplier)   
#%%
# TotalRound = 10000*10000
TotalRound = 1000000000
func_nb_mt = make_multithread(BaseGame,65,len(threshold),TotalRound)  # 增加到65行來追蹤新統計
finalReport, finialDuration = timefunc("Duration: ", func_nb_mt)

#%%

for j in range(int_cpu-1):
    finalReport[0][0] += finalReport[j+1][0]
    finalReport[0][2] += finalReport[j+1][2]
    finalReport[0][4] += finalReport[j+1][4]  # feature_count
    finalReport[0][5] += finalReport[j+1][5]  # feature_combo
    finalReport[0][6] += finalReport[j+1][6]  # spin_interval_counts
    finalReport[0][7] += finalReport[j+1][7]  # spin_interval_scores
    finalReport[0][8] += finalReport[j+1][8]  # bg_c1_3plus_count
    finalReport[0][9] += finalReport[j+1][9]  # bg_c1_3plus_total_win

s = np.zeros((2, 1), np.float64)
for i in range(int_cpu):
    s[0]+=(finalReport[i][1][0])
    s[1]+=(finalReport[i][3][0])
finalReport[0][1] = s[0]
finalReport[0][3] = s[1]

finalReport = finalReport[0]

win_record = finalReport[0]/TotalRound
#plot(win_record,"Base Game",True)

print('========================================================')
print("Base Game RTP : ","{:.4%}".format(finalReport[3][0]/TotalRound/payline))
print("Free Game觸發率 : ","{:.4%}".format(finalReport[1][0]/TotalRound))
print("Base Game C1>=3 觸發次數 : ","{:,}".format(int(finalReport[8][0])))
print("Base Game C1>=3 觸發率 : ","{:.4%}".format(finalReport[8][0]/TotalRound))
print("Base Game C1>=3 平均贏分 : ","{:.4f}".format(finalReport[9][0]/finalReport[8][0]/payline) if finalReport[8][0]>0 else "N/A")
print("Base Game C1>=3 RTP : ","{:.4%}".format(finalReport[9][0]/(finalReport[8][0]*payline)) if finalReport[8][0]>0 else "N/A")
print('========================================================')
print("Combo Level 1 觸發率 : ","{:.2%}".format(finalReport[2][0]/TotalRound))
print("Combo Level 2 觸發率 : ","{:.2%}".format(finalReport[2][1]/TotalRound))
print("Combo Level 3 觸發率 : ","{:.2%}".format(finalReport[2][2]/TotalRound))
print("Combo Level 4 觸發率 : ","{:.2%}".format(finalReport[2][3]/TotalRound))
print("Combo Level 5 觸發率 : ","{:.2%}".format(finalReport[2][4]/TotalRound))
print('========================================================')
#%%
for i in range(30):
    print(i+1,"Hit rate : ","{:.2%}".format(finalReport[4][i]/finalReport[5][i]))

#%% Excel輸出功能 - 每次spin的區間統計
def calculate_spin_interval_averages(spin_counts, spin_scores, data_type):
    """計算每次spin的倍率區間統計"""
    interval_data = []
    
    for i in range(len(spin_counts)):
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
        count = int(spin_counts[i])
        total_score = float(spin_scores[i])
        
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
            '觸發機率': f"{count/TotalRound*100:.2f}%" if TotalRound > 0 else "0.00%"
        })
    
    return interval_data

# 計算每次spin的區間數據
spin_interval_data = calculate_spin_interval_averages(
    finalReport[6], finalReport[7], "Base Game Spin Intervals"
)

# 創建Excel檔案並輸出
with pd.ExcelWriter('BaseGame_Spin_Interval_Analysis.xlsx', engine='openpyxl') as writer:
    # 每次spin區間統計工作表
    spin_df = pd.DataFrame(spin_interval_data)
    spin_df.to_excel(writer, sheet_name='Spin Intervals', index=False)
    
    # 統計摘要工作表
    summary_data = {
        '統計項目': ['Base Game RTP', 'Free Game觸發率', 'Base Game C1>=3觸發率', 'Base Game C1>=3 RTP', 
                    'Combo Level 1觸發率', 'Combo Level 2觸發率', 'Combo Level 3觸發率', 
                    'Combo Level 4觸發率', 'Combo Level 5觸發率'],
        '數值': [f"{finalReport[3][0]/TotalRound/payline:.4%}",
                f"{finalReport[1][0]/TotalRound:.4%}",
                f"{finalReport[8][0]/TotalRound:.4%}",
                f"{finalReport[9][0]/(finalReport[8][0]*payline):.4%}" if finalReport[8][0]>0 else "N/A",
                f"{finalReport[2][0]/TotalRound:.2%}",
                f"{finalReport[2][1]/TotalRound:.2%}",
                f"{finalReport[2][2]/TotalRound:.2%}",
                f"{finalReport[2][3]/TotalRound:.2%}",
                f"{finalReport[2][4]/TotalRound:.2%}"],
        '總次數': [f"{TotalRound}",
                  f"{int(finalReport[1][0])}",
                  f"{int(finalReport[8][0])}",
                  f"{int(finalReport[8][0])}",
                  f"{int(finalReport[2][0])}",
                  f"{int(finalReport[2][1])}",
                  f"{int(finalReport[2][2])}",
                  f"{int(finalReport[2][3])}",
                  f"{int(finalReport[2][4])}"]
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='統計摘要', index=False)

print("已輸出Excel報告：BaseGame_Spin_Interval_Analysis.xlsx")
print("包含工作表：Spin Intervals（每次spin區間統計）、統計摘要")