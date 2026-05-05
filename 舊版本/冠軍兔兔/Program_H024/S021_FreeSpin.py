import numpy as np
from numba import jit
import multiprocessing
from Tool.S021_Box import strip_generator
from Tool.S021_Box import paytable
from Tool.S021_Box import window_size_FG,reel_num,payline,threshold,window_size_FG_super
from Tool.S021_Box import make_multithread,timefunc,plot
from Tool.S021_Box import combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
from Tool.S021_Box import combo1_prob_FG_special,combo2_prob_FG_special,combo5_prob_FG_special,combo10_prob_FG_special,combo26_prob_FG_special
from Tool.S021_Box import combo1_prob_FG_high,combo2_prob_FG_high,combo5_prob_FG_high,combo10_prob_FG_high,combo26_prob_FG_high
from Tool.S021_Box import combo1_prob_FG_mid,combo2_prob_FG_mid,combo5_prob_FG_mid,combo10_prob_FG_mid,combo26_prob_FG_mid
from Tool.S021_Box import combo1_prob_FG_low,combo2_prob_FG_low,combo5_prob_FG_low,combo10_prob_FG_low,combo26_prob_FG_low
from Tool.S021_Box import combo1_prob_FG_special_s,combo2_prob_FG_special_s,combo5_prob_FG_special_s,combo10_prob_FG_special_s,combo26_prob_FG_special_s
from Tool.S021_Box import combo1_prob_FG_high_s,combo2_prob_FG_high_s,combo5_prob_FG_high_s,combo10_prob_FG_high_s,combo26_prob_FG_high_s
from Tool.S021_Box import combo1_prob_FG_mid_s,combo2_prob_FG_mid_s,combo5_prob_FG_mid_s,combo10_prob_FG_mid_s,combo26_prob_FG_mid_s
from Tool.S021_Box import combo1_prob_FG_low_s,combo2_prob_FG_low_s,combo5_prob_FG_low_s,combo10_prob_FG_low_s,combo26_prob_FG_low_s
import pandas as pd

global window_size_FG,reel_num,payline,window_size_FG_super
global combo1_prob,combo2_prob,combo5_prob,combo10_prob,combo26_prob
global combo1_prob_FG_special,combo2_prob_FG_special,combo5_prob_FG_special,combo10_prob_FG_special,combo26_prob_FG_special
global combo1_prob_FG_high,combo2_prob_FG_high,combo5_prob_FG_high,combo10_prob_FG_high,combo26_prob_FG_high
global combo1_prob_FG_mid,combo2_prob_FG_mid,combo5_prob_FG_mid,combo10_prob_FG_mid,combo26_prob_FG_mid
global combo1_prob_FG_low,combo2_prob_FG_low,combo5_prob_FG_low,combo10_prob_FG_low,combo26_prob_FG_low
global combo1_prob_FG_special_s,combo2_prob_FG_special_s,combo5_prob_FG_special_s,combo10_prob_FG_special_s,combo26_prob_FG_special_s
global combo1_prob_FG_high_s,combo2_prob_FG_high_s,combo5_prob_FG_high_s,combo10_prob_FG_high_s,combo26_prob_FG_high_s
global combo1_prob_FG_mid_s,combo2_prob_FG_mid_s,combo5_prob_FG_mid_s,combo10_prob_FG_mid_s,combo26_prob_FG_mid_s
global combo1_prob_FG_low_s,combo2_prob_FG_low_s,combo5_prob_FG_low_s,combo10_prob_FG_low_s,combo26_prob_FG_low_s
global paytable
global threshold

global R1, R2, R3, R4, R5
global R1_F_special, R2_F_special, R3_F_special, R4_F_special, R5_F_special
global R1_F_high, R2_F_high, R3_F_high, R4_F_high, R5_F_high
global R1_F_mid, R2_F_mid, R3_F_mid, R4_F_mid, R5_F_mid
global R1_F_low, R2_F_low, R3_F_low, R4_F_low, R5_F_low
global R1_len, R2_len, R3_len, R4_len, R5_len
global int_cpu


is_super = False

window_size_FG_current = window_size_FG
if is_super:
    window_size_FG_current = window_size_FG_super
else:
    window_size_FG_current = window_size_FG

mode = ['special',  # Special
        'high',     # High
        'mid',      # Mid
        'low']      # Low

imode = 0
# i = 1

#Processing information
int_cpu = multiprocessing.cpu_count()


dirr = 'game.xlsx'

if is_super == False:

    R1, R2, R3, R4, R5 = strip_generator(dirr, 'FreeGame_' + mode[imode])
else:
    R1, R2, R3, R4, R5 = strip_generator(dirr, 'FreeGame_' + mode[imode] + '_super')

R1_len = R1.shape[0]
R2_len = R2.shape[0]
R3_len = R3.shape[0]
R4_len = R4.shape[0]
R5_len = R5.shape[0]

if is_super == False:
    if mode[imode] == 'special':
        combo1_prob_FG = combo1_prob_FG_special
        combo2_prob_FG = combo2_prob_FG_special
        combo5_prob_FG = combo5_prob_FG_special
        combo10_prob_FG = combo10_prob_FG_special
        combo26_prob_FG = combo26_prob_FG_special
    elif mode[imode] == 'high':
        combo1_prob_FG = combo1_prob_FG_high
        combo2_prob_FG = combo2_prob_FG_high
        combo5_prob_FG = combo5_prob_FG_high
        combo10_prob_FG = combo10_prob_FG_high
        combo26_prob_FG = combo26_prob_FG_high
    elif mode[imode] == 'mid':
        combo1_prob_FG = combo1_prob_FG_mid
        combo2_prob_FG = combo2_prob_FG_mid
        combo5_prob_FG = combo5_prob_FG_mid
        combo10_prob_FG = combo10_prob_FG_mid
        combo26_prob_FG = combo26_prob_FG_mid
    elif mode[imode] == 'low':
        combo1_prob_FG = combo1_prob_FG_low
        combo2_prob_FG = combo2_prob_FG_low
        combo5_prob_FG = combo5_prob_FG_low
        combo10_prob_FG = combo10_prob_FG_low
        combo26_prob_FG = combo26_prob_FG_low
    else:
        print('Mode Error')
else:

    if mode[imode] == 'special':
        combo1_prob_FG = combo1_prob_FG_special_s
        combo2_prob_FG = combo2_prob_FG_special_s
        combo5_prob_FG = combo5_prob_FG_special_s
        combo10_prob_FG = combo10_prob_FG_special_s
        combo26_prob_FG = combo26_prob_FG_special_s
    elif mode[imode] == 'high':
        combo1_prob_FG = combo1_prob_FG_high_s
        combo2_prob_FG = combo2_prob_FG_high_s
        combo5_prob_FG = combo5_prob_FG_high_s
        combo10_prob_FG = combo10_prob_FG_high_s
        combo26_prob_FG = combo26_prob_FG_high_s
    elif mode[imode] == 'mid':
        combo1_prob_FG = combo1_prob_FG_mid_s
        combo2_prob_FG = combo2_prob_FG_mid_s
        combo5_prob_FG = combo5_prob_FG_mid_s
        combo10_prob_FG = combo10_prob_FG_mid_s
        combo26_prob_FG = combo26_prob_FG_mid_s
    elif mode[imode] == 'low':
        combo1_prob_FG = combo1_prob_FG_low_s
        combo2_prob_FG = combo2_prob_FG_low_s
        combo5_prob_FG = combo5_prob_FG_low_s
        combo10_prob_FG = combo10_prob_FG_low_s
        combo26_prob_FG = combo26_prob_FG_low_s
    else:
        print('Mode Error')

symbol_str = ['WW','C1','M1','M2','M3','M4','M5','M6','M7','M8','M9']
#%%
@jit('void(float64[:,:],int64,int64)', nopython=True, nogil=True)
def FreeSpin(arr_output_data, int_thread, N):
    rng = np.zeros(reel_num, np.int64)

    arr_result = np.zeros((window_size_FG_current, reel_num), np.int64)

    YO = np.zeros((3, 4), np.int64)
    
    record_win = arr_output_data[0]
    #record_win[0] = 0X
    #record_win[1] = 0~0.5X
    #...
    count_free_game = arr_output_data[1]
    combo_record = arr_output_data[2]
    
    coin_out = arr_output_data[3]
    feature_count = arr_output_data[4]
    feature_combo = arr_output_data[5]
    
    # 新增每次spin的區間統計追蹤
    spin_interval_counts = arr_output_data[6]  # 每個區間出現次數
    spin_interval_scores = arr_output_data[7]  # 每個區間的累積分數
    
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

    def record_spin_interval(multiplier):
        # 記錄每次spin的倍率區間分佈
        for i in range(threshold.shape[0]-1):
            if multiplier <= threshold[i]:
                spin_interval_counts[i] += 1
                spin_interval_scores[i] += multiplier
                break
            elif threshold[i] < multiplier <= threshold[i+1]:
                spin_interval_counts[i+1] += 1
                spin_interval_scores[i+1] += multiplier
                break    

    def RNG_generator():
        rng[0] = np.random.randint(R1_len)
        rng[1] = np.random.randint(R2_len)
        rng[2] = np.random.randint(R3_len)
        rng[3] = np.random.randint(R4_len)
        rng[4] = np.random.randint(R5_len)

    def arr_result_generator():
        for i in range(window_size_FG_current):
            arr_result[i, 0] = R1[(rng[0]+i) % R1_len]
            arr_result[i, 1] = R2[(rng[1]+i) % R2_len]
            arr_result[i, 2] = R3[(rng[2]+i) % R3_len]
            arr_result[i, 3] = R4[(rng[3]+i) % R4_len]
            arr_result[i, 4] = R5[(rng[4]+i) % R5_len]

    def Combo_calculator(combo,reel):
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
            for j in range(window_size_FG_current):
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
            for j in range(window_size_FG_current):
                if arr_result[j][i+1] in symbol:
                    arr_result[j][i+1] = 0


    def calculate_win(array):
        pay = 0
        col_first = np.unique(array[:, 0])
        hit_array = np.zeros((window_size_FG_current,reel_num),np.int64)
        feature_hit = np.zeros((3),np.int64)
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
                    if symbol==2:
                        feature_hit[line-3] += mul_
                    #print(symbol,mul_,line)
                    for i in range(line):
                        for j in range(window_size_FG_current):
                            if (array[j][i]==0 or array[j][i]==symbol) and array[j][i]!=1:
                                hit_array[j][i] = 1
            else:
                pass
                            
        return pay,combo_flag,hit_array,feature_hit

    for k in range(N):
        checkpoint = N // 10
        if int_thread == int_cpu-1 and k % checkpoint == 0:  # print進度
            print((k // checkpoint)*10, '%')
            
        RNG_generator()
        arr_result_generator()
        # print('================================')
        # print(arr_result)
        combo_count = 0
        
        win,combo_flag,hit_array,feature = calculate_win(arr_result)

        # print('base win',win)
        #print(k)
        #YO[0,0] += feature[0]
        #YO[1,0] += feature[1]
        #YO[2,0] += feature[2]
        while combo_flag:
            combo_count+=1
            
            Combo_change(combo_count,hit_array)
            Feature_change(combo_count)
            # print("Combo : ",combo_count)
            # print(hit_array)
            # print('arr_result',arr_result)
            combo_win,combo_flag,hit_array,feature = calculate_win(arr_result)
            
            # print('combo win',combo_win)
            if combo_win>0:
                feature_count[combo_count-1]+=1
            
            win += combo_win
            
            #if combo_count>=10:
                #YO[0,3] += feature[0]
                #YO[1,3] += feature[1]
                #YO[2,3] += feature[2]            
            #elif combo_count>=5:
                #YO[0,2] += feature[0]
                #YO[1,2] += feature[1]
                #YO[2,2] += feature[2]
            #elif combo_count>=2:
                #print(feature)
                #YO[0,1] += feature[0]
                #YO[1,1] += feature[1]
                #YO[2,1] += feature[2]
            #elif combo_count>=1:
                #print(feature)
                #YO[0,0] += feature[0]
                #YO[1,0] += feature[1]
                #YO[2,0] += feature[2]

            #print(arr_result)
            #print(combo_win)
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
            
        # print('total win',win)
            
        C1_num = (arr_result==1).sum()
        if C1_num>=3:
            count_free_game += 1
        else:
            pass
                
        coin_out += win
        multiplier = win/payline
        

        record_func(record_win,multiplier)
        record_spin_interval(multiplier)  # 記錄每次spin的區間統計
    #YO = YO/N
    #YO[0,:] = YO[0,:]*paytable[2][2]*100/50
    #YO[1,:] = YO[1,:]*paytable[2][3]*100/50
    #YO[2,:] = YO[2,:]*paytable[2][4]*100/50
    #print(YO)        
#%%
TotalRound = 10000*10000
# TotalRound = 500000
func_nb_mt = make_multithread(FreeSpin,62,len(threshold),TotalRound)  # 從60改為62來適應新的數據追蹤
finalReport, finialDuration = timefunc("Duration: ", func_nb_mt)

#%%
# 多執行緒結果匯集
if len(finalReport) > 1:  # 如果有多個執行緒
    # 匯集所有執行緒的結果
    for j in range(1, len(finalReport)):
        # 匯集陣列型統計 (直接相加)
        finalReport[0][0] += finalReport[j][0]  # 獲勝分布統計 (record_win)
        finalReport[0][2] += finalReport[j][2]  # Combo等級統計 (combo_record)
        finalReport[0][4] += finalReport[j][4]  # 特殊功能觸發次數 (feature_count)
        finalReport[0][5] += finalReport[j][5]  # Combo觸發次數 (feature_combo)
        finalReport[0][6] += finalReport[j][6]  # 每次spin區間次數 (spin_interval_counts)
        finalReport[0][7] += finalReport[j][7]  # 每次spin區間分數 (spin_interval_scores)
        
        # 匯集標量型統計 (直接相加)
        finalReport[0][1] += finalReport[j][1]  # Retrigger觸發次數 (count_free_game)
        finalReport[0][3] += finalReport[j][3]  # 總贏分 (coin_out)

finalReport = finalReport[0]

win_record = finalReport[0]/TotalRound
# plot(win_record,"Free Spin",True)

print('========================================================')
# print("Free Spin RTP : ",(finalReport[3][0]/TotalRound/payline))
# print("Free Spin RTP : ",(finalReport[3][0]/TotalRound))
print("Free Spin RTP : ","{:.4%}".format(finalReport[3][0]/TotalRound/payline))
print('free game win',finalReport[3][0],'total round',TotalRound)
print("Retrigger觸發率 : ","{:.4%}".format(finalReport[1][0]/TotalRound))
print("Combo Level 1 觸發率 : ","{:.2%}".format(finalReport[2][0]/TotalRound))
print("Combo Level 2 觸發率 : ","{:.2%}".format(finalReport[2][1]/TotalRound))
print("Combo Level 3 觸發率 : ","{:.2%}".format(finalReport[2][2]/TotalRound))
print("Combo Level 4 觸發率 : ","{:.2%}".format(finalReport[2][3]/TotalRound))
print("Combo Level 5 觸發率 : ","{:.2%}".format(finalReport[2][4]/TotalRound))
print('========================================================')
#%%
# 詳細的Combo統計輸出
print('========================================================')
print("Combo 詳細統計:")
print('========================================================')
for i in range(50):
    if finalReport[5][i] > 0:  # 只顯示有觸發的Combo等級
        total_combo = int(finalReport[5][i])      # 總觸發次數
        win_combo = int(finalReport[4][i])        # 有獲勝次數
        hit_rate = win_combo / total_combo        # 命中率
        
        print(f"Combo {i+1} = {hit_rate:.2%}    ({win_combo} / {total_combo})")
        # print(f"進入 Combo {i+1} 次數 {total_combo} 次，Combo {i+1} 有贏分的次數 {win_combo} 次，輸出 Combo {i+1} = {hit_rate:.2%}")
print('========================================================')

# Excel輸出功能 - 每次spin區間統計分析
def calculate_spin_interval_averages(finalReport, TotalRound, threshold):
    """計算每次spin區間的詳細統計並輸出到Excel"""
    
    # 獲取區間統計數據
    spin_interval_counts = finalReport[6]  # 每個區間出現次數
    spin_interval_scores = finalReport[7]  # 每個區間累積分數
    
    # 創建DataFrame
    interval_data = []
    
    for i in range(len(threshold)-1):
        if i == 0:
            interval_name = f"0 ~ {threshold[i]:.1f}X"
        else:
            interval_name = f"{threshold[i-1]:.1f}X ~ {threshold[i]:.1f}X"
        
        count = int(spin_interval_counts[i])
        total_score = spin_interval_scores[i]
        
        # 計算統計
        frequency = count / TotalRound if TotalRound > 0 else 0
        average_score = total_score / count if count > 0 else 0
        contribution = total_score / TotalRound if TotalRound > 0 else 0
        
        interval_data.append({
            '倍率區間': interval_name,
            '出現次數': count,
            '出現頻率(%)': f"{frequency*100:.4f}%",
            '區間總分數': f"{total_score:.2f}",
            '區間平均分數': f"{average_score:.4f}",
            '對總RTP貢獻': f"{contribution:.6f}",
            '貢獻百分比(%)': f"{contribution*100/payline:.4f}%" if payline > 0 else "0.0000%"
        })
    
    # 創建DataFrame
    df = pd.DataFrame(interval_data)
    
    # 添加匯總行
    total_counts = int(sum(spin_interval_counts))
    total_scores = sum(spin_interval_scores)
    summary_row = {
        '倍率區間': '總計',
        '出現次數': total_counts,
        '出現頻率(%)': f"{100.0:.4f}%",
        '區間總分數': f"{total_scores:.2f}",
        '區間平均分數': f"{total_scores/total_counts if total_counts > 0 else 0:.4f}",
        '對總RTP貢獻': f"{total_scores/TotalRound if TotalRound > 0 else 0:.6f}",
        '貢獻百分比(%)': f"{(total_scores/TotalRound)*100/payline if TotalRound > 0 and payline > 0 else 0:.4f}%"
    }
    
    # 使用pd.concat來添加匯總行
    summary_df = pd.DataFrame([summary_row])
    df = pd.concat([df, summary_df], ignore_index=True)
    
    # 創建模式名稱
    mode_name = mode[imode] if imode < len(mode) else "unknown"
    
    # 輸出到Excel
    if is_super:
        mode_name += "_super"
    filename = f"FreeSpin_{mode_name}_Spin_Interval_Analysis.xlsx"
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='每次Spin區間統計', index=False)
        
        # 獲取worksheet來調整格式
        worksheet = writer.sheets['每次Spin區間統計']
        
        # 調整列寬
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 20)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    print(f"每次Spin區間統計已輸出到: {filename}")
    print(f"總Spin次數: {TotalRound:,}")
    print(f"區間統計覆蓋率: {total_counts/TotalRound*100:.2f}%" if TotalRound > 0 else "N/A")

# 執行Excel輸出
calculate_spin_interval_averages(finalReport, TotalRound, threshold)