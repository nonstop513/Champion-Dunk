"""
Parsheet 參數抽取程式 v2
從 H018192R-1.0.0.4.xlsx 抽取所有模擬需要的參數，輸出成 data.json
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


class ParsheetExtractor:
    # 符號對照表
    SYMBOL_MAP = {
        'WW': 0, 'C1': 1, 'M1': 2, 'M2': 3, 'M3': 4,
        'M4': 5, 'M5': 6, 'M6': 7, 'M7': 8, 'M8': 9, 'M9': 10
    }

    SYMBOL_LIST = ['WW', 'C1', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9']

    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        self.xl = pd.ExcelFile(excel_path)
        self.data = {}

    def extract_all(self) -> dict:
        """抽取所有參數"""
        print(f"讀取 Parsheet: {self.excel_path}")
        print(f"共 {len(self.xl.sheet_names)} 個 sheets")

        # 1. 遊戲基本設定
        self._extract_game_config()

        # 2. 賠付表
        self._extract_paytable()

        # 3. Base Game 參數
        self._extract_base_game()

        # 4. Free Game 參數 (4種模式)
        self._extract_free_game()

        # 5. Free Game Super 參數
        self._extract_free_game_super()

        return self.data

    def _extract_game_config(self):
        """抽取遊戲基本設定"""
        print("\n[1] 抽取遊戲設定...")

        df = pd.read_excel(self.xl, sheet_name='Overview', header=None)

        self.data['config'] = {
            'window_size': 3,
            'window_size_fg': 4,
            'window_size_fg_super': 6,
            'reel_num': 5,
            'payline': 100,
        }

        # 從 Excel 讀取 RTP
        for i in range(len(df)):
            row = df.iloc[i]
            if row[0] == 'Coin' and row[1] == 'Multiway':
                next_row = df.iloc[i + 1]
                self.data['config']['coin'] = int(next_row[0])
                self.data['config']['multiway'] = int(next_row[1])
                self.data['config']['target_rtp'] = float(next_row[2])
                break

        print(f"  - 視窗大小: {self.data['config']['window_size']}x{self.data['config']['reel_num']}")
        print(f"  - 目標 RTP: {self.data['config'].get('target_rtp', 'N/A')}")

    def _extract_paytable(self):
        """抽取賠付表"""
        print("\n[2] 抽取賠付表...")

        df = pd.read_excel(self.xl, sheet_name='Overview', header=None)

        # 賠付表: [1連, 2連, 3連, 4連, 5連]
        paytable = {s: [0, 0, 0, 0, 0] for s in self.SYMBOL_LIST}

        w_to_m = {'W1': 'M1', 'W2': 'M2', 'W3': 'M3',
                  'W4': 'M4', 'W5': 'M5', 'W6': 'M6',
                  'W7': 'M7', 'W8': 'M8', 'W9': 'M9'}

        for i in range(len(df)):
            row = df.iloc[i]

            if row[1] == 'W1' and row[2] == 'W2' and row[3] == 'W3':
                for j, line_idx in enumerate([4, 3, 2]):
                    pay_row = df.iloc[i + 1 + j]
                    paytable['M1'][line_idx] = int(pay_row[1])
                    paytable['M2'][line_idx] = int(pay_row[2])
                    paytable['M3'][line_idx] = int(pay_row[3])

            if row[1] == 'W4' and row[2] == 'W5' and row[3] == 'W6':
                for j, line_idx in enumerate([4, 3, 2]):
                    pay_row = df.iloc[i + 1 + j]
                    paytable['M4'][line_idx] = int(pay_row[1])
                    paytable['M5'][line_idx] = int(pay_row[2])
                    paytable['M6'][line_idx] = int(pay_row[3])

            if row[1] == 'W7' and row[2] == 'W8' and row[3] == 'W9':
                for j, line_idx in enumerate([4, 3, 2]):
                    pay_row = df.iloc[i + 1 + j]
                    paytable['M7'][line_idx] = int(pay_row[1])
                    paytable['M8'][line_idx] = int(pay_row[2])
                    paytable['M9'][line_idx] = int(pay_row[3])

        self.data['paytable'] = paytable

        print(f"  - M1 賠付: {paytable['M1']}")
        print(f"  - M9 賠付: {paytable['M9']}")

    def _extract_base_game(self):
        """抽取 Base Game 參數"""
        print("\n[3] 抽取 Base Game 參數...")

        df = pd.read_excel(self.xl, sheet_name='BaseGameSymbol', header=None)

        base_game = {
            'reel_strips': self._extract_reel_strips_fixed(df, reel_col_start=10, data_row_start=3),
            'combo_weights': self._extract_all_combo_weights(df, weight_col_start=29)
        }

        self.data['base_game'] = base_game

        r1_len = len(base_game['reel_strips'].get('R1', []))
        print(f"  - 輪帶長度: R1={r1_len}, R5={len(base_game['reel_strips'].get('R5', []))}")
        print(f"  - Combo 權重表: {list(base_game['combo_weights'].keys())}")

    def _extract_free_game(self):
        """抽取 Free Game 參數 (4種模式)"""
        print("\n[4] 抽取 Free Game 參數...")

        modes = ['Special', 'High', 'Mid', 'Low']
        self.data['free_game'] = {}

        for mode in modes:
            sheet_name = f'FreeGameSymbol_{mode}'
            if sheet_name in self.xl.sheet_names:
                df = pd.read_excel(self.xl, sheet_name=sheet_name, header=None)

                fg_data = {
                    'reel_strips': self._extract_reel_strips_fixed(df, reel_col_start=10, data_row_start=3),
                    'combo_weights': self._extract_all_combo_weights(df, weight_col_start=29)
                }

                self.data['free_game'][mode.lower()] = fg_data
                print(f"  - {mode}: R1={len(fg_data['reel_strips'].get('R1', []))}")

    def _extract_free_game_super(self):
        """抽取 Free Game Super 參數"""
        print("\n[5] 抽取 Free Game Super 參數...")

        modes = ['Special', 'High', 'Mid', 'Low']
        self.data['free_game_super'] = {}

        for mode in modes:
            sheet_name = f'FreeGameSymbol_{mode}_super'
            if sheet_name in self.xl.sheet_names:
                df = pd.read_excel(self.xl, sheet_name=sheet_name, header=None)

                fg_data = {
                    'reel_strips': self._extract_reel_strips_fixed(df, reel_col_start=10, data_row_start=3),
                    'combo_weights': self._extract_all_combo_weights(df, weight_col_start=29)
                }

                self.data['free_game_super'][mode.lower()] = fg_data
                print(f"  - {mode}_super: R1={len(fg_data['reel_strips'].get('R1', []))}")

    def _extract_reel_strips_fixed(self, df: pd.DataFrame, reel_col_start: int, data_row_start: int) -> dict:
        """抽取輪帶資料 (固定欄位位置)"""
        reel_strips = {'R1': [], 'R2': [], 'R3': [], 'R4': [], 'R5': []}

        reel_cols = {
            'R1': reel_col_start,
            'R2': reel_col_start + 1,
            'R3': reel_col_start + 2,
            'R4': reel_col_start + 3,
            'R5': reel_col_start + 4,
        }

        for reel, col in reel_cols.items():
            if col >= len(df.columns):
                continue

            for row_idx in range(data_row_start, len(df)):
                val = df.iloc[row_idx, col]

                if pd.isna(val) or str(val).strip() == '' or str(val) == 'NaN':
                    break

                symbol_str = str(val).strip()
                if symbol_str in self.SYMBOL_MAP:
                    reel_strips[reel].append(self.SYMBOL_MAP[symbol_str])

        return reel_strips

    def _extract_all_combo_weights(self, df: pd.DataFrame, weight_col_start: int) -> dict:
        """抽取所有 Combo 權重表"""
        combo_weights = {}

        # Combo 權重表的起始行位置 (根據實際 Excel 結構)
        combo_sections = [
            ('combo_1', 1),       # ( 1 Combo ) Weight 從 row 1 開始
            ('combo_2_4', 18),    # ( 2~4 Combo ) Weight 從 row 18 開始
            ('combo_5_9', 35),    # ( 5~9 Combo ) Weight 從 row 35 開始
            ('combo_10_25', 52),  # ( 10~25 Combo ) Weight 從 row 52 開始
            ('combo_26_plus', 69) # ( 26+ Combo ) Weight 從 row 69 開始
        ]

        for combo_name, header_row in combo_sections:
            weights = self._extract_single_combo_weight(df, weight_col_start, header_row)
            if weights:
                combo_weights[combo_name] = weights

        return combo_weights

    def _extract_single_combo_weight(self, df: pd.DataFrame, col_start: int, header_row: int) -> list:
        """抽取單一 Combo 權重表，返回 11x5 的權重矩陣"""

        # 資料從 header_row + 2 開始 (跳過標題和欄位名稱)
        data_row = header_row + 2

        # 權重矩陣: 11 個符號 x 5 個輪
        weights = []

        for symbol in self.SYMBOL_LIST:
            symbol_weights = []
            for reel_offset in range(5):  # R1-R5
                col = col_start + 1 + reel_offset  # +1 跳過 Symbol 欄

                if col >= len(df.columns) or data_row >= len(df):
                    symbol_weights.append(0.0)
                    continue

                # 找對應符號的那一行
                found = False
                for row in range(data_row, min(data_row + 15, len(df))):
                    cell_symbol = df.iloc[row, col_start]
                    if str(cell_symbol).strip() == symbol:
                        val = df.iloc[row, col]
                        if pd.isna(val):
                            symbol_weights.append(0.0)
                        else:
                            symbol_weights.append(float(val))
                        found = True
                        break

                if not found:
                    symbol_weights.append(0.0)

            weights.append(symbol_weights)

        return weights

    def save_json(self, output_path: str):
        """儲存成 JSON"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

        file_size = Path(output_path).stat().st_size / 1024
        print(f"\n[OK] 已儲存: {output_path}")
        print(f"     檔案大小: {file_size:.1f} KB")


def main():
    excel_path = 'H018192R-1.0.0.4.xlsx'
    output_path = 'data.json'

    extractor = ParsheetExtractor(excel_path)
    data = extractor.extract_all()
    extractor.save_json(output_path)

    # 顯示摘要
    print("\n" + "="*50)
    print("資料結構摘要:")
    print("="*50)
    print(f"config: {list(data['config'].keys())}")
    print(f"paytable: {list(data['paytable'].keys())}")
    print(f"base_game.reel_strips: R1={len(data['base_game']['reel_strips']['R1'])}")
    print(f"base_game.combo_weights: {list(data['base_game']['combo_weights'].keys())}")
    print(f"free_game modes: {list(data['free_game'].keys())}")
    print(f"free_game_super modes: {list(data['free_game_super'].keys())}")


if __name__ == '__main__':
    main()
