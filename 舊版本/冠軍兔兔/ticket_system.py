"""
免費遊戲抽籤系統
根據scatter數量配置不同的籤桶組成，實現取後不放回的抽籤機制
"""
import numpy as np
from numba import jit

@jit(nopython=True)
def create_initial_ticket_pool(scatter_count):
    """
    根據scatter數量創建初始籤桶
    Args:
        scatter_count: scatter數量 (3, 4, 5+)
    Returns:
        ticket_pool: numpy array, 1=A表, 2=B表, 3=C表, 4=D表
    """
    if scatter_count == 3:
        # 3個scatter: 2A, 3B, 5C, 10D (總共20支籤)
        pool = np.array([1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    elif scatter_count == 4:
        # 4個scatter: 3A, 4B, 8C, 10D (總共25支籤)
        pool = np.array([1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    elif scatter_count >= 5:
        # 5+個scatter: 4A, 6B, 10C, 10D (總共30支籤)
        pool = np.array([1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    else:
        # 預設情況，全部使用D表
        pool = np.array([4, 4, 4, 4, 4], dtype=np.int64)
    
    return pool

@jit(nopython=True)
def get_retrigger_tickets(scatter_count):
    """
    根據retrigger的scatter數量返回新增的籤
    Args:
        scatter_count: 新觸發的scatter數量
    Returns:
        new_tickets: numpy array, 新增的籤
    """
    if scatter_count == 3:
        # 3個scatter retrigger: 2B, 2C, 6D
        new_tickets = np.array([2, 2, 3, 3, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    elif scatter_count == 4:
        # 4個scatter retrigger: 2B, 4C, 8D
        new_tickets = np.array([2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    elif scatter_count >= 5:
        # 5+個scatter retrigger: 3B, 6C, 10D
        new_tickets = np.array([2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    else:
        # 預設只加入D表
        new_tickets = np.array([4, 4, 4, 4, 4], dtype=np.int64)
    
    return new_tickets

@jit(nopython=True)
def combine_ticket_pools(current_pool, current_size, new_tickets):
    """
    將新籤加入現有籤桶
    Args:
        current_pool: 現有籤桶
        current_size: 現有籤桶的有效大小
        new_tickets: 新增的籤
    Returns:
        combined_pool: 合併後的籤桶
        new_size: 新的籤桶大小
    """
    new_size = current_size + len(new_tickets)
    combined_pool = np.zeros(new_size, dtype=np.int64)
    
    # 複製現有籤
    combined_pool[:current_size] = current_pool[:current_size]
    
    # 加入新籤
    combined_pool[current_size:] = new_tickets
    
    return combined_pool, new_size

@jit(nopython=True)
def shuffle_ticket_pool(ticket_pool, pool_size, rng_seed):
    """
    洗牌籤桶
    Args:
        ticket_pool: 籤桶
        pool_size: 籤桶有效大小
        rng_seed: 隨機種子
    Returns:
        shuffled_pool: 洗牌後的籤桶
        new_rng_seed: 更新後的隨機種子
    """
    shuffled_pool = ticket_pool.copy()
    
    for i in range(pool_size - 1, 0, -1):
        rng_seed = (rng_seed * 1103515245 + 12345) % (2**31)
        j = rng_seed % (i + 1)
        
        # 交換
        temp = shuffled_pool[i]
        shuffled_pool[i] = shuffled_pool[j]
        shuffled_pool[j] = temp
    
    return shuffled_pool, rng_seed

@jit(nopython=True)
def draw_ticket(ticket_pool, pool_size, rng_seed):
    """
    從籤桶中抽取一支籤（取後不放回）
    Args:
        ticket_pool: 籤桶
        pool_size: 籤桶有效大小
        rng_seed: 隨機種子
    Returns:
        ticket: 抽中的籤 (1=A表, 2=B表, 3=C表, 4=D表)
        new_pool: 更新後的籤桶
        new_size: 更新後的籤桶大小
        new_rng_seed: 更新後的隨機種子
    """
    if pool_size <= 0:
        # 籤桶空了，返回D表
        return 4, ticket_pool, pool_size, rng_seed
    
    # 隨機選擇一個位置
    rng_seed = (rng_seed * 1103515245 + 12345) % (2**31)
    draw_index = rng_seed % pool_size
    
    # 抽取籤
    ticket = ticket_pool[draw_index]
    
    # 將最後一個籤移到被抽中的位置（取後不放回）
    ticket_pool[draw_index] = ticket_pool[pool_size - 1]
    new_size = pool_size - 1
    
    return ticket, ticket_pool, new_size, rng_seed

@jit(nopython=True)
def get_reel_state_from_ticket(ticket):
    """
    根據籤的類型返回對應的轉盤狀態
    Args:
        ticket: 籤的類型 (1=A表, 2=B表, 3=C表, 4=D表)
    Returns:
        reel_state: 轉盤狀態 (1=高級轉盤, 2=低級轉盤)
    """
    if ticket in [1, 2, 3]:  # A表、B表、C表都使用高級轉盤
        return 1
    else:  # D表使用低級轉盤
        return 2

@jit(nopython=True)
def get_free_spins_count(scatter_count):
    """
    根據scatter數量返回免費遊戲次數
    Args:
        scatter_count: scatter數量
    Returns:
        free_spins: 免費遊戲次數
    """
    if scatter_count == 3:
        return 10
    elif scatter_count == 4:
        return 15
    elif scatter_count >= 5:
        return 20
    else:
        return 0

# 主要的抽籤系統類
class TicketSystem:
    """
    抽籤系統主類，管理整個免費遊戲的抽籤邏輯
    注意：這個類不能在numba jit函數中使用，但提供了更好的接口
    """
    def __init__(self, initial_scatter_count, rng_seed=12345):
        self.ticket_pool = create_initial_ticket_pool(initial_scatter_count)
        self.pool_size = len(self.ticket_pool)
        self.max_pool_size = 100  # 最大籤桶容量
        self.rng_seed = rng_seed
        
        # 擴展籤桶容量以支持retrigger
        extended_pool = np.zeros(self.max_pool_size, dtype=np.int64)
        extended_pool[:self.pool_size] = self.ticket_pool
        self.ticket_pool = extended_pool
        
        # 初始洗牌
        self.ticket_pool, self.rng_seed = shuffle_ticket_pool(
            self.ticket_pool, self.pool_size, self.rng_seed
        )
    
    def draw(self):
        """抽取一支籤"""
        ticket, self.ticket_pool, self.pool_size, self.rng_seed = draw_ticket(
            self.ticket_pool, self.pool_size, self.rng_seed
        )
        return ticket
    
    def add_retrigger_tickets(self, scatter_count):
        """添加retrigger籤並洗牌"""
        new_tickets = get_retrigger_tickets(scatter_count)
        self.ticket_pool, self.pool_size = combine_ticket_pools(
            self.ticket_pool, self.pool_size, new_tickets
        )
        
        # 重新洗牌
        self.ticket_pool, self.rng_seed = shuffle_ticket_pool(
            self.ticket_pool, self.pool_size, self.rng_seed
        )
    
    def get_reel_state(self, ticket):
        """根據籤獲取轉盤狀態"""
        return get_reel_state_from_ticket(ticket)
    
    def is_empty(self):
        """檢查籤桶是否為空"""
        return self.pool_size <= 0