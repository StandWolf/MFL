import numpy as np

class DynamicDistillationScheduler:
    def __init__(self, total_epochs, init_T=5.0, min_T=1.0, alpha_max=0.5, strategy='linear'):
        """
        动态蒸馏调度器
        :param total_epochs: 总迭代轮数
        :param init_T: 初始温度 (高温有助于平滑知识)
        :param min_T: 最小温度
        :param alpha_max: 蒸馏损失最大权重
        :param strategy: 调度策略 ['linear', 'cosine']
        """
        self.total_epochs = total_epochs
        self.init_T = init_T
        self.min_T = min_T
        self.alpha_max = alpha_max
        self.strategy = strategy

    def get_params(self, epoch, missing_rate):
        """
        获取当前轮次和缺失率下的蒸馏参数
        :param epoch: 当前轮次
        :param missing_rate: 客户端模态缺失率 (0.0 ~ 1.0)
        :return: (alpha, T)
        """
        # 1. 计算蒸馏权重 alpha (随epoch增加而增加，渐进式启用)
        progress = epoch / self.total_epochs
        if self.strategy == 'cosine':
            alpha = self.alpha_max * (1 - np.cos(np.pi * progress)) / 2
        else: # linear
            alpha = self.alpha_max * progress

        # 2. 计算温度 T 
        # 原则：epoch越大T越低(趋向精准)；missing_rate越大T越高(需要更平滑的指导)
        decay = (self.init_T - self.min_T) * (1 - progress)
        # 缺失补偿：缺失越严重，温度基础越高
        missing_compensation = 1.0 + missing_rate 
        
        T = self.min_T + decay * missing_compensation
        
        return alpha, T