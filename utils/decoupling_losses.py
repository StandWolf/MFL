import torch
import torch.nn as nn
import torch.nn.functional as F

class DecouplingLossBuilder(nn.Module):
    def __init__(self):
        super(DecouplingLossBuilder, self).__init__()

    def get_orthogonality_loss(self, feat1, feat2):
        """
        正交约束：确保共享特征和特异特征在空间上正交，互不包含信息
        """
        # 归一化后计算余弦相似度的平方
        cosine_sim = F.cosine_similarity(feat1, feat2, dim=1)
        return torch.mean(cosine_sim ** 2)

    def get_similarity_loss(self, feat1, feat2):
        """
        对齐约束：确保不同模态的共享特征尽可能接近
        """
        return F.mse_loss(feat1, feat2)

    def get_diff_loss(self, shared_feat, private_feat):
        """
        差异化损失（与正交约束类似，但更强调独立性）
        """
        batch_size = shared_feat.size(0)
        shared_feat = shared_feat.view(batch_size, -1)
        private_feat = private_feat.view(batch_size, -1)
        
        # 计算特征矩阵的乘积
        correlation_matrix = torch.matmul(shared_feat, private_feat.t())
        identity = torch.eye(batch_size).to(shared_feat.device)
        return torch.mean(correlation_matrix ** 2)