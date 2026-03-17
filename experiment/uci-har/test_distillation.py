# test_distillation.py
# 先添加这几行代码（放在 train.py 的第一行）
import sys


sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')


import os
# 获取当前文件的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（fed_multimodal/），根据你的路径层级调整 '..' 的数量
# 从 experiment/uci-har/ 向上退两级到 fed_multimodal/
root_dir = os.path.abspath(os.path.join(current_dir, '../../'))
# 把根目录加入 Python 搜索路径
sys.path.append(root_dir)


from utils.distillation_scheduler import DynamicDistillationScheduler

# 测试调度器
scheduler = DynamicDistillationScheduler(
    total_epochs=100,
    init_T=5.0,
    min_T=1.0,
    alpha_max=0.5,
    strategy='linear'
)

print("Testing scheduler:")
for epoch in [0, 25, 50, 75, 99]:
    for missing_rate in [0.0, 0.3, 0.7, 1.0]:
        alpha, T = scheduler.get_params(epoch, missing_rate)
        print(f"Epoch {epoch:3d}, Missing {missing_rate:.1f}: alpha={alpha:.3f}, T={T:.3f}")