#!/bin/bash
# 设置Python路径
export PYTHONPATH="/gemini/code:$PYTHONPATH"

echo "PYTHONPATH设置为: $PYTHONPATH"

for alpha in 0.1; do
    for num_clients in 5 10; do
        echo "========================================"
        echo "运行参数: alpha=${alpha}, num_clients=${num_clients}"
        echo "========================================"
        
        python3 main_mm.py \
            --alpha ${alpha} \
            --num_clients ${num_clients}
        
        if [ $? -eq 0 ]; then
            echo "✓ 运行成功: alpha=${alpha}, clients=${num_clients}"
        else
            echo "✗ 运行失败: alpha=${alpha}, clients=${num_clients}"
        fi
        
        echo ""
    done
done

echo "所有任务完成!"
