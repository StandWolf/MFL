#!/bin/bash
export PYTHONPATH="/gemini/code:$PYTHONPATH"
echo "PYTHONPATH: $PYTHONPATH"

echo "=== 开始缺失模态模拟 ==="
echo "输出目录: output/mm/ucihar/{client_id}_{mm_rate}.json"
echo ""

for alpha in 0.1; do
    for mm_rate in 0.1 0.2 0.3 0.4 0.5; do
        echo "========================================"
        echo "运行参数:"
        echo "  alpha: ${alpha}"
        echo "  missing_modailty_rate: ${mm_rate}"
        echo "  启用缺失模态: --en_missing_modality"
        echo "========================================"
        
        # 使用正确的参数名 --missing_modailty_rate
        python3 simulation_feature.py \
            --alpha $alpha \
            --en_missing_modality \
            --missing_modailty_rate $mm_rate
        
        # 检查退出状态
        exit_code=$?
        if [ $exit_code -eq 0 ]; then
            echo "✓ 运行成功: mm_rate=${mm_rate}"
        else
            echo "✗ 运行失败: mm_rate=${mm_rate}, 退出码: $exit_code"
        fi
        
        echo ""
        sleep 1  # 短暂等待
    done
done

echo "所有缺失模态模拟任务完成!"
echo "输出文件在: output/mm/ucihar/"
