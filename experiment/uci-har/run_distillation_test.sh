#!/bin/bash

# ============================================
# 蒸馏功能测试脚本
# 使用说明：
# 1. 给脚本执行权限：chmod +x run_distillation_test.sh
# 2. 运行：./run_distillation_test.sh
# ============================================

# 设置基础参数
BASE_ALPHA=0.1
BASE_HID_SIZE=128
BASE_SAMPLE_RATE=0.1
BASE_LEARNING_RATE=0.05
BASE_GLOBAL_LR=0.025
BASE_NUM_EPOCHS=10  # 测试时使用较少的epoch

# 创建日志目录
LOG_DIR="distillation_logs"
mkdir -p ${LOG_DIR}

echo "============================================"
echo "开始蒸馏功能测试"
echo "============================================"
echo "基础参数:"
echo "  alpha=${BASE_ALPHA}, hid_size=${BASE_HID_SIZE}"
echo "  sample_rate=${BASE_SAMPLE_RATE}, lr=${BASE_LEARNING_RATE}"
echo "  global_lr=${BASE_GLOBAL_LR}, epochs=${BASE_NUM_EPOCHS}"
echo "============================================"

# 测试1：基础功能测试（不开启蒸馏）
echo ""
echo "测试1：基础功能验证（不开启蒸馏）"
echo "--------------------------------------------"

for missing_rate in 0.1 0.2 0.3 0.4 0.5; do
    echo "正在测试缺失率=${missing_rate}..."
    
    # 生成对应的模拟文件名
    mm_rate_int=$(printf "%02d" $(echo "${missing_rate} * 10" | bc | cut -d. -f1))
    alpha_int=$(printf "%02d" $(echo "${BASE_ALPHA} * 10" | bc | cut -d. -f1))
    sim_file="mm${mm_rate_int}_alpha${alpha_int}.json"
    
    echo "  预期模拟文件：${sim_file}"
    
    python train.py \
        --alpha ${BASE_ALPHA} \
        --hid_size ${BASE_HID_SIZE} \
        --sample_rate ${BASE_SAMPLE_RATE} \
        --learning_rate ${BASE_LEARNING_RATE} \
        --global_learning_rate ${BASE_GLOBAL_LR} \
        --num_epochs ${BASE_NUM_EPOCHS} \
        --en_att \
        --att_name fuse_base \
        --fed_alg fed_opt \
        --en_missing_modality \
        --missing_modailty_rate ${missing_rate} \
        >> "${LOG_DIR}/test1_baseline_mm${mm_rate_int}.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "  ✓ 测试通过"
    else
        echo "  ✗ 测试失败，查看日志：${LOG_DIR}/test1_baseline_mm${mm_rate_int}.log"
    fi
done

# 测试2：添加蒸馏参数但不启用
echo ""
echo "测试2：蒸馏参数兼容性测试（不启用蒸馏）"
echo "--------------------------------------------"

for missing_rate in 0.3 0.5; do  # 只测试两个缺失率以节省时间
    mm_rate_int=$(printf "%02d" $(echo "${missing_rate} * 10" | bc | cut -d. -f1))
    
    echo "正在测试缺失率=${missing_rate}..."
    
    python train.py \
        --alpha ${BASE_ALPHA} \
        --hid_size ${BASE_HID_SIZE} \
        --sample_rate ${BASE_SAMPLE_RATE} \
        --learning_rate ${BASE_LEARNING_RATE} \
        --global_learning_rate ${BASE_GLOBAL_LR} \
        --num_epochs 5 \  # 进一步减少epoch
        --en_att \
        --att_name fuse_base \
        --fed_alg fed_opt \
        --en_missing_modality \
        --missing_modailty_rate ${missing_rate} \
        --distill_alpha_max 0.3 \
        --distill_init_T 5.0 \
        --distill_min_T 1.0 \
        --distill_strategy linear \
        >> "${LOG_DIR}/test2_params_only_mm${mm_rate_int}.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "  ✓ 参数兼容性测试通过"
    else
        echo "  ✗ 参数兼容性测试失败"
    fi
done

# 测试3：完整蒸馏功能测试
echo ""
echo "测试3：完整蒸馏功能测试"
echo "--------------------------------------------"

for missing_rate in 0.3 0.5; do
    for distill_alpha in 0.3 0.5; do
        mm_rate_int=$(printf "%02d" $(echo "${missing_rate} * 10" | bc | cut -d. -f1))
        
        echo "正在测试：缺失率=${missing_rate}, 蒸馏alpha=${distill_alpha}"
        
        python train.py \
            --alpha ${BASE_ALPHA} \
            --hid_size ${BASE_HID_SIZE} \
            --sample_rate ${BASE_SAMPLE_RATE} \
            --learning_rate ${BASE_LEARNING_RATE} \
            --global_learning_rate ${BASE_GLOBAL_LR} \
            --num_epochs ${BASE_NUM_EPOCHS} \
            --en_att \
            --att_name fuse_base \
            --fed_alg fed_opt \
            --en_missing_modality \
            --missing_modailty_rate ${missing_rate} \
            --en_distill \
            --distill_alpha_max ${distill_alpha} \
            --distill_init_T 5.0 \
            --distill_min_T 1.0 \
            --distill_strategy linear \
            >> "${LOG_DIR}/test3_full_distill_mm${mm_rate_int}_alpha${distill_alpha}.log" 2>&1
        
        if [ $? -eq 0 ]; then
            echo "  ✓ 蒸馏功能测试通过"
        else
            echo "  ✗ 蒸馏功能测试失败"
        fi
    done
done

echo ""
echo "============================================"
echo "测试完成"
echo "所有日志保存在：${LOG_DIR}/"
echo "============================================"

# 生成测试结果摘要
echo "生成测试摘要..."
echo "测试时间: $(date)" > "${LOG_DIR}/test_summary.txt"
echo "============================================" >> "${LOG_DIR}/test_summary.txt"

for logfile in ${LOG_DIR}/test*.log; do
    if [ -f "${logfile}" ]; then
        echo "" >> "${LOG_DIR}/test_summary.txt"
        echo "文件: $(basename ${logfile})" >> "${LOG_DIR}/test_summary.txt"
        echo "最后5行输出:" >> "${LOG_DIR}/test_summary.txt"
        tail -5 "${logfile}" >> "${LOG_DIR}/test_summary.txt"
        echo "退出码: $?" >> "${LOG_DIR}/test_summary.txt"
    fi
done

echo "测试摘要已保存到：${LOG_DIR}/test_summary.txt"