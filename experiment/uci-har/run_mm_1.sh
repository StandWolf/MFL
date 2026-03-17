for missing_rate in 0.1 0.2 0.3 0.4 0.5; do
    for fed_alg in fed_opt; do
      python train.py --alpha 0.1 --hid_size 128 --sample_rate 0.1 --learning_rate 0.05 --global_learning_rate 0.025 --num_epochs 200 --en_att --att_name fuse_base --fed_alg fed_opt --en_missing_modality --missing_modailty_rate ${missing_rate} >> train_log_${missing_rate}.log 2>&1
    done
done

# 删除掉了 taskset 100 ai说没什么用，并且还会报错
# 加上了日志