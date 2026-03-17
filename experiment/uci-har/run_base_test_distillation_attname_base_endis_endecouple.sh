for missing_rate in 0.1 0.2 0.3 0.4 0.5; do
    python train.py \
    --alpha 0.1 \
    --hid_size 128 \
    --sample_rate 0.1 \
    --learning_rate 0.05 \
    --global_learning_rate 0.025 \
    --num_epochs 200 \
    --en_att \
    --att_name base \
    --fed_alg fed_opt \
    --en_missing_modality \
    --missing_modailty_rate ${missing_rate} \
    --en_distill \
    --distill_alpha_max 0.4 \
    --en_decouple \
    --gamma_sim 0.5 \
    --gamma_orth 0.5 \
    --gamma_noise 0.01 >> train_full_framework_log_${missing_rate}.log 2>&1
done