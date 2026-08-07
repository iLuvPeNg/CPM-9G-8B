#! /usr/bin/env bash

export TOKENIZERS_PARALLELISM=true

train_data_config_path="./dataset_configs/data_test.json"
eval_data_path="/ultrafast_share/wanghaoyu/data/fm9g_data_test/indexed_data/medical_test"
batch_size=2
model_max_length=4096
gradient_acc_steps=1
lr=1e-4
identity=test
model_name_or_path="/ultrafast_share/wanghaoyu/models/9g_v2_8b"

exp_dir="./data/checkpoints/huggingface_8b"

set -ue

deepspeed --include="localhost:0,1,2,3" \
    --master_addr localhost \
    --master_port 6004 \
    --node_rank 0 \
    finetune_hgface.py \
    --deepspeed ./ds_config_lv3.json \
    --model_name_or_path $model_name_or_path \
    --train_data_config_path $train_data_config_path \
    --eval_data_path $eval_data_path \
    --bf16 true \
    --output_dir "$exp_dir/$identity" \
    --num_train_epochs 1 \
    --per_device_train_batch_size $batch_size \
    --model_max_length $model_max_length \
    --gradient_accumulation_steps $gradient_acc_steps \
    --save_strategy steps \
    --save_steps 50 \
    --save_total_limit 5 \
    --eval_strategy "epoch" \
    --learning_rate $lr \
    --weight_decay 0.01 \
    --adam_beta2 0.95 \
    --warmup_ratio 0.1 \
    --lr_scheduler_type "linear" \
    --logging_steps 10 \
    --report_to "tensorboard" \
    --logging_dir "$exp_dir/$identity/tblogs" \
    --dataloader_num_workers 4 