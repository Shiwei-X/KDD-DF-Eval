#!/bin/bash
# Run UniTS imputation for all 8 target datasets × 4 mask_rates
# This script trains and tests each dataset individually to save npy files

export CUDA_VISIBLE_DEVICES=0
model_name=UniTS
wandb_mode=disabled
project_name=imputation
ckpt_path=newcheckpoints/units_x128_pretrain_checkpoint.pth

# Target datasets and their yaml paths (relative to UniTS root)
declare -A DATASET_YAMLS

# for mask_rate in 0.125 0.25 0.375 0.5; do
for mask_rate in 0.375 0.5; do
    yaml_base="data_provider/DF-Imputation-${mask_rate}"
    
    # Map: dataset -> yaml path
    YAML_FILES=(
        "${yaml_base}/Energy/Wind/Wind_${mask_rate}.yaml"
        "${yaml_base}/Healthcare/illness/illness_${mask_rate}.yaml"
        "${yaml_base}/Environment/weather/weather_${mask_rate}.yaml"
        "${yaml_base}/Nature/ZafNoo/ZafNoo_${mask_rate}.yaml"
        "${yaml_base}/Traffic/M_DENSE/M_DENSE_${mask_rate}.yaml"
        "${yaml_base}/Finance/Exchange_rate/Exchange_rate_${mask_rate}.yaml"
        "${yaml_base}/Web/BizITObs-Service/BizITObs-Service_${mask_rate}.yaml"
        "${yaml_base}/CloudOps/Bitbrains-rnd100-cpuusage/Bitbrains-rnd100-cpuusage_${mask_rate}.yaml"
    )
    
    for yaml_file in "${YAML_FILES[@]}"; do
        if [ ! -f "$yaml_file" ]; then
            echo "SKIP: $yaml_file not found"
            continue
        fi
        
        yaml_name=$(basename "$yaml_file" .yaml)
        exp_name="imputation_finetune_${yaml_name}"
        random_port=$((RANDOM % 9000 + 1000))
        
        echo "=========================================="
        echo "Running: $yaml_name (mask_rate=$mask_rate)"
        echo "=========================================="
        
        torchrun --nnodes 1 --nproc-per-node=1 --master_port $random_port run.py \
          --is_training 1 \
          --fix_seed 2021 \
          --model_id $exp_name \
          --subsample_pct 1.0 \
          --mask_rate $mask_rate \
          --model $model_name \
          --prompt_num 10 \
          --patch_len 16 \
          --stride 16 \
          --e_layers 3 \
          --d_model 128 \
          --des 'Exp' \
          --itr 1 \
          --lradj finetune_anl \
          --learning_rate 3e-4 \
          --weight_decay 5e-6 \
          --train_epochs 20 \
          --batch_size 32 \
          --acc_it 32 \
          --clip_grad 1.0 \
          --debug $wandb_mode \
          --project_name $project_name \
          --pretrained_weight $ckpt_path \
          --task_data_config_path "$yaml_file"
        
        if [ $? -ne 0 ]; then
            echo "Error: Failed $yaml_file"
        else
            echo "Done: $yaml_file"
        fi
        echo ""
    done
done

echo "=========================================="
echo "All UniTS imputation experiments completed!"
echo "=========================================="
