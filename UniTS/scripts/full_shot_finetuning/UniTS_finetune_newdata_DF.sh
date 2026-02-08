export CUDA_VISIBLE_DEVICES=1
model_name=UniTS
wandb_mode=disabled
project_name=fewshot_newdata
exp_name=fewshot_newdata_finetune_DF
random_port=$((RANDOM % 9000 + 1000))
# Path to the supervised checkpoint
# get supervised checkpoint: scripts/supervised/UniTS_supervised_x64.sh
ckpt_path=newcheckpoints/units_x128_pretrain_checkpoint.pth

# Directory containing all yaml files
yaml_dir="data_provider/DF-Forecasting"

# First loop: iterate through domains (CloudOps, Web, Finance, etc.)
for domain in "$yaml_dir"/*; do
    # Check if it's a directory
    if [ ! -d "$domain" ]; then
        continue
    fi
    
    domain_name=$(basename "$domain")
    echo "=========================================="
    echo "Processing domain: $domain_name"
    echo "=========================================="
    
    # Second loop: iterate through datasets in each domain
    for dataset_dir in "$domain"/*; do
        # Check if it's a directory
        if [ ! -d "$dataset_dir" ]; then
            continue
        fi
        
        dataset_name=$(basename "$dataset_dir")
        echo "Processing dataset: $domain_name/$dataset_name"
        
        # Find all yaml files in this dataset directory
        for yaml_file in "$dataset_dir"/*.yaml; do
            # Check if yaml file exists (in case no yaml files in directory)
            if [ ! -f "$yaml_file" ]; then
                continue
            fi
            
            yaml_name=$(basename "$yaml_file" .yaml)
            echo "  Processing yaml: $yaml_name"
            
            # Generate a unique port for each run to avoid conflicts
            random_port=$((RANDOM % 9000 + 1000))
            
            # Extract a unique experiment name from the yaml file path
            exp_suffix="${domain_name}_${dataset_name}_${yaml_name}"
            unique_exp_name="${exp_name}_${exp_suffix}"
            
            torchrun --nnodes 1 --master_port $random_port run.py \
              --is_training 1 \
              --fix_seed 2021 \
              --model_id $unique_exp_name \
              --subsample_pct 1.0 \
              --model $model_name \
              --prompt_num 10 \
              --patch_len 16 \
              --stride 16 \
              --e_layers 3 \
              --d_model 128 \
              --des 'Exp' \
              --train_epochs 10 \
              --learning_rate 1e-4 \
              --weight_decay 1e-5 \
              --lradj supervised \
              --dropout 0.1 \
              --acc_it 8 \
              --clip_grad 100 \
              --debug $wandb_mode \
              --project_name $project_name \
              --pretrained_weight $ckpt_path \
              --task_data_config_path "$yaml_file"
            
            # Check if the previous command was successful
            if [ $? -ne 0 ]; then
                echo "  Error: Failed to process $yaml_file"
                echo "  Continuing with next file..."
            else
                echo "  Successfully completed: $yaml_file"
            fi
            
            echo ""
        done
    done
    
    echo ""
done

echo "=========================================="
echo "All files processed!"
echo "=========================================="

