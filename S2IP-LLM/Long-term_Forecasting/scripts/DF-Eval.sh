export CUDA_VISIBLE_DEVICES=0

Domain=('Energy' 'Healthcare' 'Environment' 'Nature' 'Traffic' 'Finance' 'Web' 'CloudOps')
# Domain=('Healthcare' 'Environment')

declare -A DomainDataset=(
    ['Energy']='CAISO_AL NYISO_AL Wind'
    ['Healthcare']='Covid-19 illness'
    ['Environment']='weather AQShunyi AQWan' 
    ['Nature']='CzeLan ZafNoo'
    ['Traffic']='M_DENSE METR_LA NYCTAXI_Inflow NYCTAXI_Outflow'
    ['Finance']='Exchange_rate IBM_m MSFT_w NASDAQ_w'
    ['Web']='Wike2000 BizITObs-Application BizITObs-Service BizITObs-L2C'
    ['CloudOps']='Bitbrains-rnd100-cpuusage Bitbrains-rnd100-memoryusage'

)

declare -A DomainSeqlen=(
    ['Energy']='long long long'
    ['Healthcare']='short short'
    ['Environment']='long long long'
    ['Nature']='long long'
    ['Traffic']='long long short short' 
    ['Finance']='long short short short'
    ['Web']='short long long long'
    ['CloudOps']='short short'
)

declare -A DomainFreq=(
    ['Energy']='1h 1h 15min'
    ['Healthcare']='1d 1w'
    ['Environment']='10min 1h 1h'
    ['Nature']='30min 30min'
    ['Traffic']='1h 5min 1h 1h'
    ['Finance']='1d 1m 1w 1w'
    ['WebCloudOps']='1d 10s 10s 5min'
    ['CloudOps']='15min 15min'
)


for domain in "${Domain[@]}"; do
    datasets=(${DomainDataset[$domain]})
    seq_lengths=(${DomainSeqlen[$domain]})
    frequencies=(${DomainFreq[$domain]})
    periods=(${DomainPeriod[$domain]})

    for (( idx=0; idx<${#datasets[@]}; idx++ )); do
        dataset="${datasets[idx]}"
        seq_type="${seq_lengths[idx]}"
        freq="${frequencies[idx]}"
        period="${periods[idx]}"

        common_params=(
            "--task_name" "long_term_forecast"
            "--is_training" "1"
            "--model" "S2IPLLM"
            "--root_path" "./DF-Eval/$domain/"
            "--data_path" "${dataset}.csv"
            "--data" "custom"
            "--features" "M"
            "--label_len" "0"
            "--des" "Exp"
            "--d_model" "768"
            "--patch_size" "16"
            "--stride" "8"
            "--sim_coef" "-0.1"
            "--add_prompt" "1"
            "--prompt_len" "4"
            "--percent" "100"
            "--batch_size" "64"
        )



        if [[ "$seq_type" == "long" ]]; then
            ( IFS=$'\n'; echo "处理长序列: $domain - $dataset" )    
            
            for pred_len in 96 192 336; do
                python -u run.py "${common_params[@]}" \
                    --model_id ${dataset}_512_${pred_len} \
                    --seq_len 512 \
                    --pred_len ${pred_len}
            done
            

        elif [[ "$seq_type" == "short" ]]; then
            ( IFS=$'\n'; echo "处理短序列: $domain - $dataset" )            
            
            for pred_len in 24 48 60; do
                python -u run.py "${common_params[@]}" \
                    --model_id ${dataset}_128_${pred_len} \
                    --seq_len 128 \
                    --pred_len ${pred_len}
            done
        
        fi
    done
done