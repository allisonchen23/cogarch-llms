#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:rtx_3090:2          # the number of GPUs requested
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%j_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%j_%x_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/filter_lang_clean_html/top_20_classes/imagenet_captions_all_top_20.csv \
--text_column tags \
--gpt_prompt_mode multi_class \
--gpt_response_type prediction \
--gpt_model gpt-35-allison \
--experiment_id imagenet_captions \
--n_test 100 \
--debug \
--mask_class_mode fake \
--mask_class_seed 0 \
# --mask_class_mode oj ovistshing sloutly reede philitzes matcutious forminsting bithe bumbleaniston wattucturic camewho cholograilest eccenblim merint rewattler og rentatter hioffpo addictionary tribop \


