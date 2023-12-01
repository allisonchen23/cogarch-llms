#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --gres=gpu:rtx_3090:2          # the number of GPUs requested
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --array 11,10,9,8,7,6,5,4,3,2,1,0%1
python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/85_classes/c0_2-c1_8-c2_22-c3_85.csv \
--text_column tags \
--gpt_model gpt-4-32k \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 150 \
--class_name_column category$((${SLURM_ARRAY_TASK_ID}/3)) \
--mask_class_mode fake_gpt \
--mask_class_seed $((${SLURM_ARRAY_TASK_ID}%3)) \
# --gpt_model gpt-35-allison gpt-4 \
