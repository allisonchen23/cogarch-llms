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

python gpt_few_shot_fav.py \
--mode prompt \
--csv_path data/data_splits/captions/various/CLIP_generated/GPT2_COCO_bs_True/CLIP_ootb_captions.csv \
--gpt_prompt_mode multi_class \
--gpt_response_type prediction \
--mask_class_mode numeric \
--gpt_model gpt-4 \
--experiment_id CLIP_captions \
# --n_test 1 \
# --mask_class_name \

