#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_err.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 0 \
--text_column tags \
--gpt_model gpt-4-vision-preview \
--gpt_4v \
--experiment_id imagenet_captions/cost_calculations/ \
--n_test 2500 \
--n_test_batch 10 \
--class_name_column category2 \
--shuffle_train_seed 0 \
--mask_label_in_description \
--mask_string [OMIT] \
--region australia-east \
--no_gpt