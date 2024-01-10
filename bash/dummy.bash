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
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 3 \
--text_column tags \
--gpt_model gpt-35-allison \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 800 \
--min_n_tags 5 \
--class_name_column category2 \
--shuffle_class_list_seed 0 \
--shuffle_tags_seed 0 \
--shuffle_train_seed 0 \
--region australia-east \
--debug \
--no_gpt
# --class_subset_id 0 \
# --gpt_model gpt-35-allison gpt-4 \
# --mask_class_mode fake_gpt \
# --mask_class_seed 0 \
# --mask_label_in_description \
# --mask_string [OMIT] \
#--fake_label_mode fake_gpt \

