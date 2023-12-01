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
--csv_path data/imagenet_captions/clean_filter_lang/10_birds/10_birds_imagenet_captions_all.csv \
--text_column description \
--gpt_model gpt-4 \
--experiment_id imagenet_captions/clean_filter_lang \
--n_test 150 \
--mask_label_in_description \
--class_name_column synset_name \
--mask_string [OMIT] \
--debug
# --mask_class_mode fake_custom \
# --mask_class_mode fake \
# --mask_class_seed 0 \
# --gpt_model gpt-35-allison gpt-4 \
# --n_test 150 \ 