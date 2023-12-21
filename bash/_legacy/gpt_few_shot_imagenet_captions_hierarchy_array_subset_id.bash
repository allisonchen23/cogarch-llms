#!/bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=2    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%j_%x_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%j_%x_err.txt         # send stderr to errfile
#SBATCH -t 72:00:00           # time requested in hour:minute:second
#SBATCH --array=0-8%1

for i in {0..8}
do 
    python run_gpt_few_shot.py \
    --mode prompt \
    --csv_path data/imagenet_captions/clean_filter_lang/hierarchy/85_classes/c0_2-c1_8-c2_22-c3_85-12_02_2023.csv \
    --k 3 \
    --text_column tags \
    --gpt_model gpt-4 \
    --experiment_id imagenet_captions/clean_filter_lang/hierarchy \
    --n_test 800 \
    --class_name_column category3 \
    --mask_label_in_description \
    --class_subset_id $i \
    --mask_string [OMIT]
done
# --gpt_model gpt-35-allison gpt-4 gpt-4-32k gpt-35-16k-allison \
# --mask_class_mode fake_gpt \
# --mask_class_seed 0 \
# --random_sample_k_seed 0 \

