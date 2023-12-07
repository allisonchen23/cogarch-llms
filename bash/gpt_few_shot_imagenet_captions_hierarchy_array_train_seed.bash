#! /bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=4    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --array=0-9%1           # number of trials % number of simultaneous runs

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_07_2023.csv \
--text_column tags \
--gpt_model gpt-35-allison \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 2500 \
--class_name_column category1 \
--random_sample_k_seed $SLURM_ARRAY_TASK_ID \
--mask_label_in_description \
--mask_string [OMIT] \
