#! /bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=2    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --array=0-8%1           # number of trials % number of simultaneous runs

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/85_classes/c0_2-c1_8-c2_22-c3_85-12_02_2023.csv \
--k 3 \
--random_sample_k_seed $((${SLURM_ARRAY_TASK_ID}%3)) \
--text_column tags \
--gpt_model gpt-35-allison \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 800 \
--class_name_column category2 \
--mask_class_mode fake_gpt \
--mask_class_seed $((${SLURM_ARRAY_TASK_ID}/3)) \

