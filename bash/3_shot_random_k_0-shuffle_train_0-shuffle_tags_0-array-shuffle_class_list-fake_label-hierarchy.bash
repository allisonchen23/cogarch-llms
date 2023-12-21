#! /bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=2    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --array=0-35%1           # number of trials % number of simultaneous runs

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023.csv \
--k 3 \
--text_column tags \
--gpt_model gpt-4 \
--experiment_id imagenet_captions/clean_filter_lang/hierarchy \
--n_test 2500 \
--class_name_column category$((${SLURM_ARRAY_TASK_ID}/9)) \
--shuffle_train_seed 0 \
--random_sample_k_seed 0 \
--shuffle_class_list_seed $((${SLURM_ARRAY_TASK_ID}%3)) \
--fake_label_mode fake_gpt \
--fake_label_seed $((${SLURM_ARRAY_TASK_ID}/3%3)) \
--shuffle_tags_seed 0 \
--mask_label_in_description \
--mask_string [OMIT] \
--region australia-east \

# --class_subset_id 0 \
# --gpt_model gpt-35-allison gpt-4 \
# --mask_class_mode fake_gpt \
# --mask_class_seed 0 \
# --mask_label_in_description \
# --mask_string [OMIT] \
#--fake_label_mode fake_gpt \

