#! /bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --array=2-3%1           # number of trials % number of simultaneous runs

python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/clean_filter_lang/10_birds/10_birds_imagenet_captions_all.csv \
--gpt_model gpt-35-allison \
--text_column description \
--experiment_id debug/imagenet_captions/clean_filter_lang \
--n_test 150 \
--class_name_column class_name \
--mask_class_mode fake_custom \
--mask_class_seed $SLURM_ARRAY_TASK_ID \

