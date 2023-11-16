#! /bin/bash
#SBATCH --account=visualai    # Specify VisualAI
#SBATCH --nodes=1             # nodes requested
#SBATCH --ntasks=1            # tasks requested
#SBATCH --cpus-per-task=8    # Specify the number of CPUs your task will need.
#SBATCH --mem=50G             # memory
#SBATCH -o slurm_logs/%A_%a_out.txt         # send stdout to outfile
#SBATCH -e slurm_logs/%A_%a_err.txt         # send stderr to errfile
#SBATCH -t 24:00:00           # time requested in hour:minute:second
#SBATCH --array=0-2%1           # number of trials % number of simultaneous runs
python run_gpt_few_shot.py \
--mode prompt \
--csv_path data/imagenet_captions/filter_lang_clean_html/10_coarse/bird-building-clothing-container-cooking_utensil-electronic_equipment-game_equipment-insect-jewelry-musical_instrument.csv \
--text_column description \
--gpt_prompt_mode multi_class \
--gpt_response_type prediction \
--gpt_model gpt-4 \
--experiment_id imagenet_captions/coarse \
--n_test 150 \
--mask_class_mode fake_gpt \
--mask_class_seed $SLURM_ARRAY_TASK_ID 