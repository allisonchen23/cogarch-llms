import argparse
import os, sys
import re

sys.path.insert(0, 'src')
from gpt_few_shot import get_data_split, k_shot_gpt_prompting

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--mode', type=str, default='prompt')
    parser.add_argument('--csv_path', type=str, required=True, help='Path to CSV')
    parser.add_argument('--debug', action='store_true', help='If set, do not send OpenAI requests')
    parser.add_argument('--n_test', type=int, default=None, help='Number of samples to prompt GPT with')
    parser.add_argument('--mask_class_name', action='store_true', default=False,
        help='If set, mask out class name in prompts')
    parser.add_argument('--gpt_prompt_mode', type=str, default='single_class',
        help='Single or multi-class training prompts (default: single)')
    parser.add_argument('--gpt_response_type', type=str, default='prediction',
        help='GPT response type (either \'prediction\' or \'probability_array\')')
    parser.add_argument('--gpt_model', type=str, default='gpt-35-allison',
        help="Name of GPT model. Choose from ['gpt-35-allison', 'gpt-35-instruct-allison', 'gpt-4']")
    parser.add_argument('--experiment_id', type=str, default='',
        help='String to add to save path if desired to have experiment IDs')
    parser.add_argument('--overwrite', action='store_true',
        help='If set to true, overwrite prompts')

    args = parser.parse_args()
    # Parameters for data
    csv_path = args.csv_path # 'data/neurips_caption_datasets/automobiles_captions_imcapautv2.csv'
    category = os.path.basename(csv_path).split('_')[0]
    split_percents = [0.5, 0.1, 0.4]

    description_mode = 'combined'  # 'combined' or 'separate'
    if 'clean' in csv_path:
        class_name_column = 'class_name'
        class_name_extraction_fn = None
    else:
        class_name_column = 'stimulus_file'
        class_name_extraction_fn = lambda s: re.split(r'\d+', s)[0]
    # Parameters for few shot prompting
    k = 3
    azure = True
    shuffle_train = False
    shuffle_test_mode = 'random'
    
    # Parameter verification
    assert args.gpt_prompt_mode in ['single_class', 'multi_class']
    assert args.gpt_response_type in ['prediction', 'probability_array']
    # single_class must use probability_array
    if args.gpt_prompt_mode == 'single_class':
        args.gpt_response_type = 'probability_array'

    # Set model type and corresponding sleep buffer depending on rate limits
    assert args.gpt_model in ['gpt-35-allison', 'gpt-35-instruct-allison', 'gpt-4']

    if 'gpt-35' in args.gpt_model:
        sleep_buffer = 0.25
    else:
        sleep_buffer = 2

    # Number of test samples in between logging and saving
    log_frequency = 1
    save_frequency = 3
    seed = 0
    # overwrite = False
    experiment_id = args.experiment_id
    debug = args.debug
    if debug:
        n_test = 1
    else:
        n_test = args.n_test

    # Re-run data splitting
    if args.mode == 'split_data':
        category = os.path.basename(csv_path).split('_')[0]

        get_data_split(
            csv_path=csv_path,
            split_percents=split_percents,
            class_name_column=class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            seed=seed,
            overwrite=True)
    # Prompt GPT
    elif args.mode == 'prompt':
        k_shot_gpt_prompting(
            csv_path=csv_path,
            split_percents=split_percents,
            class_name_column=class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            k=k,
            mask_class_name=args.mask_class_name,
            azure=azure,
            shuffle_train=shuffle_train,
            shuffle_test_mode=shuffle_test_mode,
            category=category,
            gpt_prompt_mode=args.gpt_prompt_mode,
            description_mode=description_mode,
            gpt_response_type=args.gpt_response_type,
            # GPT parameters
            gpt_model=args.gpt_model,
            sleep_buffer=sleep_buffer,
            log_frequency=log_frequency,
            save_frequency=save_frequency,
            n_test=n_test,
            seed=seed,
            experiment_id=experiment_id,
            overwrite=args.overwrite,
            debug=debug)
    else:
        raise ValueError("Mode {} not supported".format(args.mode))