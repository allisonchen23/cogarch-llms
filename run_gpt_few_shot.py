import argparse
import os, sys
sys.path.insert(0, 'src')

from utils import utils
from gpt_few_shot import get_data_split, k_shot_gpt_prompting
from post_processing import process

GPT_DEPLOYMENTS = {
    # 'us-east': ['gpt-35-allison', 'gpt-35-16k-allison', 'gpt-4', 'gpt-4-32k'],
    'australia-east': [
        'gpt-35', 
        'gpt-35-turbo',
        # 'gpt-35-turbo-16k', 
        'gpt-4', 
        'gpt-4-32k', 
        # 'gpt-4-vision-preview'
        'gpt-4-1106-preview', # gpt-4-turbo
        'gpt-4-vision-preview'
    ],
    # 'us-west': [
    #     'gpt-4-vision',
    #     'gpt-4-1106-preview' # gpt-4-turbo
    # ],
    # 'us-east': [
    #     'gpt-4-1106-preview'
    # ]

}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # General information
    parser.add_argument('--mode', type=str, default='prompt', help="Choose one of 'prompt' or 'split_data'")
    parser.add_argument('--csv_path', type=str, required=True, help='Path to CSV')
    parser.add_argument('--k', type=int, default=3, help='Number of samples per class in prompting')
    parser.add_argument('--n_test', type=int, default=None, help='Number of samples to prompt GPT with')
    parser.add_argument('--use_val', action='store_true', help='If set, use validation instead of test set')

    parser.add_argument('--seed', type=int, default=0, help='Seed for reproducibility')
    parser.add_argument('--experiment_id', type=str, default='',
        help='String to add to save path if desired to have experiment IDs')
    parser.add_argument('--overwrite', action='store_true', default=False,
        help='If set to true, overwrite prompts')
    parser.add_argument('--n_test_batch', type=int, default=None,
        help='Batch size for testing. None means no batching. Must be positive integer')
    # Tag selection/shuffling parameters
    parser.add_argument('--min_n_tags', type=int, default=None, 
        help='Minimum number of tags in each sample. Filters samples with less. Required for tag subset selection')
    parser.add_argument('--subset_n_tags', type=int, default=None, 
        help='If choosing subset of tags, number of tags per subset.')
    parser.add_argument('--subset_n_tags_seed', type=int, default=None,
        help='Seed for selecting tag subset. >=0 sets seed, <0 is random seed, None is no randomization')
    # Sampling training parameters, shuffling seeds
    parser.add_argument('--random_sample_k_seed', type=int, default=0, help='Seed value for selecting training samples')
    parser.add_argument('--shuffle_class_list_seed', type=int, default=None, 
        help='Seed for shuffling order of class names in prompt. <0 is random seed, None is do not shuffle')
    parser.add_argument('--shuffle_tags_seed', type=int, default=None, 
        help='Seed for shuffling tags. >=0 sets seed, <0 is random seed, None is no shuffle')
    parser.add_argument('--shuffle_train_seed', type=int, default=None, 
        help='Seed for shuffling training samples. >=0 sets seed, <0 is random seed, None is no shuffle')
    parser.add_argument('--shuffle_test_seed', type=int, default=0, 
        help='Seed for shuffling testing samples. >=0 sets seed, <0 is random seed, None is no shuffle')
    
    # Masking parameters
    parser.add_argument('--mask_label_in_description', action='store_true', help='If set, mask instances of label in descriptions')
    parser.add_argument('--mask_string', type=str, default=None,
        help='If mask_label_in_description is True, this is string to mask labels with. None means drop word')
    parser.add_argument('--fake_label_mode', type=str, nargs='+', default=[],
        help='If set, mask out class name in prompts')
    parser.add_argument('--fake_label_seed', type=int, default=None, 
        help='Seed for selecting fake labels. >=0 sets seed, <0 is no seed (random), None is select in order')
    # Data and prompting parameters
    parser.add_argument('--class_name_column', type=str, default='class_name',
        help="Name of column to pull class names. Default: 'class_name'")
    parser.add_argument('--class_subset_id', type=str, default=None, 
        help='Value of subset ID in the class_subset_dict_path')
    # parser.add_argument('--class_subset_dict_path', type=str, default=None,
    #     help='Path to dictionary mapping subset_ids to class_name_column to class names')
    parser.add_argument('--text_column', type=str, default='description',
        help="Name of column to pull text descriptions. Default: 'description'")
    # parser.add_argument('--gpt_prompt_mode', type=str, default='multi_class',
    #     help='Single or multi-class training prompts (default: multi)')
    # parser.add_argument('--gpt_response_type', type=str, default='prediction',
    #     help='GPT response type (either \'prediction\' or \'probability_array\')')
    # parser.add_argument('--prompt_none', action='store_true', help="If set, prompt GPT to predict 'None' if unsure.")
    parser.add_argument('--gpt_model', type=str, default='gpt-35-allison',
        help="Name of GPT model. Choose from ['gpt-35-allison', 'gpt-35-instruct-allison', 'gpt-4']")
    parser.add_argument('--region', type=str, default='australia-east', help='Region for GPT instance to use')
    # GPT-4V
    parser.add_argument('--gpt_4v', action='store_true', 
        help='If set, utilize images')
    parser.add_argument('--high_image_res', action='store_true',
        help='If set, utilize high image resolution. Only used if args.gpt_4v is True')
    # Debugging related parameters
    parser.add_argument('--debug', action='store_true', help='If set, create debug directory')
    parser.add_argument('--no_gpt', action='store_true', help='If set, do not send OpenAI requests')
    
    args = parser.parse_args()

    # Parameters for data
    csv_path = args.csv_path # 'data/neurips_caption_datasets/automobiles_captions_imcapautv2.csv'
    dataset_id = os.path.basename(csv_path).split('.csv')[0]
    split_percents = [0.5, 0.1, 0.4]

    # Obtain class subset
    if args.class_subset_id is not None:
        subset_dict_path = os.path.join(os.path.dirname(args.csv_path), 'subset_dict.json')
        if not os.path.exists(subset_dict_path):
            raise ValueError("Subset dictionary not found at {}".format(subset_dict_path))
        subset_dict = utils.read_file(subset_dict_path)
        class_subset = subset_dict[args.class_subset_id][args.class_name_column]
    else:
        class_subset = None
    class_name_extraction_fn = None

    # These parameters haven't changed in months
    gpt_response_type = 'prediction'
    gpt_prompt_mode = 'multi_class'

    # k-shot, batching, & randomness parameters
    # k = 3
    assert args.k >= 0
    if args.n_test_batch is not None:
        assert type(args.n_test_batch) == int and args.n_test_batch > 0

    random_sample_k_mode = 'seed'
    if args.random_sample_k_seed is None:
        args.random_sample_k_seed = args.seed
    shuffle_test_mode = 'seed'  # how to shuffle test data
    # description_mode = 'combined'  # 'combined' or 'separate'

    # assert args.prompt_none  # for now, always prompt none
    prompt_none = True
    # GPT API related parameters
    azure = True

    assert args.gpt_model in GPT_DEPLOYMENTS[args.region], "Unrecognized model deployment, try one of {}".format(GPT_DEPLOYMENTS[args.region])
    if args.gpt_4v:
        assert args.gpt_model == 'gpt-4-vision-preview', "Cannot run vision capabilities if model != 'gpt-4-vision'"

    flag_filtered_content = True
    # assert args.gpt_model in [
    #     'gpt-35-allison', 
    #     'gpt-35-instruct-allison', 
    #     'gpt-35-16k-allison',
    #     'gpt-4', 
    #     'gpt-4-32k',
    #     # 'text-embedding-ada-002' # text embedding model
    #     ]
    
    # sleep_buffer_dict = {
    #     'gpt-35-16k-allison': 0.15,
    #     'gpt-35-turbo': 0.1,
    #     'gpt-35': 0.1,
    #     'gpt-35-allison': 0.1,
    #     'gpt-4': 0.5,
    #     'gpt-4-32k': 0.6
    # }
    # sleep_buffer = sleep_buffer_dict[args.gpt_model]
    sleep_buffer = None
    temperature = 0

    # Number of test samples in between logging and saving
    log_frequency = 1
    save_frequency = 1

    # seed = 0

    experiment_id = args.experiment_id
    if args.debug and args.n_test > 10:
        n_test = 10
    else:
        n_test = args.n_test

    if args.mode == 'split_data':
        get_data_split(
            csv_path=csv_path,
            split_percents=split_percents,
            class_name_column=args.class_name_column,
            dataset_id=dataset_id,
            class_name_extraction_fn=class_name_extraction_fn,
            seed=args.seed,
            overwrite=True)

    elif args.mode == 'prompt':
        outputs_save_path = k_shot_gpt_prompting(
            csv_path=csv_path,
            use_val=args.use_val,
            split_percents=split_percents,
            class_name_column=args.class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            class_subset=class_subset,
            text_column=args.text_column,
            k=args.k,
            n_test_batch=args.n_test_batch,
            # Tag filtering/selection
            min_n_tags=args.min_n_tags,
            subset_n_tags=args.subset_n_tags,
            subset_n_tags_seed=args.subset_n_tags_seed,
            # Sampling training 
            random_sample_k_mode=random_sample_k_mode,
            random_sample_k_seed=args.random_sample_k_seed,
            # Label masking/fake labels
            do_mask_label_in_description=args.mask_label_in_description,
            mask_string=args.mask_string,
            fake_label_mode=args.fake_label_mode,
            fake_label_seed=args.fake_label_seed,
            dataset_id=dataset_id,
            shuffle_class_list_seed=args.shuffle_class_list_seed,
            shuffle_tags_seed=args.shuffle_tags_seed,
            shuffle_train_seed=args.shuffle_train_seed,
            # shuffle_test_mode=shuffle_test_mode,
            shuffle_test_seed=args.shuffle_test_seed,
            gpt_prompt_mode=gpt_prompt_mode,
            # description_mode=description_mode,
            gpt_response_type=gpt_response_type,
            prompt_none=prompt_none,
            # GPT parameters
            azure=azure,
            region=args.region,
            gpt_model=args.gpt_model,
            sleep_buffer=sleep_buffer,
            temperature=temperature,
            log_frequency=log_frequency,
            save_frequency=save_frequency,
            n_test=n_test,
            seed=args.seed,
            flag_filtered_content=flag_filtered_content,
            # GPT-4V
            gpt_4v=args.gpt_4v,
            high_image_res=args.high_image_res,
            experiment_id=experiment_id,
            overwrite=args.overwrite,
            debug=args.debug,
            no_gpt=args.no_gpt)
        
        # If running into token limits and not using long-range models, set GPT model to long range and run again
        if type(outputs_save_path) == ValueError and \
            "This model's maximum context length is" in str(outputs_save_path): # Not actually output, error message about maxing out token limit
            if args.gpt_model == 'gpt-35-allison':
                args.gpt_model = 'gpt-35-16k-allison'
            if args.gpt_model == 'gpt-35-turbo':
                args.gpt_model = 'gpt-35-turbo-16k'
            elif args.gpt_model == 'gpt-4':
                args.gpt_model = 'gpt-4-32k'
            else:
                args.gpt_model = None

            if args.gpt_model is not None:
                # sleep_buffer = sleep_buffer_dict[args.gpt_model]
                outputs_save_path = k_shot_gpt_prompting(
                    csv_path=csv_path,
                    use_val=args.use_val,
                    split_percents=split_percents,
                    class_name_column=args.class_name_column,
                    class_name_extraction_fn=class_name_extraction_fn,
                    class_subset=class_subset,
                    text_column=args.text_column,
                    k=args.k,
                    n_test_batch=args.n_test_batch,
                    # Tag filtering/selection
                    min_n_tags=args.min_n_tags,
                    subset_n_tags=args.subset_n_tags,
                    subset_n_tags_seed=args.subset_n_tags_seed,
                    # Sampling training 
                    random_sample_k_mode=random_sample_k_mode,
                    random_sample_k_seed=args.random_sample_k_seed,
                    # Label masking/fake labels
                    do_mask_label_in_description=args.mask_label_in_description,
                    mask_string=args.mask_string,
                    fake_label_mode=args.fake_label_mode,
                    fake_label_seed=args.fake_label_seed,
                    dataset_id=dataset_id,
                    shuffle_class_list_seed=args.shuffle_class_list_seed,
                    shuffle_tags_seed=args.shuffle_tags_seed,
                    shuffle_train_seed=args.shuffle_train_seed,
                    # shuffle_test_mode=shuffle_test_mode,
                    shuffle_test_seed=args.shuffle_test_seed,
                    gpt_prompt_mode=gpt_prompt_mode,
                    # description_mode=description_mode,
                    gpt_response_type=gpt_response_type,
                    prompt_none=prompt_none,
                    # GPT parameters
                    azure=azure,
                    region=args.region,
                    gpt_model=args.gpt_model,
                    sleep_buffer=sleep_buffer,
                    temperature=temperature,
                    log_frequency=log_frequency,
                    save_frequency=save_frequency,
                    n_test=n_test,
                    seed=args.seed,
                    flag_filtered_content=flag_filtered_content,
                    # GPT-4V
                    gpt_4v=args.gpt_4v,
                    high_image_res=args.high_image_res,
                    experiment_id=experiment_id,
                    overwrite=args.overwrite,
                    debug=args.debug,
                    no_gpt=args.no_gpt)
        
        if outputs_save_path is not None:
            # Store list of all directories that need to be processed in backlogs/backlogs.txt
            if args.debug:
                backlog_path = os.path.join('backlogs', 'debug_backlogs.txt')
            else:
                backlog_path = os.path.join('backlogs', 'backlogs.txt')
            utils.ensure_dir(os.path.dirname(backlog_path))
            with open(backlog_path, 'a') as f:
                f.write("{}\n".format(outputs_save_path))
            
            # Run post-processing
            try:
                process(
                    pickle_outputs_path=outputs_save_path
                )
            except:
                exit
            
    else:
        raise ValueError("Mode {} not supported".format(args.mode))