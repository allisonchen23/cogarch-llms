import argparse
import os, sys
sys.path.insert(0, 'src')

from utils import utils
from few_shot import get_data_split, k_shot_prompting
from post_processing import process
from constants import FAMILY_MAP

GPT_DEPLOYMENTS = {
    # 'us-east': ['gpt-35-allison', 'gpt-35-16k-allison', 'gpt-4', 'gpt-4-32k'],
    'australia-east': [
        'gpt-35', 
        'gpt-35-turbo',
        'gpt-4', 
        'gpt-4-32k', 
        'gpt-4-1106-preview', # gpt-4-turbo
        'gpt-4-vision-preview'
    ],

}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Data information
    parser.add_argument('--mode', type=str, default='prompt', help="Choose one of 'prompt' or 'split_data'")
    parser.add_argument('--csv_path', type=str, required=True, help='Path to CSV')
    parser.add_argument('--use_val', action='store_true', help='If set, use validation instead of test set')
    parser.add_argument('--custom_test_path', default=None,
        help='Path to custom test CSV. Not compatible with use_val')
    parser.add_argument('--k', type=int, default=3, help='Number of samples per class in prompting')
    parser.add_argument('--n_test', type=int, default=None, help='Number of samples to prompt GPT with')
    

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
    parser.add_argument('--shuffle_train_labels_seed', type=int, default=None, 
        help='Seed for shuffling training labels (inaccurate training labels). >=0 sets seed, <0 is random seed, None is no shuffle')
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
    parser.add_argument('--prompt_response', action='store_true', 
        help='If set, prompt response for model to fill in')
    # Data and prompting parameters
    parser.add_argument('--class_name_column', type=str, default='class_name',
        help="Name of column to pull class names. Default: 'class_name'")
    parser.add_argument('--class_subset_id', type=str, default=None, 
        help='Value of subset ID in the class_subset_dict_path')
    parser.add_argument('--class_subset_path', type=str, default=None, 
        help='Path to list of newline delimited classes')
    parser.add_argument('--text_column', type=str, default='description',
        help="Name of column to pull text descriptions. Default: 'description'")
    parser.add_argument('--model_name', type=str, default='gpt-35-allison',
        help="Name of GPT model. Choose from ['gpt-35-allison', 'gpt-35-instruct-allison', 'gpt-4']")
    parser.add_argument('--query_mode', type=str, default='prompt', choices=['prompt', 'probability'],
        help="Mode of obtaining prediction. 'probability' only supported with LLaMA family")
    parser.add_argument('--probability_mode', type=str, default=None,
        help='Mode for probability based querying with LLaMA (e.g. perplexity, avg_log_likelihood)')
    parser.add_argument('--region', type=str, default='australia-east', help='Region for GPT instance to use')
    parser.add_argument('--sleep_buffer', type=float, default=None, 
        help='Sleep buffer, if None, will calculate automatically')
    # GPT-4V
    parser.add_argument('--use_images', action='store_true', 
        help='If set, utilize images')
    parser.add_argument('--high_image_res', action='store_true',
        help='If set, utilize high image resolution. Only used if args.use_images is True')
    # Debugging related parameters
    parser.add_argument('--debug', action='store_true', help='If set, create debug directory')
    parser.add_argument('--no_model', action='store_true', help='If set, do not send OpenAI requests')
    
    args = parser.parse_args()

    # Parameters for data
    csv_path = args.csv_path # 'data/neurips_caption_datasets/automobiles_captions_imcapautv2.csv'
    dataset_id = os.path.basename(csv_path).split('.csv')[0]
    split_percents = [0.5, 0.1, 0.4]

    # Obtain class subset
    if args.class_subset_id is not None:
        assert args.class_subset_path is None, "Cannot pass in value for class_subset_id and class_subset_path"
        subset_dict_path = os.path.join(os.path.dirname(args.csv_path), 'subset_dict.json')
        if not os.path.exists(subset_dict_path):
            raise ValueError("Subset dictionary not found at {}".format(subset_dict_path))
        subset_dict = utils.read_file(subset_dict_path)
        class_subset = subset_dict[args.class_subset_id][args.class_name_column]
    elif args.class_subset_path is not None:
        class_subset = utils.read_file(args.class_subset_path)
    else:
        class_subset = None
    class_name_extraction_fn = None

    # These parameters haven't changed in months
    # gpt_response_type = 'prediction'
    # gpt_prompt_mode = 'multi_class'

    # k-shot, batching, & randomness parameters
    assert args.k >= 0
    if args.n_test_batch is not None:
        assert type(args.n_test_batch) == int and args.n_test_batch > 0

    random_sample_k_mode = 'seed'
    if args.random_sample_k_seed is None:
        args.random_sample_k_seed = args.seed
    shuffle_test_mode = 'seed'  # how to shuffle test data

    prompt_none = True
    # GPT API related parameters
    azure = True
    
    family_name = FAMILY_MAP[args.model_name]
    if family_name == 'gpt':
        assert args.model_name in GPT_DEPLOYMENTS[args.region], "Unrecognized model deployment, try one of {}".format(GPT_DEPLOYMENTS[args.region])
    if args.use_images:
        assert args.model_name == 'gpt-4-vision-preview' \
            or family_name == 'claude'\
            or 'llava' in args.model_name, \
              "Cannot run vision capabilities if model != 'gpt-4-vision', is not part of claude family, or is not LLaVA"
        if 'llava' in args.model_name:
            assert args.k == 0, "LLaVA does not support k-shot"

    flag_filtered_content = True

    # sleep_buffer = None
    temperature = 0

    # Number of test samples in between logging and saving
    log_frequency = 1
    save_frequency = 1


    experiment_id = args.experiment_id
    if args.debug and (args.n_test is None or args.n_test > 10):
        args.n_test = 10

    # Manually correct any non-meaningful parameters
    if args.k == 0 and args.random_sample_k_seed is not None:
        args.random_sample_k_seed = None
    if args.k == 0 and args.shuffle_train_seed is not None:
        args.shuffle_train_seed = None
    if family_name == 'llama' and args.sleep_buffer is not None:
        args.sleep_buffer = None
    if args.use_images:
        args.mask_label_in_description = False
        args.mask_string = None
        args.shuffle_tags_seed = None

    if args.probability_mode == 'dcpmi':
        args.probability_mode = "DCPMI"
    if args.query_mode == 'prompt':
        args.probability_mode = None
    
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
        outputs_save_path = k_shot_prompting(
            csv_path=csv_path,
            use_val=args.use_val,
            custom_test_path=args.custom_test_path,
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
            prompt_response=args.prompt_response,
            dataset_id=dataset_id,
            # Shuffling
            shuffle_class_list_seed=args.shuffle_class_list_seed,
            shuffle_tags_seed=args.shuffle_tags_seed,
            shuffle_train_seed=args.shuffle_train_seed,
            shuffle_train_labels_seed=args.shuffle_train_labels_seed,
            shuffle_test_seed=args.shuffle_test_seed,
            # gpt_prompt_mode=gpt_prompt_mode,
            # gpt_response_type=gpt_response_type,
            prompt_none=prompt_none,
            # Query parameters
            query_mode=args.query_mode,
            probability_mode=args.probability_mode,
            # GPT parameters
            azure=azure,
            region=args.region,
            model_name=args.model_name,
            sleep_buffer=args.sleep_buffer,
            temperature=temperature,
            log_frequency=log_frequency,
            save_frequency=save_frequency,
            n_test=args.n_test,
            seed=args.seed,
            flag_filtered_content=flag_filtered_content,
            # GPT-4V
            use_images=args.use_images,
            high_image_res=args.high_image_res,
            experiment_id=experiment_id,
            overwrite=args.overwrite,
            debug=args.debug,
            no_model=args.no_model)
        
        # If running into token limits and not using long-range models, set GPT model to long range and run again
        if type(outputs_save_path) == ValueError and \
            "This model's maximum context length is" in str(outputs_save_path): # Not actually output, error message about maxing out token limit
            if args.model_name == 'gpt-35-allison':
                args.model_name = 'gpt-35-16k-allison'
            if args.model_name == 'gpt-35-turbo':
                args.model_name = 'gpt-35-turbo-16k'
            elif args.model_name == 'gpt-4':
                args.model_name = 'gpt-4-32k'
            else:
                args.model_name = None

            if args.model_name is not None:
                # sleep_buffer = sleep_buffer_dict[args.model_name]
                outputs_save_path = k_shot_prompting(
                    csv_path=csv_path,
                    use_val=args.use_val,
                    custom_test_path=args.custom_test_path,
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
                    prompt_response=args.prompt_response,
                    dataset_id=dataset_id,
                    # Shuffling
                    shuffle_class_list_seed=args.shuffle_class_list_seed,
                    shuffle_tags_seed=args.shuffle_tags_seed,
                    shuffle_train_seed=args.shuffle_train_seed,
                    shuffle_train_labels_seed=args.shuffle_train_labels_seed,
                    shuffle_test_seed=args.shuffle_test_seed,
                    # gpt_prompt_mode=gpt_prompt_mode,
                    # gpt_response_type=gpt_response_type,
                    prompt_none=prompt_none,
                    # Query parameters
                    query_mode=args.query_mode,
                    probability_mode=args.probability_mode,
                    # GPT parameters
                    azure=azure,
                    region=args.region,
                    model_name=args.model_name,
                    sleep_buffer=args.sleep_buffer,
                    temperature=temperature,
                    log_frequency=log_frequency,
                    save_frequency=save_frequency,
                    n_test=args.n_test,
                    seed=args.seed,
                    flag_filtered_content=flag_filtered_content,
                    # GPT-4V
                    use_images=args.use_images,
                    high_image_res=args.high_image_res,
                    experiment_id=experiment_id,
                    overwrite=args.overwrite,
                    debug=args.debug,
                    no_model=args.no_model)
        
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