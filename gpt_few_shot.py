import argparse
from datetime import datetime
import math
import numpy as np
import os
import pandas as pd
import pickle
import re
import sys
import time
from tqdm import tqdm
import wandb

sys.path.insert(0, 'src')
from utils.utils import ensure_dir, list_to_dict, read_file, read_lists, informal_log, read_pickle, write_pickle
from utils import gpt_utils
from utils.data_utils import get_class_names

'''
Train/val/test split functions
'''

def split_csvs(csv_path,
               split_percents,
               class_name_column,
               class_name_extraction_fn=None,
               seed=0):
    '''
    Split CSVs into train/val/test stratified by class
    '''

    # src_dir = 'data/data_splits/various/combined/classes/50_10_40'
    # dst_dir = 'data/data_splits/various/combined/categories/50_10_40'
    # Special case to build up categories split from classes split
    if 'categories' in csv_path and 'various' in csv_path:
        # ensure_dir(dst_dir)
        src_dir = 'data/data_splits/various/combined/classes/50_10_40'
        if not os.path.exists(src_dir):
            raise ValueError("Run get_data_splits() on {} first".format(os.path.dirname(src_dir)))
        class_mappings = {
            'animal face': 'animal',
            'animal body': 'animal',
            'human face': 'human',
            'human body': 'human',
            'artificial object': 'object',
            'natural object': 'object'
        }
        filenames = ['train_split.csv', 'val_split.csv', 'test_split.csv']
        dfs = []
        for filename in filenames:
            src_path = os.path.join(src_dir, filename)
            if os.path.isdir(src_path):
                continue
            df = read_file(src_path)
            df = df.replace({'class_name': class_mappings})
            dfs.append(df)
        return dfs  # train, val, test
    # Assert has valid values for train/val/splits
    assert len(split_percents) == 3
    assert np.sum(split_percents) == 1.0
    df = pd.read_csv(csv_path)
    class_names = get_class_names(
        df=df,
        column_name=class_name_column,
        extraction_fn=class_name_extraction_fn)

    unique_class_names = sorted(list(set(class_names)))
    df['class_name'] = class_names

    # Empty lists to hold the rows for dataframe
    train_dfs = []
    val_dfs = []
    test_dfs = []

    # Iterate through classes and extract same % of samples from each class
    for class_name in unique_class_names:
        class_df = df[df['class_name'] == class_name]
        # shuffle rows
        class_df = class_df.sample(frac=1, random_state=seed)

        # Calculate number of samples per split
        n_rows = len(class_df)
        n_train = math.floor(n_rows * split_percents[0])
        n_val = math.floor(n_rows * split_percents[1])
        n_test = n_rows - n_train - n_val

        # Add to each split's dataframe
        train_dfs.append(class_df[:n_train])
        val_dfs.append(class_df[n_train:n_train + n_val])
        test_dfs.append(class_df[n_train + n_val:])


    # Concatenate dfs
    train_df = pd.concat(train_dfs)
    val_df = pd.concat(val_dfs)
    test_df = pd.concat(test_dfs)

    train_df.insert(0, 'index', [i for i in range(len(train_df))])
    val_df.insert(0, 'index', [i for i in range(len(val_df))])
    test_df.insert(0, 'index', [i for i in range(len(test_df))])

    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    return train_df, val_df, test_df

def get_data_split(csv_path,
                   split_percents,
                   class_name_column,
                   class_name_extraction_fn=None,
                   seed=0,
                   overwrite=False):
    '''
    Return the stored data split if it exists, otherwise make and save the data
    '''
    if 'data_splits' in csv_path:
        restore_dir = os.path.dirname(csv_path)
    else:
        restore_dir = os.path.join('data', 'data_splits', category)
    ensure_dir(restore_dir)

    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    train_save_path = os.path.join(restore_dir, split_str, 'train_split.csv')
    val_save_path = os.path.join(restore_dir, split_str, 'val_split.csv')
    test_save_path = os.path.join(restore_dir, split_str, 'test_split.csv')

    if not overwrite and os.path.exists(train_save_path) and \
        os.path.exists(val_save_path) and \
        os.path.exists(test_save_path):
        train_df = pd.read_csv(train_save_path)
        val_df = pd.read_csv(val_save_path)
        test_df = pd.read_csv(test_save_path)

        print("Restored CSVs for train/val/test from {}".format(os.path.dirname(train_save_path)))

        return train_df, val_df, test_df

    ensure_dir(os.path.join(restore_dir, split_str))

    train_df, val_df, test_df = split_csvs(
        csv_path=csv_path,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed)

    # Save CSVs
    train_df.to_csv(train_save_path, index=False)
    val_df.to_csv(val_save_path, index=False)
    test_df.to_csv(test_save_path, index=False)
    print("Saved CSVs for train/val/test to {}".format(os.path.dirname(train_save_path)))

    return train_df, val_df, test_df

'''
Helpers for k-shot sampling
'''
def get_k_samples(df,
                  k,
                  class_name=None,
                  seed=0):
    '''
    Given path to training CSV and a value of k, return descriptions and labels for sampled data.

    Arg(s):
        df : pd.DataFrame
        k : int
            Number of samples/class to learn from
        class_name : str or None
            if None, return k samples per class
    '''
    assert type(k) == int and k > 0

    if class_name is not None:
        df = df[df['class_name'] == class_name]
        samples = df.sample(n=k, random_state=seed)
        return samples

    samples = []
    unique_class_names = set(df['class_name'].to_list())
    for class_name in unique_class_names:
        class_df = df[df['class_name'] == class_name]
        class_samples = class_df.sample(n=k, random_state=seed)
        samples.append(class_samples)
    samples = pd.concat(samples)

    return samples

'''
Functions for converting train and test DataFrames into GPT prompts
'''
def _make_single_class_train_prompt(k_samples_df):
    '''
    Given training samples for a specific class, craft a prompt for GPT

    Arg(s):
        k_samples_df : pd.DataFrame
            k samples for training in single class

    Returns:
        str : prompt for training
    '''
    class_names = k_samples_df['class_name']
    assert len(set(class_names)) == 1
    class_name = np.unique(class_names)[0]

    prompt = "Here are a few text descriptions of images of the {} class. ".format(class_name)
    prompt += "Given a new text description, you will estimate the probability it is part of the {} class rounded to 3 decimal places.\n\n".format(class_name)

    for idx,(_, sample) in enumerate(k_samples_df.iterrows()):
        prompt += "Description {}: {}\n\n".format(idx+1, sample['description'])

    return prompt

def _make_single_class_prompt(train_samples_df,
                              test_samples_df):
    '''
    Given the training and testing samples, return a 2D array of prompts
    The outer dimension corresponds to each test sample
    The inner dimension corresponds with each classes k-shot training prompts

    Arg(s):
        train_samples_df : pd.DataFrame
        test_samples_df : pd.DataFrame

    Returns:
        list[list[str]]
    '''

    train_prompts = []
    unique_class_names = sorted(list(set(train_samples_df['class_name'])))

    for class_name in unique_class_names:
        train_prompt = _make_single_class_train_prompt(train_samples_df[train_samples_df['class_name'] == class_name])
        train_prompts.append(train_prompt)
    test_prompts = []
    for _, test_sample in test_samples_df.iterrows():

        test_description = test_sample['description']
        cur_test_prompts = [train_prompt + "Here is a new description: {}\nProbability: ".format(test_description) for train_prompt in train_prompts]


        # test_prompt = train_prompt + "Here is a new description: {}\nProbability: ".format(test_description)
        test_prompts.append(cur_test_prompts)

    return test_prompts

def _make_multi_class_train_prompt(train_samples_df, 
                                   unique_class_names,
                                   response_type,
                                   mask_class_name=False):
    '''
    Given a DataFrame of k training samples for each class, craft a training prompt for LLM

    Arg(s):
        train_samples_df : pd.DataFrame
            training samples for each class
        unique_class_names : list[str]
            Sorted list of unique classes
        response_type : str
            Either 'prediction' or 'probability array' depending on type of GPT response requested.
        mask_class_name : bool
            If true, do not provide class names

    Returns:
        prompt : str
            Training prompt utilizing all the samples for in-context prompting
    '''
    # unique_classes = sorted(list(set(train_samples_df['class_name'].to_list())))
    class_idx_dict = list_to_dict(unique_class_names)

    n_classes = len(unique_class_names)
    k = len(train_samples_df) / len(unique_class_names)
    # Assert same number of samples per class
    for class_name in unique_class_names:
        n_rows = len(train_samples_df[train_samples_df['class_name'] == class_name])
        assert n_rows == k

    strings = []
    roles = []
    # Build instructions
    
    instructions = 'You will be shown text descriptions and correct class labels corresponding to images in one of the following {} classes: '.format(
        n_classes)
    if mask_class_name:
        instructions += '{}. '.format(str([i for i in range(n_classes)]))
    else:
        instructions += '{}. '.format(str(unique_class_names))

    if response_type == 'prediction':
        instructions += 'When presented with a new image description, predict the most probable class label.'
    elif response_type == 'probability_array':
        instructions += 'When presented with a new image description, return a probability array with the likelihood that the new description belongs to each class.'
    # Append instructions
    # prompt = instructions
    strings.append(instructions)
    roles.append('system')

    # Add examples
    for class_idx, class_name in enumerate(unique_class_names):
        class_rows = train_samples_df[train_samples_df['class_name'] == class_name]
        for idx, (_, row) in enumerate(class_rows.iterrows()):
            description = 'Description: {}'.format(row['description'])
            strings.append(description)
            roles.append('user')
            # Add the class label
            if mask_class_name:
                strings.append(str(class_idx_dict[class_name]))
            else:
                strings.append(class_name)
            roles.append('assistant')
        # prompt += 'Class {}: {}\n'.format(class_idx+1, class_name)
        # class_rows = train_samples_df[train_samples_df['class_name'] == class_name]
        # for idx, (_, row) in enumerate(class_rows.iterrows()):
        #     prompt += 'Description {}: {}\n'.format(idx+1, row['description'])
        # prompt += '\n'
    return strings, roles
    # return prompt

def _make_multi_class_prompt(train_samples_df,
                             test_samples_df,
                             unique_class_names,
                             response_type='prediction',
                             mask_class_name=False):
    '''
    Given training and test samples, return list of strings for prompts for each test sample

    Arg(s):
        train_samples_df : pd.DataFrame
            DataFrame with all the samples used for training
        test_samples_df : pd.DataFrame
            DataFrame with test samples to evaluate LLM on
        unique_class_names : list[str]
            Sorted list of unique classes
        response_type : str
            choose from 'prediction' or 'probability_array'
        mask_class_name : bool
            If true, do not provide class names

    Returns:
        test_prompts, test_roless : list[list[str]], list[list[str]]
            Outer lists correspond with each test sample, inner lists correspond with prompts for each test sample
    '''
    train_strings, train_roles = _make_multi_class_train_prompt(
        train_samples_df, 
        unique_class_names=unique_class_names,
        response_type=response_type,
        mask_class_name=mask_class_name)
    
    test_role = 'user'

    test_prompts = []
    test_roless = []
    for test_idx, test_sample in test_samples_df.iterrows():
        test_prompt = train_strings + ['Description: {}'.format(test_sample['description'])]
        test_roles = train_roles + [test_role]
        test_prompts.append(test_prompt)
        test_roless.append(test_roles)
        # if response_type == 'prediction':
        #     prompt = train_prompt + 'Here is the new description: {}\nPredicted class label: '.format(test_sample['description'])
        # elif response_type == 'probability_array':
        #     prompt = train_prompt + 'Here is the new description: {}\nProbability array: '.format(test_sample['description'])
        # else:
        #     raise ValueError("Response type '{}' not supported".format(response_type))
        # test_prompts.append(prompt)

    # return test_prompts
    return test_prompts, test_roless

def make_gpt_prompts(train_samples_df,
                     test_samples_df,
                     unique_class_names,
                     prompt_mode,
                     response_type='prediction',
                     mask_class_name=False):
    '''
    Given all the train and test samples, return array of prompts or single prompt for each test sample.

    If prompt_mode == 'single_class', return array of prompts for each test sample, each corresponding with training samples for a single class
    If prompt_mode == 'multi_class', return 1 prompt for each test sample, training samples are across all classes

    Arg(s):
        train_samples_df : pd.DataFrame
        test_samples_df : pd.DataFrame
        unique_class_names : list[str]
            Sorted list of unique classes
        prompt_mode : str
        response_type : str
            Denotes if asking GPT for predicted class or a probability array. Only applicable for multi_class prompt_mode
        mask_class_name : bool
            If true, do not provide class names

    Returns:
        list :
            same length as test_samples_df
    '''
    assert prompt_mode in ['single_class', 'multi_class']

    if prompt_mode == 'single_class':
        prompts = _make_single_class_prompt(train_samples_df, test_samples_df)
        return prompts
    elif prompt_mode == 'multi_class':
        test_prompts, test_roles = _make_multi_class_prompt(
            train_samples_df,
            test_samples_df,
            unique_class_names=unique_class_names,
            response_type=response_type,
            mask_class_name=mask_class_name)
        return test_prompts, test_roles
    else:
        raise ValueError("Prompt mode {} not yet supported".format(prompt_mode))


def k_shot_gpt_prompting(csv_path,
                         split_percents,
                         class_name_column,
                         class_name_extraction_fn,
                         k,
                         azure,
                         gpt_prompt_mode,
                         description_mode,
                         gpt_response_type,
                         mask_class_name,
                         shuffle_mode,
                         # GPT parameters
                         gpt_model,
                         sleep_buffer,
                         log_frequency,
                         save_frequency,
                         n_test=None,
                         seed=0,
                         n_attempts=3,
                         experiment_id='',
                         overwrite=False,
                         debug=False):
    '''

    Arg(s):
        csv_path : str
            path to raw data CSV
        split_percents : list[float]
            3 element list for percent of data in train/val/test
        class_name_column : str
            Name in CSV that contains class names
        class_name_extraction_fn : method
            function to extract cleaned class name from class_name_column.
            If None, no processing done
        k : int
            number of samples per class
        azure : bool
            whether to use Azure authentication or not
        mask_class_name: bool
            whether to mask class name or not
        shuffle_mode : str or None
            how to shuffle test data ['random', 'seed', None]
        gpt_prompt_mode : str
            Choose from 'single_class' or 'multi_class' referring to how many classes consist appear in train part of prompt
        description_mode : str
            'combined' or 'separate'. Whether the descriptions are single captions or combined for a single stimulus
        gpt_response_type : str
            Type of response to get if multi_class gpt_prompt_mode. Choose from 'prediction' and 'probability_array'
        gpt_model : str
            model type
        sleep_buffer : int
            number of second between each GPT request (to avoid rate limit errors)
        log_frequency : int
            Number of test samples to print progress for
        save_frequency : int
            number of test samples before saving outputs
        n_test : int or None
            number of test samples to run. If None, do all
        debug : bool
            if True, do not send requests to OpenAI API, return 0.0

    '''
    category = os.path.basename(csv_path).split('_')[0]

    # Create a save directory
    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    # Obtain data splits
    train_df, val_df, test_df = get_data_split(
        csv_path=csv_path,
        # restore_dir=save_data_splits_dir,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed,
        overwrite=False)

    # Get unique classes
    unique_class_names = sorted(list(set(train_df['class_name'].to_list())))
    class_idx_dict = list_to_dict(unique_class_names)
    n_classes = len(unique_class_names)

    # Make save directory
    save_dir = os.path.join(
        'saved',
        '{}_shot'.format(k),
        'use_system',
        experiment_id,  # user defined additional strings
        category,  # e.g. various, fruit,
        '{}_classes'.format(n_classes),
        'mask' if mask_class_name else 'no_mask',
        gpt_model, # gpt-35-allison, gpt-35-instruct-allison, gpt-4
        gpt_prompt_mode,  # single_class, multi_class
        description_mode,  # 'combined', 'separate'
        gpt_response_type,  # prediction, probability_array
        split_str,  # train_val_test
        )  
    ensure_dir(save_dir)
    log_dir = os.path.join(save_dir, 'logs')
    ensure_dir(log_dir)
    if debug:
        log_path = os.path.join(log_dir, '{}_debug.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    else:
        log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    informal_log("Created save directory at {}".format(save_dir), log_path)


    # Obtain k-samples per class from training
    k_shot_train_df = get_k_samples(
        df=train_df,
        k=k,
        seed=seed,
        class_name=None)
    # Make GPT prompts for testing data
    test_prompts_save_path = os.path.join(save_dir, 'test_prompts.pickle')
    if os.path.exists(test_prompts_save_path) and not overwrite:
        prompts = read_pickle(test_prompts_save_path)
        test_prompts = prompts['prompts']
        test_roles = prompts['roles']
        informal_log("Loaded test prompts from {}".format(test_prompts_save_path), log_path)
    else:
        test_prompts, test_roles = make_gpt_prompts(
            train_samples_df=k_shot_train_df,
            test_samples_df=test_df,
            unique_class_names=unique_class_names,
            prompt_mode=gpt_prompt_mode,
            response_type=gpt_response_type,
            mask_class_name=mask_class_name)
        assert len(test_prompts) == len(test_roles)
        prompts = {
            'prompts': test_prompts,
            'roles': test_roles
        }
        write_pickle(prompts, test_prompts_save_path)
        informal_log("Created and saved test prompts to {}".format(test_prompts_save_path), log_path)

    # Load dictionary to keep track of outputs
    outputs_save_path = os.path.join(save_dir, 'gpt_outputs.pickle')
    if os.path.exists(outputs_save_path):
        outputs_dictionary = read_pickle(outputs_save_path)
        # with open(outputs_save_path, 'rb') as f:
            # outputs_dictionary = pickle.load(f)
        informal_log("Loaded saved outputs from {}".format(outputs_save_path), log_path)
    else:
        outputs_dictionary = {}

    if n_test is None or n_test > len(test_prompts):
        n_test = len(test_prompts)

    # Log settings on wandb
    # if n_test == len(test_prompts):
    #     wandb_run = wandb.init(
    #         project='k_shot_gpt',
    #         config={
    #             'k': k,
    #             'category': category,
    #             'gpt_model': gpt_model,
    #             'description_mode': description_mode,
    #             'prompt_mode': gpt_prompt_mode,
    #             'response_type': gpt_response_type,
    #             'mask_class_name': mask_class_name,
    #             'misc': experiment_id,
    #         }
    #     )

    test_idxs = test_df['index'].to_list()

    if shuffle_mode == 'seed':
        np.random.seed(seed)
    if shuffle_mode is not None:  # 'random' or 'seed'
        np.random.shuffle(test_idxs)


    # Authenticate API key
    gpt_utils.authenticate(azure=azure)

    for trial_idx, sample_idx in enumerate(test_idxs[:n_test]):
        # Index prompt, test description, and label
        print(len(test_prompts), sample_idx)
        test_sample_prompt = test_prompts[sample_idx]
        test_role_list = test_roles[sample_idx]
        test_description = test_df['description'].iloc[sample_idx]
        test_label = test_df['class_name'].iloc[sample_idx]
        if mask_class_name:
            test_label = str(class_idx_dict[test_label])

        # Log
        if trial_idx % log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({}): {}'.format(trial_idx+1, n_test, sample_idx, test_label, test_description), log_path)
        # Skip if we already have the output saved
        if test_description in outputs_dictionary:
            informal_log("Sample {} already tested".format(trial_idx+1), log_path)
            continue


        if gpt_prompt_mode == 'single_class':
            sample_probability_array = []
            for prompt in tqdm(test_sample_prompt):
                message = gpt_utils.build_messages(
                    strings=[prompt],
                    gpt_model=gpt_model)
                if debug:
                    probability = 0.0
                else:
                    # If unsucessful request (probably rate limit), wait and try again
                    try:
                        response = gpt_utils.submit_request_multi_tries(
                            n_attempts=n_attempts,
                            sleep_buffer=sleep_buffer,
                            azure=azure,
                            messages=message,
                            model=gpt_model,
                            log_path=log_path
                        )
                    except Exception as e:
                        informal_log("{} See log for details".format(e), log_path)
                        return

                    time.sleep(sleep_buffer)
                    probability = gpt_utils.get_response_strings(
                        response,
                        gpt_model=gpt_model)[0]
                    try:
                        probability = float(probability)
                    except:
                        pass
                    sample_probability_array.append(probability)
            if len(sample_probability_array) == n_classes:
                outputs_dictionary[test_description] = {
                    'idx': sample_idx,
                    'label': test_label,
                    'logits': sample_probability_array
                }
            else:
                informal_log("Sample {} has incomplete probability array ({} elements).".format(sample_idx, len(sample_probability_array)), log_path)
        elif gpt_prompt_mode == 'multi_class':
            # Each test_sample_prompt is a string
            assert type(test_sample_prompt) == list
            message = gpt_utils.build_messages(
                    strings=test_sample_prompt,
                    roles=test_role_list,
                    gpt_model=gpt_model)
            # message = gpt_utils.build_messages(strings=[test_sample_prompt])

            if debug:
                prediction = 'N/A'
            else:
                try:
                    response = gpt_utils.submit_request_multi_tries(
                        n_attempts=n_attempts,
                        sleep_buffer=sleep_buffer,
                        messages=message,
                        model=gpt_model,
                        log_path=log_path
                    )
                except Exception as e:
                    informal_log('{} See log for details.'.format(e), log_path)
                    return

                time.sleep(sleep_buffer)
                prediction = gpt_utils.get_response_strings(
                    response,
                    gpt_model=gpt_model)[0]

            if not debug:
                if gpt_response_type == 'prediction':
                    outputs_dictionary[test_description] = {
                        'idx': sample_idx,
                        'label': test_label,
                        'prediction': prediction
                    }
                elif gpt_response_type == 'probability_array':
                    outputs_dictionary[test_description] = {
                        'idx': sample_idx,
                        'label': test_label,
                        'logits': prediction
                    }
        else:
            raise ValueError("Prompt mode {} not supported.".format(gpt_prompt_mode))


        if trial_idx % save_frequency == 0:
            write_pickle(outputs_dictionary, outputs_save_path)

    # When finished, save again
    write_pickle(outputs_dictionary, outputs_save_path)
    informal_log("Completed GPT prompting for {} test samples. Saved outputs to {}".format(n_test, outputs_save_path))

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
    shuffle_mode = 'random'
    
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
            shuffle_mode=shuffle_mode,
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