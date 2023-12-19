# import argparse
from datetime import datetime
from functools import partial
import math
import numpy as np
import os
import pandas as pd
# import pickle
# import re
import string
import sys
import time
from tqdm import tqdm
from textblob import Word
# import wandb

sys.path.insert(0, 'src')
from utils.utils import ensure_dir, list_to_dict, read_file, read_lists, informal_log, read_pickle, write_file
from utils import gpt_utils
from utils.data_utils import get_class_names, remove_tags

# Constants
FAKE_CLASS_GPT_PATH = os.path.join('data', 'fake_words_gpt.txt')
FAKE_CLASS_CUSTOM_PATH = os.path.join('data', 'fake_words_custom.txt')
TOKEN_LIMITS = {
    'gpt-4': 20000,
    'gpt-4-32k': 60000,
    'gpt-35-allison': 49000,
    'gpt-35-16k-allison': 240000
}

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

    # Special case to build up categories split from classes split
    if 'categories' in csv_path and 'various' in csv_path:
        # ensure_dir(dst_dir)
        src_dir = 'data/data_splits/various/combined/classes/50_10_40'
        if not os.path.exists(src_dir):
            raise ValueError("Run get_data_splits() on {} first".format(os.path.dirname(src_dir)))

        filenames = ['train_split.csv', 'val_split.csv', 'test_split.csv']
        dfs = []
        for filename in filenames:
            src_path = os.path.join(src_dir, filename)
            if os.path.isdir(src_path):
                continue
            df = read_file(src_path)
            # df = df.replace({'class_name': class_mappings})
            dfs.append(df)
        return dfs  # train, val, test
    # Assert has valid values for train/val/splits
    assert len(split_percents) == 3
    assert np.sum(split_percents) == 1.0
    df = pd.read_csv(csv_path)
    _, unique_class_names = get_class_names(
        df=df,
        column_name=class_name_column,
        extraction_fn=class_name_extraction_fn,
        return_unique=True)

    # unique_class_names = sorted(list(set(class_names)))
    # df[class_name_column] = class_names

    # Empty lists to hold the rows for dataframe
    train_dfs = []
    val_dfs = []
    test_dfs = []

    # Iterate through classes and extract same % of samples from each class
    for class_name in unique_class_names:
        class_df = df[df[class_name_column] == class_name]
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
    if 'master_index' in df.columns:
        assert len(set(train_df['master_index']).intersection(set(val_df['master_index']))) == 0
        assert len(set(train_df['master_index']).intersection(set(test_df['master_index']))) == 0
        assert len(set(val_df['master_index']).intersection(set(test_df['master_index']))) == 0

    return train_df, val_df, test_df, unique_class_names

def get_data_split_dir(csv_path, dataset_id):
    '''
    Given path to original CSV, return path to directory where CSVs per split are found

    '''
    if 'data_splits' in csv_path:
        restore_dir = os.path.dirname(csv_path)
    elif 'data/' in csv_path: # if in 'data' directory, copy subdirectory
        relative_path = csv_path.split('data/', maxsplit=1)[1]
        restore_dir = os.path.join('data', 'data_splits', relative_path.split('.')[0])
    else:
        restore_dir = os.path.join('data', 'data_splits', dataset_id)
    return restore_dir

def get_data_split(csv_path,
                   split_percents,
                   class_name_column,
                   dataset_id=None,
                   class_name_extraction_fn=None,
                   seed=0,
                   overwrite=False):
    '''
    Return the stored data split if it exists, otherwise make and save the data

    Arg(s):
        csv_path : str
            path to full CSVs
    '''
    restore_dir = get_data_split_dir(
        csv_path=csv_path,
        dataset_id=dataset_id
    )
    ensure_dir(restore_dir)

    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    
    train_save_path = os.path.join(restore_dir, split_str, 'train_split.csv')
    val_save_path = os.path.join(restore_dir, split_str, 'val_split.csv')
    test_save_path = os.path.join(restore_dir, split_str, 'test_split.csv')
    # classes_save_path = os.path.join(restore_dir, 'classes_{}.txt'.format(class_name_column))

    if not overwrite and os.path.exists(train_save_path) and \
        os.path.exists(val_save_path) and \
        os.path.exists(test_save_path): # and \
        # os.path.exists(classes_save_path):

        train_df = pd.read_csv(train_save_path)
        val_df = pd.read_csv(val_save_path)
        test_df = pd.read_csv(test_save_path)
        # unique_class_names = read_file(classes_save_path)

        print("Restored CSVs for train/val/test from {}".format(os.path.dirname(train_save_path)))
        _, unique_class_names = get_class_names(
            df=train_df,
            column_name=class_name_column,
            extraction_fn=class_name_extraction_fn
        )
    else:
        ensure_dir(os.path.join(restore_dir, split_str))

        train_df, val_df, test_df, unique_class_names = split_csvs(
            csv_path=csv_path,
            split_percents=split_percents,
            class_name_column=class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            seed=seed)

        # Save CSVs
        write_file(train_df, train_save_path, overwrite=True)
        write_file(val_df, val_save_path, overwrite=True)
        write_file(test_df, test_save_path, overwrite=True)
        # write_file(unique_class_names, classes_save_path, overwrite=True)
        print("Saved CSVs for train/val/test to {}".format(os.path.dirname(train_save_path)))

    return train_df, val_df, test_df, unique_class_names

'''
Helpers for k-shot sampling
'''
def get_k_samples(df,
                  k,
                  class_name_column,
                  class_subset=None,
                  seed=None):
    '''
    Given path to training CSV and a value of k, return descriptions and labels for sampled data.

    Arg(s):
        df : pd.DataFrame
        k : int
            Number of samples/class to learn from
        class_name_column : str
            name of column that stores the class name
        class_subset : list[str] or None
            if None, return k samples per class.
            Otherwise return k samples per class in class_subset

    Returns:
        pd.DataFrame : training samples
    '''
    
    assert type(k) == int

    # Zero shot case
    if k == 0:
        return pd.DataFrame(columns=df.columns)  # return empty dataframe with same columns as df

    samples = []
    if class_subset is not None:
        unique_class_names = class_subset
    else:
        unique_class_names = sorted(list(set(df[class_name_column].to_list())))

    for class_name in unique_class_names:
        class_df = df[df[class_name_column] == class_name]
        class_samples = class_df.sample(n=k, random_state=seed)
        samples.append(class_samples)
    samples = pd.concat(samples)
    return samples
    # df = df[df[class_name_column] == class_name]
    # samples = df.sample(n=k, random_state=seed)
    # return samples

    # else:
        
    #     # unique_class_names = sorted(list(set(df[class_name_column].to_list())))
    #     for class_name in unique_class_names:
    #         class_df = df[df[class_name_column] == class_name]

    #         class_samples = class_df.sample(n=k, random_state=seed)
    #         samples.append(class_samples)
    #     samples = pd.concat(samples)

    #     return samples

def mask_label_in_description(sample_df,
                              class_name_column,
                              text_column='description',
                              mask_string='[OMIT]'):
    '''
    Given a dataframe, replace all instances of the class label in the descriptions with the mask_string variable

    Arg(s):
        sample_df : pd.DataFrame
        class_name_column : str
            name of column containing class names
        text_column : str
            name of column containing description
        mask_string : str
            replacement string

    '''
    ignores = ['and', 'of', 'or']
    def _get_contaminated_idxs(words, sample):
        '''
        Given words to check in sample, return idxs of words in sample that appear in words

        Arg(s):
            words : list[str]
                list of words to check in sample
            sample : list[str]
                sample string to check for words
        '''

        contaminated_idxs = []
        for idx, sample_word in enumerate(sample):
            for contaminator in words:
                # Ignore conjunctions, prepositions, etc
                if contaminator in ignores:
                    continue
                # If word is contaminated, add index
                if contaminator in sample_word:
                    contaminated_idxs.append(idx)
                    break
        return contaminated_idxs

    def get_word_variety(word):
        '''
        Given a word (label) return variety including plurals, separate by underscores, plurals of each part
        
        Arg(s):
            word : str
    
        Returns:
            list[str]
        '''

        # Get variants, plurals, roots of label
        word = Word(word)
        # Turn label into list[str]
        words = [word]

        # Add the lemmatized root
        words.append(word.lemmatize())
        # Add plural form
        words.append(word.pluralize())

        # If label has multiple words, separate them out
        if '_' in word:
            separated = word.split('_')
            for w in separated:
                w = Word(w)
                words.append(w.lemmatize())
                words.append(w.pluralize())
                # If word ends in '-ed' (e.g. winged), add the root
                if w[-2:] == 'ed':
                    root = Word(w[:-2])
                    words.append(root.lemmatize())
                    words.append(root.pluralize())
        
        return words
    
    def mark_contaminated_tag(words, tag):
        '''
        Given a label and tag, obtain indices of tag that are contaminated by the label

        Arg(s):
            words : list[str]
                result of getting label varieties from get_word_variety()
            tag : str
                one of the tags, delimeted by ' '

        Returns:
            list[int], list[str]
                contaminated idxs
                list of words in tag
        '''
        # Process tag to replace underscores with spaces
        # tag = tag.replace('_', ' ')
        tag = tag.split(' ')  # split tags by spaces

        contaminated_idxs = _get_contaminated_idxs(
            words=words,
            sample=tag
        )

        return contaminated_idxs, tag

    def _replace_or_drop_word(word, description, mode='replace'):
        '''

        Arg(s):
            word : str ('_' delimeted)
            description : str full description or list of tags
        '''
        assert mode in ['replace', 'drop'], "mode must be 'replace', or 'drop'"
        comma_separated_description = description.split(', ')
        processed_descriptions = []
        words = get_word_variety(word)

        # for each segment (or tag)
        for description_part in comma_separated_description:
            # Mark word(s) in tag that are contaminated in this tag (tag might have multiple words, space delimeted)
            contaminated_idxs, desc_list = mark_contaminated_tag(
                words=words,
                tag=description_part)
            contaminated_idxs = set(contaminated_idxs)
            clean_list = []
            # For word in tag that are contaminated, replace with mask string, otherwise keep original word
            for idx, w in enumerate(desc_list):
                if idx in contaminated_idxs:
                    if mode == 'replace':
                        clean_list.append(mask_string)
                    else:
                        continue
                else:
                    clean_list.append(w)

            # Check if we had to replace ALL the elements
            if mode == 'replace':
                clean_list_unique = set(clean_list)
                if len(clean_list_unique) == 1 and clean_list[0] == mask_string:
                    clean_description = ''
                else:
                    clean_description = ' '.join(clean_list)
            elif mode == 'replace':
                if len(clean_list) == 0:
                    clean_description = ''
                else:
                    clean_description = ' '.join(clean_list)
            processed_descriptions.append(clean_description)
        clean_description = ', '.join(processed_descriptions)
        return clean_description
            
        # Replace instances of word with mask
        # description = description.replace(word, mask_string)

        # Potentially word consists of multiple words
        # if '_' in word:
        #     words = word.split('_')
        # else:
        #     words = [word]
        # # Replace instances of words joined by spaces with the mask
        # description = description.replace(' '.join(words), mask_string)
        # # Replace instances of any word from words with mask
        # for word in words:
        #     if word in ignores:
        #         continue
        #     description = description.replace(word, mask_string)
        #     # Rule for dealing with plurals that end in y
        #     if word[-1] == 'y':
        #         plural_word = word[:-1] + 'ies'
        #         description = description.replace(plural_word, mask_string)
        # return description
    
    # def _drop_word(word, description, delim=', '):
    #     comma_separated_description = description.split(delim)
    #     processed_descriptions = []
    #     words = get_word_variety(word)

    #     # for each segment (or tag)
    #     for description_part in comma_separated_description:
    #         # Mark word(s) in tag that are contaminated in this tag (tag might have multiple words, space delimeted)
    #         contaminated_idxs, desc_list = mark_contaminated_tag(
    #             words=words,
    #             tag=description_part)
    #         contaminated_idxs = set(contaminated_idxs)
    #         clean_list = []
    #         # For word in tag that are contaminated, replace with mask string, otherwise keep original word
    #         for idx, w in enumerate(desc_list):
    #             if idx in contaminated_idxs:
    #                 continue
    #             else:
    #                 clean_list.append(w)
    #         clean_description = ' '.join(clean_list)
    #         processed_descriptions.append(clean_description)
    #     clean_description = ', '.join(processed_descriptions)
    #     return clean_description
        # if '_' in word:
        #     words = [word.replace('_', ' '),] + word.split('_')
        # else: 
        #     words = [word]

        # # Add versions of word that include irregular plurals
        # irregular_plurals = []
        # for word in words:
        #     if word[-1] == 'y':
        #         irregular_plurals.append(word[:-1] + 'ies')
        # words = words + irregular_plurals

        # tags = remove_tags(
        #     tags=tags,
        #     remove_tags=words,
        #     delim=delim,
        #     ignores=ignores,
        #     exact_match=False
        # )
        # return tags
    if mask_string is not None:
        func = partial(_replace_or_drop_word, mode='replace')
    else:
        func = partial(_replace_or_drop_word, mode='drop')
    sample_df[text_column] = sample_df.apply(lambda x: func(x[class_name_column], x[text_column]), axis=1)
    # if mask_string is not None:
    #     sample_df[text_column] = sample_df.apply(lambda x: _replace_word(x[class_name_column], x[text_column]), axis=1)
    # else: # Drop words
    #     sample_df[text_column] = sample_df.apply(lambda x: _drop_word(x[class_name_column], x[text_column]), axis=1)
    
    return sample_df

'''
Functions for converting train and test DataFrames into GPT prompts
'''

def _make_multi_class_train_prompt(train_samples_df, 
                                   label_dictionary,
                                   response_type,
                                   class_name_column,
                                   prompt_none=True,
                                   text_column='description',
                                   do_mask_label_in_description=False):
    '''
    Given a DataFrame of k training samples for each class, craft a training prompt for LLM

    Arg(s):
        train_samples_df : pd.DataFrame
            training samples for each class
        class_name_column : str
            name of column containing class names
        response_type : str
            Either 'prediction' or 'probability array' depending on type of GPT response requested.
        mask_class_mode : list[str]
            If empty, use stored class labels

    Returns:
        prompt : str
            Training prompt utilizing all the samples for in-context prompting
    '''
    n_classes = len(label_dictionary)
    k = len(train_samples_df) / n_classes
    if k == 0:
        instructions = 'You will be shown text descriptions corresponding to images of one of the following {} categories: {}. '.format(
            n_classes, list(label_dictionary.values()))
        instructions += "When given a description, respond with the most probable category label exactly as it appeared in the list above. If you are unsure, output the word 'None'."
        
        strings = [instructions]
        roles = ['system']
    
    elif k > 0:
        # Assert same number of samples per class
        for class_name in label_dictionary.keys():
            n_rows = len(train_samples_df[train_samples_df[class_name_column] == class_name])
            if n_rows != k:
                raise AssertionError("Class {} has {} rows. Expected {}".format(class_name, n_rows, k))

        strings = []
        roles = []
        # Build instructions
        
        instructions = 'You will be shown text descriptions and correct class labels corresponding to images in one of the following {} categories: {}. '.format(
            n_classes, list(label_dictionary.values())) # + ['None'])
        
        if do_mask_label_in_description:
            instructions += "Instances of the true class name in the description will be replaced with the word '[OMIT]'. "
        if response_type == 'prediction':
            instructions += 'When presented with a new image description, predict the most probable category label exactly as it appeared in the list above. '
            if prompt_none:
                instructions += "If you are unsure, output the word 'None'."
        elif response_type == 'probability_array':
            raise ValueError("Response type {} no longer supported".format(response_type))
        # Append instructions
        strings.append(instructions)
        roles.append('system')

        # Add training samples (in order that they are in train_samples_df). If shuffling desired, done outside this function
        for _, row in train_samples_df.iterrows():
            description = 'Description: {}'.format(row[text_column])
            class_name = row[class_name_column]
            strings.append(description)
            roles.append('user')
            # Add the (masked) class label
            strings.append(label_dictionary[class_name])
            roles.append('assistant')

    return strings, roles

def _make_multi_class_prompt(train_samples_df,
                             test_samples_df,
                             label_dictionary,
                             class_name_column,
                             response_type='prediction',
                             text_column='description',
                             prompt_none=True,
                             do_mask_label_in_description=False):
    '''
    Given training and test samples, return list of strings for prompts for each test sample

    Arg(s):
        train_samples_df : pd.DataFrame
            DataFrame with all the samples used for training
        test_samples_df : pd.DataFrame
            DataFrame with test samples to evaluate LLM on
        class_name_column : str
            name of column with class names
        response_type : str
            choose from 'prediction' or 'probability_array'
        mask_class_mode : list[str]
            If empty, use stored class labels

    Returns:
        test_prompts, test_roless : list[list[str]], list[list[str]]
            Outer lists correspond with each test sample, inner lists correspond with prompts for each test sample
    '''
    train_strings, train_roles = _make_multi_class_train_prompt(
        train_samples_df, 
        label_dictionary=label_dictionary,
        response_type=response_type,
        class_name_column=class_name_column,
        text_column=text_column,
        prompt_none=prompt_none,
        do_mask_label_in_description=do_mask_label_in_description)
    
    test_role = 'user'

    test_prompts = []
    test_roless = []
    for test_idx, test_sample in test_samples_df.iterrows():
        test_prompt = train_strings + ['Description: {}'.format(test_sample[text_column])]
        test_roles = train_roles + [test_role]
        test_prompts.append(test_prompt)
        test_roless.append(test_roles)

    return test_prompts, test_roless

def make_gpt_prompts(train_samples_df,
                     test_samples_df,
                     label_dictionary,
                     prompt_mode,
                     class_name_column,
                     response_type='prediction',
                     text_column='description',
                     prompt_none=True):
    '''
    Given all the train and test samples, return array of prompts or single prompt for each test sample.

    If prompt_mode == 'single_class', return array of prompts for each test sample, each corresponding with training samples for a single class
    If prompt_mode == 'multi_class', return 1 prompt for each test sample, training samples are across all classes

    Arg(s):
        train_samples_df : pd.DataFrame
        test_samples_df : pd.DataFrame
        class_name_column : str
            name of column with class names
        prompt_mode : str
        response_type : str
            Denotes if asking GPT for predicted class or a probability array. Only applicable for multi_class prompt_mode

    Returns:
        list :
            same length as test_samples_df
    '''
    assert prompt_mode in ['single_class', 'multi_class']

    if prompt_mode == 'single_class':
        # prompts = _make_single_class_prompt(train_samples_df, test_samples_df)
        # return prompts
        raise ValueError('single_class prompts no longer supported')
    elif prompt_mode == 'multi_class':
        test_prompts, test_roles = _make_multi_class_prompt(
            train_samples_df,
            test_samples_df,
            label_dictionary=label_dictionary,
            class_name_column=class_name_column,
            response_type=response_type,
            text_column=text_column,
            prompt_none=prompt_none)
        return test_prompts, test_roles
    else:
        raise ValueError("Prompt mode {} not yet supported".format(prompt_mode))

def _get_labels(unique_class_names,
                mask_class_mode,
                mask_class_seed=0):
    '''
    Given unique class names and masking strategy, return a list of labels corresponding to each label in unique_class_names

    Arg(s):

    Returns:
        list[str] of same length as unique_class_names
    '''
    if len(mask_class_mode) == 0:
        return unique_class_names

    n_classes = len(unique_class_names)
    if len(mask_class_mode) == 1:
        if mask_class_mode[0] == 'numeric':
            return [str(i) for i in range(n_classes)]
        elif mask_class_mode[0] == 'alpha_lower':
            return list(string.ascii_lowercase)[:n_classes]
        elif mask_class_mode[0] == 'alpha_upper':
            return list(string.ascii_uppercase)[:n_classes]
        elif 'fake' in mask_class_mode[0]:
            if mask_class_mode[0] == 'fake_gpt':
                class_list = read_file(FAKE_CLASS_GPT_PATH)
            elif mask_class_mode[0] == 'fake_custom':
                class_list = read_file(FAKE_CLASS_CUSTOM_PATH)
            else:
                raise ValueError("Unsupported masking mode '{}'".format(mask_class_mode[0]))
            
            assert len(class_list) >= n_classes, "Have {} classes, but fake class list only contains {} names".format(
                n_classes, len(class_list)
            )
            rng = np.random.RandomState(mask_class_seed)
            return rng.choice(class_list, size=n_classes, replace=False)
        else:
            raise ValueError("Unsupported masking mode '{}'".format(mask_class_mode[0]))
    else:
        assert len(mask_class_mode) == n_classes, "Received invalid number of custom labels {}. Expected {} labels".format(mask_class_mode, n_classes)
        assert len(set(mask_class_mode)) == len(mask_class_mode), "Received duplicates in new classes: {}".format(mask_class_mode)
        return mask_class_mode
        
def shuffle_tags_fn(df,
                 delim=', ',
                 text_column='description',
                 seed=None):
    '''
    Return df with tags shuffled
    '''
    def _shuffle(tag_str):
        tags = np.array(tag_str.split(delim))
        rng = np.random.RandomState(seed)
        rng.shuffle(tags)
        return delim.join(tags)
    df[text_column] = df[text_column].map(_shuffle)
    return df
        
def calculate_sleep_buffer(sample_prompts,
                           model,
                           max_tokens_per_min):
    '''
    Given sample prompts and the maximum tokens per limit, calculate approximate minimum sleep buffer

    Arg(s):
        sample_prompts : dict[str : list[str]]
            key prompts using 'prompts'
        model : str
            name of model
        max_tokens_per_min : int
            model limit of tokens per minute
    
    Returns:
        float : approximated sleep buffer
    '''

    n_tokens_per_prompt = []
    for prompt in sample_prompts:
        n_tokens = gpt_utils.count_messages_tokens(
            contents=prompt,
            model='gpt-35-turbo-' if 'gpt-35' in model else model
        )
        n_tokens_per_prompt.append(n_tokens)
    mean_tokens_per_prompt = np.max(n_tokens_per_prompt) * 2.25 # multiply by 1.75 for buffer

    sleep_buffer = max(0.1, mean_tokens_per_prompt / max_tokens_per_min) # Minimum sleep buffer of 0.1 seconds
    return sleep_buffer

def k_shot_gpt_prompting(csv_path,
                         split_percents,
                         class_name_column,
                         class_name_extraction_fn,
                         class_subset,
                         text_column,
                         k,
                         random_sample_k_mode,
                         random_sample_k_seed,
                         azure,
                         dataset_id,
                         gpt_prompt_mode,
                         gpt_response_type,
                         prompt_none,
                         do_mask_label_in_description,
                         mask_string,
                         mask_class_mode,
                         mask_class_seed,
                         shuffle_tags_mode,
                         shuffle_train_mode,
                         shuffle_test_mode,
                         # GPT parameters
                         gpt_model,
                         sleep_buffer,
                         temperature,
                         log_frequency,
                         save_frequency,
                         n_test=None,
                         seed=0,
                         n_attempts=3,
                         experiment_id='',
                         overwrite=False,
                         debug=False,
                         no_gpt=False):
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
        random_sample_k : bool
            whether to randomly sample the k-shot examples (use seed or not)
        azure : bool
            whether to use Azure authentication or not
        mask_label_in_description : bool
            if True, mask all instances of the label in each description for k-shot training and testing
        mask_class_mode : list[str]
            If empty, use stored class labels
        shuffle_train : bool
            whether to shuffle training prompts or not
        shuffle_test_mode : str or None
            how to shuffle test data ['random', 'seed', None]
        gpt_prompt_mode : str
            Choose from 'single_class' or 'multi_class' referring to how many classes consist appear in train part of prompt
        # description_mode : str
        #     'combined' or 'separate'. Whether the descriptions are single captions or combined for a single stimulus
        gpt_response_type : str
            Type of response to get if multi_class gpt_prompt_mode. Choose from 'prediction' and 'probability_array'
        gpt_model : str
            model type
        sleep_buffer : int
            number of second between each GPT request (to avoid rate limit errors)
        temperature : float
            temperature for GPT
        log_frequency : int
            Number of test samples to print progress for
        save_frequency : int
            number of test samples before saving outputs
        n_test : int or None
            number of test samples to run. If None, do all
        debug : bool
            if True, do not send requests to OpenAI API, return 0.0

    '''
    func_params = locals().copy()

    # split_str = ''
    # for percent in split_percents:
    #     split_str +='{}_'.format(int(percent * 100))
    # split_str = split_str[:-1]

    # Obtain data splits
    train_df, val_df, test_df, unique_class_names = get_data_split(
        csv_path=csv_path,
        dataset_id=dataset_id,
        split_percents=split_percents,
        class_name_column=class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        seed=seed,
        overwrite=False)

    # Assert class_subset in unique_class_names
    if class_subset is not None:
        set_class_subset = set(class_subset)
        assert set_class_subset.intersection(set(unique_class_names)) == set_class_subset
    
    # Get list of bad test and train idxs (e.g. GPT rejects description, masking at some level results in no tags left)
    data_split_dir = get_data_split_dir(
        csv_path=csv_path,
        dataset_id=dataset_id
    )
    omit_test_idxs_path = os.path.join(data_split_dir, 'omit_test_idxs.txt')
    if os.path.exists(omit_test_idxs_path):
        omit_test_idxs = read_file(omit_test_idxs_path)
        # Convert values from str -> int and make into a set
        omit_test_idxs = set([int(i) for i in omit_test_idxs]) 
    else:
        omit_test_idxs = set()

    omit_train_idxs_path = os.path.join(data_split_dir, 'omit_train_idxs.txt')
    if os.path.exists(omit_train_idxs_path):
        omit_train_idxs = read_file(omit_train_idxs_path)
        omit_train_idxs = set([int(i) for i in omit_train_idxs])
    else:    
        omit_train_idxs = set()

    # Make dictionary of unique classes to index
    # class_idx_dict = list_to_dict(unique_class_names)
    n_classes = len(unique_class_names)
    

    # Make save directory
    # String for masking labels
    if len(mask_class_mode) == 0:
        mask_str = 'mask_none'
    elif len(mask_class_mode) == 1:
        mask_str = 'mask_{}'.format(mask_class_mode[0])
        if 'fake' in mask_class_mode[0]:
            mask_str += '_{}'.format(mask_class_seed)
    else:
        mask_str = 'mask_custom'
    
    if do_mask_label_in_description:
        mask_str += '-label_{}'.format(mask_string)

    # String for train/val/test splits
    split_str = ''
    for percent in split_percents:
        split_str +='{}_'.format(int(percent * 100))
    split_str = split_str[:-1]

    save_dir = os.path.join(
        'saved',
        '{}_shot'.format(k),
        'use_system',
        experiment_id,  # user defined additional strings
        dataset_id,  # name of CSV file
        '{}_column'.format(text_column),
        '{}_classes'.format(n_classes),
        'class_col_{}'.format(class_name_column),
        'subset_{}'.format('-'.join(class_subset) if class_subset is not None else 'all'),
        'prompt_none' if prompt_none else 'no_none',
        mask_str,  # mask_none, mask_numeric, mask_upper, mask_lower, mask_custom
        gpt_model, # gpt-35-allison, gpt-35-instruct-allison, gpt-4
        'sample_k_{}'.format('{}_{}'.format(random_sample_k_mode, random_sample_k_seed) if random_sample_k_mode == 'seed' else random_sample_k_mode),
        # gpt_prompt_mode,  # single_class, multi_class
        # description_mode,  # 'combined', 'separate'
        # gpt_response_type,  # prediction, probability_array
        split_str,  # train_val_test
        )  
    if debug:
        save_dir = os.path.join('debug', save_dir)
    
    # Check if post-processing has already been done
    if os.path.exists(os.path.join(save_dir, 'metrics.json')):
        raise ValueError("Looks like directory {} has already been post-processed. If you wish to overwrite results, remove file 'metrics.json'. Otherwise provide new save directory.".format(
            save_dir
        ))
    # Create save directory and log file
    ensure_dir(save_dir)
    log_dir = os.path.join(save_dir, 'logs')
    ensure_dir(log_dir)

    # Save function parameters
    params_save_path = os.path.join(log_dir, 'parameters.json')
    write_file(func_params, params_save_path)
    if debug:
        log_path = os.path.join(log_dir, '{}_debug.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    else:
        log_path = os.path.join(log_dir, '{}.txt'.format(datetime.now().strftime('%m%d%Y_%H%M%S')))
    informal_log("Created save directory at {}".format(save_dir), log_path)
    informal_log("Data CSV path: {}".format(csv_path))

    # Save unique classes in save_dir
    unique_classes_save_path = os.path.join(save_dir, 'classes.txt')
    if class_subset is not None:
        write_file(class_subset, unique_classes_save_path, overwrite=True)    
    else:
        write_file(unique_class_names, unique_classes_save_path, overwrite=True)
    

    # If desired, mask the class name from the training data and the test data
    if do_mask_label_in_description:
        if k > 0:
            # Mask descriptions
            train_df = mask_label_in_description(
                sample_df=train_df,
                class_name_column=class_name_column,
                text_column=text_column,
                mask_string=mask_string
            )
            # Get rows where description is now empty and add indices to omit_train_idxs
            empty_text_idxs = train_df[train_df[text_column] == '']['index'].to_list()
            empty_text_idxs = set(empty_text_idxs)
            omit_train_idxs = omit_train_idxs.union(empty_text_idxs)

        # Drop rows that are in omit_train_idxs
        train_df = train_df[~train_df['index'].isin(list(omit_train_idxs))]

        test_df = mask_label_in_description(
            sample_df=test_df,
            class_name_column=class_name_column,
            text_column=text_column,
            mask_string=mask_string,
        )

    # Obtain k-samples per class from training
    if random_sample_k_mode == 'seed':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            class_name_column=class_name_column,
            seed=random_sample_k_seed,
            class_subset=class_subset)
    elif random_sample_k_mode == 'random':
        k_shot_train_df = get_k_samples(
            df=train_df,
            k=k,
            class_name_column=class_name_column,
            seed=None,
            class_subset=class_subset)
    else:
        raise ValueError("Unsupported value '{}' for random_sample_k_mode. Expected 'seed' or 'random'".forma(
            random_sample_k_mode
        ))
    
    # Make dictionary for original class names -> masked class names
    masked_labels = _get_labels(
        unique_class_names=unique_class_names if class_subset is None else class_subset,
        mask_class_mode=mask_class_mode,
        mask_class_seed=mask_class_seed)
    label_dictionary = {}
    reverse_label_dictionary = {}
    if class_subset is None:
        for class_name, masked_label in zip(unique_class_names, masked_labels):
            label_dictionary[class_name] = masked_label
            reverse_label_dictionary[masked_label] = class_name
    else:
        for class_name, masked_label in zip(class_subset, masked_labels):
            label_dictionary[class_name] = masked_label
            reverse_label_dictionary[masked_label] = class_name

    # Save dictionary from masked_label -> original class name
    label_dictionary_save_path = os.path.join(save_dir, 'label_dictionary.json')
    write_file(reverse_label_dictionary, label_dictionary_save_path)

    # Shuffle tags
    if shuffle_tags_mode == 'random':
        if k > 0:
            k_shot_train_df = shuffle_tags_fn(
                df=k_shot_train_df,
                text_column=text_column,
                seed=None)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=None)
    elif shuffle_tags_mode == 'seed':
        if k > 0:
            k_shot_train_df = shuffle_tags_fn(
                df=k_shot_train_df,
                text_column=text_column,
                seed=seed)
        test_df = shuffle_tags_fn(
            df=test_df,
            text_column=text_column,
            seed=seed)
    
    # Shuffle order of training samples
    if shuffle_train_mode == 'seed' and k > 0:  # shuffle order of training samples
        k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=seed)
    elif shuffle_train_mode == 'random' and k > 0:
        k_shot_train_df = k_shot_train_df.sample(n=len(k_shot_train_df), replace=False, random_state=None)

    # Save train_df, test_df, and k_shot_train_df
    csv_save_dir = os.path.join(save_dir, 'csvs')
    ensure_dir(csv_save_dir)
    write_file(train_df, os.path.join(csv_save_dir, 'train_split.csv'))
    write_file(test_df, os.path.join(csv_save_dir, 'test_split.csv'))
    write_file(k_shot_train_df, os.path.join(csv_save_dir, '{}_shot_train_df.csv'.format(k)))

    # Make GPT prompts for testing data
    # TODO: verify we want to load if it exists
    test_prompts_save_path = os.path.join(save_dir, 'test_prompts.pickle')
    if os.path.exists(test_prompts_save_path) and not overwrite:
        prompts = read_file(test_prompts_save_path)
        test_prompts = prompts['prompts']
        test_roles = prompts['roles']
        informal_log("Loaded test prompts from {}".format(test_prompts_save_path), log_path)
    else:
        test_prompts, test_roles = make_gpt_prompts(
            train_samples_df=k_shot_train_df,
            test_samples_df=test_df,
            label_dictionary=label_dictionary,
            class_name_column=class_name_column,
            prompt_mode=gpt_prompt_mode,
            response_type=gpt_response_type,
            text_column=text_column,
            prompt_none=prompt_none)
        assert len(test_prompts) == len(test_roles)
        prompts = {
            'prompts': test_prompts,
            'roles': test_roles
        }
        write_file(prompts, test_prompts_save_path, overwrite=True)
        informal_log("Created and saved test prompts to {}".format(test_prompts_save_path), log_path)
        sample_prompt = {
            'prompt': test_prompts[0],
            'roles': test_roles[0]
        }
        sample_test_prompt_path = os.path.join(save_dir, 'sample_test_prompt.json')
        write_file(sample_prompt, sample_test_prompt_path)

    # Load dictionary to keep track of outputs
    outputs_save_path = os.path.join(save_dir, 'gpt_outputs.pickle')
    if os.path.exists(outputs_save_path):
        outputs_dictionary = read_pickle(outputs_save_path)

        n_tested = len(outputs_dictionary)
        informal_log("Loaded {} saved outputs from {}".format(n_tested, outputs_save_path), log_path)
        
        if n_tested >= n_test:
            print("Already have {} outputs, only requested to test {} samples. Aborting".format(n_tested, n_test))
            return outputs_save_path
    else:
        outputs_dictionary = {}
        n_tested = 0

    if n_test is None or n_test > len(test_prompts):
        n_test = len(test_prompts)

    test_idxs = test_df['index'].to_list()

    if shuffle_test_mode == 'seed':
        rng = np.random.RandomState(seed)
        rng.shuffle(test_idxs)
    elif shuffle_test_mode == 'random':  
        np.random.shuffle(test_idxs)

    # If sleep_buffer is None, calculate it automatically based on limits and token lengths of first 5 prompts
    if sleep_buffer is None or sleep_buffer < 0:
        sample_prompts = [test_prompts[i] for i in test_idxs[:5]]
        sleep_buffer = calculate_sleep_buffer(
            sample_prompts=sample_prompts,
            model=gpt_model,
            max_tokens_per_min=TOKEN_LIMITS[gpt_model]
        )
        informal_log("Calculated sleep buffer: {}".format(sleep_buffer), log_path)
    # Authenticate API key
    gpt_utils.authenticate(azure=azure)

    counter = n_tested  # keep track of number of samples tested
    for trial_idx, sample_idx in enumerate(test_idxs):  # stopping condition at bottom of loop
        # Index prompt, test description, and label
        test_sample_prompt = test_prompts[sample_idx]
        test_role_list = test_roles[sample_idx]

        test_description = test_df[text_column].iloc[sample_idx]

        # Make sure test_description is not empty
        if test_description == '':
            omit_test_idxs.add(sample_idx)
        true_test_label = test_df[class_name_column].iloc[sample_idx]
        try:
            masked_test_label = label_dictionary[true_test_label]
        except:
            masked_test_label = None
        
        # Skip if we already have the output saved or it is blacklisted
        if (sample_idx, test_description) in outputs_dictionary:
            informal_log("Sample {} already tested".format(sample_idx), log_path)
            continue
        elif sample_idx in omit_test_idxs:
            informal_log("Sample {} omitted".format(sample_idx))
            continue

        # Update counter
        counter += 1

        
        # Log
        if trial_idx % log_frequency == 0:
            informal_log('Sample {}/{}: Index {} ({} ({})): {}'.format(counter, n_test, sample_idx, true_test_label, masked_test_label, test_description), log_path)
        
        # Check if current test samples if part of class_subset; continue if not
        if class_subset is not None and masked_test_label is None:
            informal_log('\tLabel {} not part of class subset. Skipping'.format(true_test_label), log_path)
            # Stopping condition
            # if counter >= n_test:
            #     break
            # continue
        else: # Valid test example
            if gpt_prompt_mode == 'single_class':
                raise ValueError("{} gpt prompt mode no longer supported".format(gpt_prompt_mode))
            elif gpt_prompt_mode == 'multi_class':
                # Each test_sample_prompt is a string
                assert type(test_sample_prompt) == list
                message = gpt_utils.build_messages(
                        strings=test_sample_prompt,
                        roles=test_role_list,
                        gpt_model=gpt_model)

                if no_gpt:
                    prediction = 'N/A'
                else:
                    try:
                        response = gpt_utils.submit_request_multi_tries(
                            n_attempts=n_attempts,
                            # sleep_buffer=sleep_buffer,
                            messages=message,
                            model=gpt_model,
                            temperature=temperature,
                            retry_timeout=30,
                            log_path=log_path
                        )
                    except Exception as e:
                        # Prompt filtering error
                        if 'filter' in str(e) and 'modify' in str(e):
                            print("Encountered prompt filtering error with test sample {} with prompt '{}'.".format(
                                sample_idx, test_sample_prompt)
                            )
                            counter -=1 # decrement counter 
                            omit_test_idxs.add(sample_idx)  # add to blacklisted test idxs
                            continue
                        # Reaching here means a different type of error
                        informal_log('{} See log for details.'.format(e), log_path)
                        return e

                    time.sleep(sleep_buffer)
                    prediction = gpt_utils.get_response_strings(
                        response,
                        gpt_model=gpt_model)[0]

                if not no_gpt:
                    if gpt_response_type == 'prediction':
                        outputs_dictionary[(sample_idx, test_description)] = {
                            'idx': sample_idx,
                            'label': masked_test_label,
                            'prediction': prediction
                        }
                    elif gpt_response_type == 'probability_array':
                        raise ValueError("gpt_response_type {} no longer supported".format(gpt_response_type))
            else:
                raise ValueError("Prompt mode {} not supported.".format(gpt_prompt_mode))

        # Periodically save outputs and blacklisted test idxs
        if trial_idx % save_frequency == 0:
            write_file(outputs_dictionary, outputs_save_path, overwrite=True)
            write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)

        # Stopping condition
        if counter >= n_test:
            break
    # When finished, save again
    write_file(outputs_dictionary, outputs_save_path, overwrite=True)
    write_file(list(omit_test_idxs), omit_test_idxs_path, overwrite=True)
    informal_log("Completed GPT prompting for {} test samples. Saved outputs to {}".format(n_test, outputs_save_path))

    return outputs_save_path
