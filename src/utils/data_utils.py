from functools import partial
import math
import numpy as np
import os, sys
import pandas as pd
import re
from textblob import Word
import torch


sys.path.insert(0, 'src')
from utils.utils import read_file, write_file, ensure_dir

def get_class_names(df,
                    column_name,
                    extraction_fn=None,
                    return_unique=True):
    # col = df[column_name].to_list()
    if extraction_fn is None:
        class_names = df[column_name]
    else:
        class_names = df[column_name].map(extraction_fn)
    if return_unique:
        return class_names, sorted(list(set(class_names)))
    else:
        return class_names

# def string_to_list(str,
#                    delim=', '):
#     '''
#     Given a string separated by delim, return list version with all lowercase and bookended whitespaces removed

#     Arg(s):
#         str : string
#         delim: string

#     Returns
#     '''
#     l = str.split(delim)
#     l = [s.lower().strip() for s in l]
#     return l

# def list_to_string(l,
#                    delim=', '):
#     return delim.join(l)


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

def _get_contaminated_idxs(words, sample):
    '''
    Given words to check in sample, return idxs of words in sample that appear in words

    Arg(s):
        words : list[str]
            list of words to check in sample
        sample : list[str]
            sample string to check for words
    '''
    ignores = ['and', 'of', 'or']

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
        # Add word with '_' replaced by ' '
        words.append(word.replace('_', ' '))

        # Add individual words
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
    
    # Only save unique words
    words = list(set(words))
    return words

def _check_compounds(words, tag_list):
    '''
    Check if any consecutive two words in the tag list make a word in words. If so, mark those idxs

    Arg(s):
        words : list[str]
            Words to flag/omit
        tag_list : list[str]
            list of tags to check if they are contaminated
    '''
    contaminated_idxs = []

    for idx in range(len(tag_list) - 1):
        compound = tag_list[idx] + tag_list[idx + 1]
        if compound in words:
            contaminated_idxs.append(idx)
            contaminated_idxs.append(idx+1)

    return contaminated_idxs

def mark_contaminated_tag(words, tag):
    '''
    Given a label and tag, obtain indices of tag that are contaminated by the label

    Arg(s):
        words : list[str]
            result of getting label varieties from get_word_variety()
            Words to omit
        tag : str
            one of the tags, delimeted by ' '

    Returns:
        list[int], list[str]
            contaminated idxs
            list of words in tag
    '''
    # Process tag to replace underscores with spaces
    # tag = tag.replace('_', ' ')
    tag = tag.split(' ')  

    contaminated_idxs = _get_contaminated_idxs(
        words=words,
        sample=tag
    )
    contaminated_idxs += _check_compounds(
        words=words,
        tag_list=tag
    )
    return contaminated_idxs, tag

def _replace_or_drop_word(word, description, mask_string, mode='replace'):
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
                # If we are replacing and the previous word was not replaced as well, add the mask string
                if mode == 'replace' and (len(clean_list) == 0 or clean_list[-1] != mask_string):
                    clean_list.append(mask_string)
                else:
                    continue
            else:
                clean_list.append(w)

        # Check if we had to replace ALL the elements. If so, replace with just one mask_string
        if mode == 'replace':
            clean_list_unique = set(clean_list)
            if len(clean_list_unique) == 1 and clean_list[0] == mask_string:
                clean_description = mask_string
            else:
                clean_description = ' '.join(clean_list)
        elif mode == 'drop':
            if len(clean_list) == 0:
                clean_description = ''
            else:
                clean_description = ' '.join(clean_list)
        if clean_description != '':
            processed_descriptions.append(clean_description)
    
    # Check that it is not a list of mask_string's. If it is, replace with empty string
    if mode == 'replace':
        processed_descriptions_unique = set(processed_descriptions)
        if len(processed_descriptions_unique) == 1 and processed_descriptions[0] == mask_string:
            processed_descriptions = []

    # Join tags back together by commas
    clean_description = ', '.join(processed_descriptions)
    return clean_description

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
    
    if mask_string is not None:
        func = partial(_replace_or_drop_word, mode='replace', mask_string=mask_string)
    else:
        func = partial(_replace_or_drop_word, mode='drop', mask_string=mask_string)
    sample_df[text_column] = sample_df.apply(lambda x: func(x[class_name_column], x[text_column]), axis=1)

    return sample_df

def filter_n_tags(df,
                  min_n_tags,
                  subset_n_tags,
                  subset_n_tags_seed,
                  keep_tag_order=True,
                  text_column='tags',
                  delim=', '):
    '''
    Given a DataFrame, only keep rows with min_n_tags tags and if subset_n_tags is not None, select subset_n_tags using seed

    Arg(s):
        df : pd.DataFrame
        min_n_tags : int or None
            only filter by minimum number of tags if min_n_tags is a non-negative int
        subset_n_tags : int or None
        subset_n_tags_seed : int or None
        text_column : str

    Returns: 
        df : pd.DataFrame
    '''

    df['temp'] = df[text_column].apply(lambda x: x.split(delim))
    if min_n_tags is not None and min_n_tags > 0:
        df = df[df['temp'].map(len) >= min_n_tags]

    def select_keep_order(x, rng):
        idxs = [i for i in range(len(x))]
        idxs = rng.choice(idxs, subset_n_tags, replace=False)
        idxs.sort()
        return np.array(x)[idxs]
    
    if subset_n_tags is not None:
        assert subset_n_tags > 0 and subset_n_tags <= min_n_tags
        # assert subset_n_tags_seed is not None
        if subset_n_tags_seed is not None:
            if subset_n_tags_seed < 0:
                rng = np.random.RandomState(None)
            else:
                rng = np.random.RandomState(subset_n_tags_seed)
            if not keep_tag_order:
                df['temp'] = df['temp'].apply(lambda x: rng.choice(x, subset_n_tags, replace=False))
            else:
                df['temp'] = df['temp'].apply(lambda x: select_keep_order(x, rng))
        else:  # If no seed, select first subset_n_tags tags
            df['temp'] = df['temp'].apply(lambda x: x[:subset_n_tags])
        df['tags'] = df['temp'].apply(lambda x: delim.join(x))

    df = df.drop('temp', axis=1)
    return df
    
def get_train_csv_path(gpt_outputs_csv_path):
    '''
    Given the path to outputs CSV, recover path to training sample CSV

    Arg(s):
        gpt_outputs_csv_path : str

    Returns:
        str : path to training sample CSV
    '''
    train_csv_filename = re.compile('\d_shot_train_df.csv')
    train_csv_dir = os.path.join(os.path.dirname(gpt_outputs_csv_path), 'csvs')
    
    found_train_csv_path = False

    # Walk through dir looking for CSV path
    for root, dirs, files in os.walk(train_csv_dir):
        for file in files:
            if train_csv_filename.match(file):
                found_train_csv_path = True
                train_csv_path = os.path.join(train_csv_dir, file)
    if not found_train_csv_path:
        raise ValueError("Could not find training CSV in {}".format(train_csv_dir))

    return train_csv_path

def get_class_name_column(path):
    try:
        class_name_column = re.search(r'category\d+', path).group(0)
        return class_name_column
    except:
        return None


def get_image_path(file_name,
                   data_dir='data/ILSVRC2012/train',
                   ensure_path=True):
    '''
    
    '''
    
    base = file_name.split('.')[0]
    synset = base.split('_')[0]
    path = os.path.join(data_dir, synset, file_name)
    if os.path.exists(path) or not ensure_path:
        return path
    else:
        raise ValueError("Could not find image at {}".format(path))
    
def get_image_paths(file_names,
                    data_dir='data/ILSVRC2012/train',
                    ensure_path=True):
    assert type(file_names) == list
    return [get_image_path(
                f, 
                data_dir=data_dir, 
                ensure_path=ensure_path) 
        for f in file_names]

def save_to_cpu(path, key='DCPMI'):
    if not torch.cuda.is_available():
        raise ValueError("Must run on device with GPU")
    
    data = read_file(path)
    for item in data.values():
        item[key] = item[key].cpu()

    write_file(data, path, overwrite=True)
    return data