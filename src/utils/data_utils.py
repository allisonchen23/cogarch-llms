from functools import partial
import math
import numpy as np
import os, sys
import pandas as pd
from textblob import Word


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

def string_to_list(str,
                   delim=', '):
    '''
    Given a string separated by delim, return list version with all lowercase and bookended whitespaces removed

    Arg(s):
        str : string
        delim: string

    Returns
    '''
    l = str.split(delim)
    l = [s.lower().strip() for s in l]
    return l

def list_to_string(l,
                   delim=', '):
    return delim.join(l)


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
            elif mode == 'drop':
                if len(clean_list) == 0:
                    clean_description = ''
                else:
                    clean_description = ' '.join(clean_list)
            if clean_description != '':
                processed_descriptions.append(clean_description)
        
        # Join tags back together by commas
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
    # sample_df[text_column] = x
    # if mask_string is not None:
    #     sample_df[text_column] = sample_df.apply(lambda x: _replace_word(x[class_name_column], x[text_column]), axis=1)
    # else: # Drop words
    #     sample_df[text_column] = sample_df.apply(lambda x: _drop_word(x[class_name_column], x[text_column]), axis=1)
    
    return sample_df

# def remove_word(word_list,
#                 word,
#                 exact_match=True):
#     '''
#     Remove all instances of word from word_list

#     Arg(s):
#         word_list : list[str]
#         word : str

#     Returns:
#         list[str]
#     '''
#     cleaned_word_list = []
#     for w in word_list:
#         if exact_match and word != w:
#             cleaned_word_list.append(w)
#         elif not exact_match and word not in w:
#             cleaned_word_list.append(w)
#     return cleaned_word_list

# def remove_tags(tags,
#                 remove_tags,
#                 delim=', ',
#                 ignores=['and', 'or', 'of'],
#                 exact_match=True):
#     '''
#     Remove tags from a list

#     Arg(s):
#         tags : str
#             string of tags
#         remove_tags : list[str]
#             list of tags to remove from tags string

#     Returns:
#         str
    
#     '''
#     tag_list = string_to_list(tags, delim=delim)
#     for tag in remove_tags:

#         # Ignore the words that are in ignores
#         if tag in ignores:
#             continue
#         tag_list = remove_word(
#             word_list=tag_list,
#             word=tag,
#             exact_match=exact_match)
#     return list_to_string(tag_list, delim=delim)