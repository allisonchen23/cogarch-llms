from functools import partial
import os, sys
import pandas as pd
import re

sys.path.insert(0, 'src')
from utils.data_utils import get_class_names
from utils.utils import ensure_dir, read_file, write_file


def concatenate_strings(str_list):
    '''
    Given a list of strings, concatenate them into one string
    '''
    master_string = ""
    for string in str_list:
        # Remove any whitespace and extra quotes
        string = string.strip().strip("\"")
        # If last character is letter or number, add period
        if string[-1].isalpha() or string[-1].isnumeric():
            string += "."
        string += " "
        # Append to master string
        master_string += string

    # Remove trailing whitespace
    master_string = master_string.strip()
    master_string = "\"" + master_string + "\""
    return master_string

def clean_csv(csv_path,
              read_class_name_column,
              write_class_name_column='class_name',
              class_name_extraction_fn=None,
              combine_stimuli=True,
              stimulus_column_name=None,
              csv_save_path=None,
              overwrite=False):
    '''
    Clean the CSV by
    * adding proper 'class_name' column (depending on class name extraction fn)
    * create a `classes.txt` file to list the class names (alphabetically)

    Arg(s):
        csv_path : str
            path to raw CSV file
        read_class_name_column : str
            column name to extract class name from
        write_class_name_column : str
            header for column of new class name. Default: 'class_name'
        class_name_extraction_fn : method or None
            function to extract class name, if None, use raw string in read_class_name_column
        combine_stimuli : bool
            whether to treat each stimuli as one data point and aggregate descriptions
        csv_save_path : str or None
            path to save cleaned CSV to
        overwrite : bool
            whether to overwrite existing CSV or not (if csv_save_path is not None)
    '''
    # If file exists and not overwriting, return file
    if csv_save_path is not None:
        ensure_dir(os.path.dirname(csv_save_path))
        if os.path.exists(csv_save_path) and not overwrite:
            print("Reading file from {}".format(csv_save_path))
            return read_file(csv_save_path)

    # Load csv
    df = read_file(csv_path)

    # Combine stimuli
    if combine_stimuli:
        assert stimulus_column_name is not None
        unique_stimuli = sorted(df[stimulus_column_name].unique())
        keep_columns = ['stimulus_file', 'stimulus_id', 'stimulus_url', 'stimulus_dataset']
        temp_df = []
        for unique_stimulus in unique_stimuli:
            rows = df[df[stimulus_column_name] == unique_stimulus]
            descriptions = rows['description'].to_list()
            master_description = concatenate_strings(descriptions)
            row = {}
            for keep_column in keep_columns:
                unique_vals = rows[keep_column].unique()
                assert len(unique_vals) == 1
                row[keep_column] = unique_vals[0]
            row['description'] = master_description
            temp_df.append(row)
        df = pd.DataFrame(temp_df)

    # Make all descriptions lower case
    df['description'] = df['description'].apply(lambda x : x.lower())
    # Get list of cleaned class names
    class_names = get_class_names(
        df=df,
        column_name=read_class_name_column,
        extraction_fn=class_name_extraction_fn)
    assert len(class_names) == len(df)

    # Add class names as column
    df[write_class_name_column] = class_names

    # Save (opt) and return
    if csv_save_path is not None:
        df.to_csv(csv_save_path, index=False)
        print("Writing file to {}".format(csv_save_path))

        # Also save list of class names in alphabetical order
        unique_class_names = sorted(list(set(class_names)))
        class_names_save_path = os.path.join(os.path.dirname(csv_save_path), 'classes.txt')
        write_file(unique_class_names, class_names_save_path)

    return df


if __name__ == "__main__":
    csv_path = 'data/neurips_caption_datasets/various_captions_imcapvarv2.csv'
    class_mode = 'categories'
    assert class_mode in ['categories', 'classes']
    if class_mode == 'categories':
        name_dictionary = {
            'artificialobject': 'object',
            'naturalobject': 'object',
            'animalbody': 'animal',
            'humanface': 'human',
            'humanbody': 'human',
            'animalface': 'animal',
        }
    elif class_mode == 'classes':
        name_dictionary = {
            'artificialobject': 'artificial object',
            'animalbody': 'animal body',
            'naturalobject': 'natural object',
            'humanface': 'human face',
            'humanbody': 'human body',
            'animalface': 'animal face',
        }
    combine_stimuli = True
    stimulus_column_name = 'stimulus_id'

    category = os.path.basename(csv_path).split('_')[0]
    csv_save_file = '{}_{}_{}_clean.csv'.format(
        os.path.basename(csv_path).split('.')[0],
        class_mode,
        'combined' if combine_stimuli else 'separate'
        )
    csv_save_path = os.path.join(
        'data', 'data_splits',
        category,
        'combined' if combine_stimuli else 'separate',
        class_mode, csv_save_file)
    write_class_name_column = 'class_name'


    if category == 'various':
        read_class_name_column = 'stimulus_file'
        def class_name_extraction_fn(name_dictionary, s):
            s = re.split(r'\d+', s)[0]
            if s in name_dictionary:
                return name_dictionary[s]
            else:
                return s
        class_name_extraction_fn = partial(class_name_extraction_fn, name_dictionary)

    clean_csv(
        csv_path=csv_path,
        read_class_name_column=read_class_name_column,
        write_class_name_column=write_class_name_column,
        class_name_extraction_fn=class_name_extraction_fn,
        combine_stimuli=combine_stimuli,
        stimulus_column_name=stimulus_column_name,
        csv_save_path=csv_save_path,
        overwrite=False)
