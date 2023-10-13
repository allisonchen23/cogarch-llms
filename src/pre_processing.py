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

def clean_caption_csv(csv_path,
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


def get_patch(csv_path,
              overwrite=False):
    patch_path = os.path.join(os.path.dirname(csv_path), 'class_name_patch.json')
    if os.path.exists(patch_path) and not overwrite:
        return read_file(patch_path)
    
    df = pd.read_csv(csv_path)
    unique_class_names = df['class_name'].unique()
    patch = {}
    for class_name in unique_class_names:
        patch[class_name] = class_name
        
    write_file(patch, patch_path)
    return patch

def clean_tag_csv(csv_path,
               keep_columns,
               class_name_extraction_fn=None,
            #    patch_path=None,
               save_path=None,
               overwrite=False):
    '''
    Clean tags CSVs and save into data/data_splits/tags/...

    Arg(s):
        csv_path : str
            path to raw CSV
        keep_columns : list[str]
            list of columns to keep from raw CSV
        class_name_extraction_fn : method or None
            How to extract class name from the 'stimulus_file' column
        patch_path : str or None
            if patching class names manually, path to dictionary holding mapping
        save_path : str or None
            path to save cleaned CSV
        overwrite : bool
            whether or not to overwrite file at save_path or to load file

    Returns:
        pd.DataFrame : cleaned CSV, aggregated tags
    '''
    if os.path.exists(save_path) and not overwrite:
        clean_df = read_file(save_path)
        print("Loaded CSV from {}".format(save_path))
        return clean_df
    
    df = read_file(csv_path)
    unique_urls = df['url'].unique()
    print("{} unique stimuli".format(len(unique_urls)))

    # Load class name patch
    # if patch_path is not None and os.path.exists(patch_path):
    #     assert class_name_extraction_fn is not None
    #     class_name_patch = read_file(patch_path)
    # else:
    #     class_name_patch = None
    
    clean_df = []
    if class_name_extraction_fn is not None:
        class_names_dict = {}
    # Iterate through each stimulus
    for url in unique_urls:
        # Isolate rows
        url_df = df[df['url'] == url]
        
        # Get last iteration tags
        max_iter = url_df['iteration'].max()
        url_df = url_df[url_df['iteration'] == max_iter]
        tags = url_df['tag'].to_list()
        tags = ", ".join(tags)
        
        # Build up row again
        row = {}
        for column in keep_columns:
            if not column in url_df.columns:
                continue
            column_value = url_df[column].unique()
            assert len(column_value) == 1
            row[column] = column_value[0]
        
        # Save stimulus file
        if 'stimulus_file' in url_df.columns:
            stimulus_file = url_df['stimulus_file'].unique()[0]
            row['stimulus_file'] = stimulus_file
        else:
            stimulus_file = os.path.basename(url_df['url'].unique()[0])
            row['stimulus_file'] = stimulus_file
            
        # Add class name column
        if class_name_extraction_fn is not None:
            class_name = class_name_extraction_fn(stimulus_file)
            # if class_name_patch is not None:
            #     class_name = class_name_patch[class_name]
            row['class_name'] = class_name
            class_names_dict[class_name] = [class_name]
        # Add tags
        row['tags'] = tags
        
        clean_df.append(row)
    # Convert from list[dict] -> CSV
    clean_df = pd.DataFrame(clean_df)
    
    if save_path is not None:
        ensure_dir(os.path.dirname(save_path))
        print("Saved processed CSV to {}".format(save_path))
        clean_df.to_csv(save_path, index=False)
        if class_name_extraction_fn is not None:
            class_names_save_path = os.path.join(os.path.dirname(save_path), 'class_names.json')
            if not os.path.exists(class_names_save_path):
                write_file(class_names_dict,class_names_save_path)
    return clean_df

if __name__ == "__main__":
    csv_type = 'tag'  # 'tag' or 'caption'
    
    if csv_type == 'caption':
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

        clean_caption_csv(
            csv_path=csv_path,
            read_class_name_column=read_class_name_column,
            write_class_name_column=write_class_name_column,
            class_name_extraction_fn=class_name_extraction_fn,
            combine_stimuli=combine_stimuli,
            stimulus_column_name=stimulus_column_name,
            csv_save_path=csv_save_path,
            overwrite=False)
        
    # Clean Tag CSVs
    elif csv_type == 'tag':
        raw_csv_dir = 'data/tags_dataset/raw_csvs'
        keep_columns = ['dataset', 'url', 'network_id']
        csv_filenames = ['furniture_tags.csv', 'animals_tags.csv', 'vegetables_tags.csv']
        class_names = ['furniture', 'animal', 'vegetable']
        overwrite = True
        # csv_filenames = os.listdir(raw_csv_dir)
                    
        processed_csv_dir = os.path.join('data', 'data_splits', 'tags_categories')
        master_df = []
        for filename, class_name in zip(csv_filenames, class_names):
            if not filename.endswith('.csv') or 'BOLD' in filename:
                continue
            csv_path = os.path.join(raw_csv_dir, filename)
            print("Processing CSV at {}".format(csv_path))
            category = filename.split('_')[0]
            processed_csv_path = os.path.join(processed_csv_dir, filename)

            # Define class name extraction functions
            class_name_extraction_fn = lambda s : class_name
            # if 'vegetable' in filename:
            #     class_name_extraction_fn = lambda s: re.split(r'\d+', s)[0]
            #     patch_path = os.path.join(os.path.dirname(processed_csv_path), 'class_name_patch.json')
            #     if not os.path.exists(patch_path):
            #         patch_path = None
            # elif 'furniture' in filename:
            #     class_name_extraction_fn = lambda s: re.split(r'-\d+', s)[0]
            #     patch_path = os.path.join(os.path.dirname(processed_csv_path), 'class_name_patch.json')
            #     if not os.path.exists(patch_path):
            #         patch_path = None
            # else:
            #     class_name_extraction_fn = None
            #     patch_path = None

            df = clean_tag_csv(
                csv_path=csv_path,
                class_name_extraction_fn=class_name_extraction_fn,
                # patch_path=patch_path,
                keep_columns=keep_columns,
                save_path=processed_csv_path,
                overwrite=overwrite)
            master_df.append(df)
        master_df = pd.concat(master_df)

        master_csv_path = os.path.join(processed_csv_dir, '{}.csv'.format('_'.join(class_names)))
        if overwrite:
            write_file(master_df, master_csv_path)
            
            # if 'vegetable' in filename or 'furniture' in filename:
            #     get_patch(
            #         csv_path=processed_csv_path,
            #         overwrite=False
            #     )
            
            
    else:
        raise ValueError("Unsupported csv_type: {}".format(csv_type))