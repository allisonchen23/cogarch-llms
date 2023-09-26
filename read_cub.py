import os, sys
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm

sys.path.insert(0, 'src')
from utils.utils import list_to_dict

def read_image_attribute_labels(path):
    '''
    Given path to image_attribute_labels.txt file, read in file as DF, accounting for some rows having extra '0  '
    
    Arg(s): 
        path : str
    '''
    image_attribute_labels_list = []
    with open(path) as f:
        while True:
            line = f.readline().rstrip('\n')
            if line == '':
                break
            line = line.split(' ')

            if len(line) != 5: # image ID 2275 has an extra 0 and space before the 'time' field
                # print(line) 
                del line[-3:-1]
                # print(line)
            image_attribute_labels_list.append(line)

    image_attribute_labels_df = pd.DataFrame(
        image_attribute_labels_list,
        columns=['image_id', 'attribute_id', 'is_present', 'certainty_id', 'time']
    )
    return image_attribute_labels_df

def rewrite_attributes(attributes_path, sep=' '):
    typical_properties = [
        'bill shape',
        'wing color',
        'upperparts color',
        'underparts color',
        'breast pattern',
        'back color',
        'upper tail color',
        'head pattern',
        'breast color',
        'throat color',
        'eye color',
        'bill length',
        'forehead color',
        'under tail color',
        'nape color',
        'belly color',
        'shape',
        'back pattern',
        'tail pattern',
        'belly pattern',
        'primary color',
        'leg color',
        'bill color',
        'crown color',
        'wing pattern'
    ]
    # untypical: tail_shape, wing shape, size
    attributes_df = pd.read_csv(attributes_path, sep=sep, names=['attribute_id', 'attribute_name'])
    rewritten_attributes = []
    for attribute_name in attributes_df['attribute_name']:
        prop, value = attribute_name.split('::')
        # Remove 'has' and replace _ with ' ' 
        prop = prop.split('has_')[1]
        prop = prop.replace('_', ' ')
        value = value.replace('_', ' ')
        
        if prop in typical_properties:
            rewritten_attr = value + " " + prop
        # Handle edge cases
        elif prop == 'tail shape':
            rewritten_attr = value + " shape"
        elif prop == 'wing shape':
            rewritten_attr = value.split('-')[0] + " " + prop
        elif prop == 'size':
            value = value.replace(' - ', '-').replace('in', 'inches')
            size, measurement = value.split(' ', maxsplit=1)
            rewritten_attr = size + " " + prop + " " + measurement
        else:
            raise ValueError("Unsupported property '{}'".format(prop))
        rewritten_attributes.append(rewritten_attr)
    attributes_df['rewritten_attribute_name'] = rewritten_attributes
    return attributes_df

def rewrite_class_names(classes_path, sep=' '):
    classes_df = pd.read_csv(classes_path, sep=sep, names=['class_id', 'class_name'])
    rewritten_classes = []
    for class_name in classes_df['class_name']:
        class_name = class_name.split('.', maxsplit=1)[1]
        class_name = class_name.replace('_', ' ')
        rewritten_classes.append(class_name)
    classes_df['rewritten_class_name'] = rewritten_classes
    return classes_df
    
def read_cub(cub_dictionary_path=None,
             overwrite=False):
    # Define paths to data
    attributes_path = 'data/CUB_200_2011/attributes/attributes.txt'
    classes_path = 'data/CUB_200_2011/classes.txt'
    image_attribute_labels_path = 'data/CUB_200_2011/attributes/image_attribute_labels.txt'
    image_class_labels_path = 'data/CUB_200_2011/image_class_labels.txt'
    images_path = 'data/CUB_200_2011/images.txt'

    if cub_dictionary_path is None:
        cub_dictionary_path = 'data/CUB_200_2011/cub_dictionary.pickle'
        
    # If file exists and not overwrite, read it in
    if os.path.exists(cub_dictionary_path) and not overwrite:
        print("Reading CUB dictionary from {}".format(cub_dictionary_path))
        with open(cub_dictionary_path, 'rb') as f:
            cub_dict = pickle.load(f)
        return cub_dict

    sep = ' '
    
    # attribute_id : attribute_name dictionary
    # attributes_df = pd.read_csv(attributes_path, sep=sep, names=['attribute_id', 'attribute_name'])
    attributes_df = rewrite_attributes(attributes_path, sep=sep)
    idx_attribute_dict = list_to_dict(
        attributes_df['attribute_id'].astype(int).to_list(), 
        attributes_df['rewritten_attribute_name'].to_list())

    # class_id : class_name dictionary
    # classes_df = pd.read_csv(classes_path, sep=sep, names=['class_id', 'class_name'])
    classes_df = rewrite_class_names(classes_path, sep=sep)
    idx_class_dict = list_to_dict(
        classes_df['class_id'].astype(int).to_list(), 
        classes_df['rewritten_class_name'].to_list())

    # image_id : class_id dictionary
    image_class_labels_df = pd.read_csv(image_class_labels_path, sep=sep, names=['image_id', 'class_id'])
    image_id_class_id_dict = list_to_dict(
        image_class_labels_df['image_id'].astype(int).to_list(),
        image_class_labels_df['class_id'].astype(int).to_list()
    )

    # image_id : image_path dictionary
    image_paths_df = pd.read_csv(images_path, sep=sep, names=['image_id', 'image_path'])
    image_id_image_path_dict = list_to_dict(
        image_paths_df['image_id'].astype(int).to_list(),
        image_paths_df['image_path'].to_list())


    image_attribute_labels_df = read_image_attribute_labels(image_attribute_labels_path)

    # Convert columns to numbers
    for column in image_attribute_labels_df.columns:
        image_attribute_labels_df[column] = pd.to_numeric(image_attribute_labels_df[column])

    cub_dict = {}
    print("Creating dictionary for all image attributes and class labels")
    for image_id, attribute_id, is_present in tqdm(zip(image_attribute_labels_df['image_id'], image_attribute_labels_df['attribute_id'], image_attribute_labels_df['is_present']), total=len(image_attribute_labels_df)):
        if not is_present:
            continue
        if image_id not in cub_dict:
            cub_dict[image_id] = {
                'attribute_ids': [attribute_id],
                'class_id': image_id_class_id_dict[image_id],
                'image_path': image_id_image_path_dict[image_id]
            }
        else:
            cub_dict[image_id]['attribute_ids'].append(attribute_id)

    print("Adding human readable information")
    for image_id, data in tqdm(cub_dict.items()):
        attribute_ids = data['attribute_ids']
        class_id = data['class_id']

        attribute_names = [idx_attribute_dict[attribute_id] for attribute_id in attribute_ids]
        class_name = idx_class_dict[class_id]
        cub_dict[image_id].update({
            'attribute_names': attribute_names,
            'class_name': class_name
        })


    if not os.path.exists(cub_dictionary_path) or overwrite:
        print("Saving CUB dictionary to {}".format(cub_dictionary_path))
        with open(cub_dictionary_path, 'wb') as f:
            pickle.dump(cub_dict, f)
    return cub_dict

if __name__ == "__main__":
    cub_dict_path = 'data/cub_dictionary.pickle'
    overwrite = True
    read_cub(
        cub_dictionary_path=cub_dict_path,
        overwrite=overwrite
    )