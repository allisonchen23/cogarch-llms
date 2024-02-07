'''
Functions for creating cache for image base64 encodings
'''
import os, sys
from tqdm import tqdm

sys.path.insert(0, 'src')
from utils import utils
from utils import gpt_utils
from utils import data_utils

def create_cache(dfs,
                 data_dir='data/ILSVRC2012/train',
                 filename_column='filename'):
    '''
    Given list of dataframes, make a cache from filename -> base64 encoding
    '''
    cache = {}
    for df in dfs:
        filenames = list(set(df[filename_column].to_list()))
        image_paths = [data_utils.get_image_path(filename, data_dir=data_dir) for filename in filenames]

        base64_encodings = []
        for path in tqdm(image_paths):
            base64_encodings.append(gpt_utils.encode_image(path))
        # base64_encodings = [gpt_utils.encode_image(path) for path in image_paths]
        cur_cache = dict(zip(filenames, base64_encodings))
        
        assert len(filenames) == len(base64_encodings), "Filenames has length {} and encodings has length {}".format(
            len(filenames), len(base64_encodings)
        )
        cache.update(cur_cache)

    return cache

def create_caches(data_split_dir,
                  data_dir='data/ILSVRC2012/train',
                  filename_column='filename',
                  overwrite=False):
    '''
    Given directory to split CSVs, create caches of each image's base64 embedding
    '''
    cache_dir = os.path.join(os.path.dirname(data_split_dir), 'base64_caches')
    utils.ensure_dir(cache_dir)

    splits = ['train', 'val', 'test']
    
    for split in splits:
        cache_path = os.path.join(cache_dir, '{}_cache.pickle'.format(split))
        if os.path.exists(cache_path) and not overwrite:
            print("{} cache already exists and not overwriting".format(split))
        else:
            print("Creating {} cache...".format(split))
            csv_path = os.path.join(data_split_dir, '{}_split.csv'.format(split))
            df = utils.read_file(csv_path)
            cache = create_cache(
                dfs=[df],
                data_dir=data_dir,
                filename_column=filename_column
            )
            utils.write_file(cache, cache_path)


if __name__ == "__main__":
    data_split_dir = 'data/data_splits/imagenet_captions/clean_filter_lang/hierarchy/86_classes/c0_2-c1_9-c2_22-c3_86-12_19_2023/50_10_40'

    create_caches(
        data_split_dir=data_split_dir
    )