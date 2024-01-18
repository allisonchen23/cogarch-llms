import numpy as np
import os, sys
import pandas as pd

sys.path.insert(0, 'src')
from utils import utils

def get_train_single_class(k_shot_train_df,
                      train_pool_df,
                      class_name_column,
                      target_class,
                      n_train,
                      select_train_seed,
                      drop_duplicates_subset=['index', 'filename'],
                      log_path=None):
    '''
    Given the k-shot training dataframe, take samples from target class with additional needed from train_pool_df

    Arg(s):

    Returns:
        train_samples : pd.DataFrame 
    '''
    # Set RNG
    if select_train_seed >= 0:
        rng = np.random.RandomState(select_train_seed)
    else:
        rng = np.random.RandomState(None)
        
    # Remove elements from k_shot_train_df from train_pool
    train_pool_df = pd.concat([train_pool_df, k_shot_train_df]).drop_duplicates(
        subset=drop_duplicates_subset, # use subset because the tags might be shuffled
        keep=False)
    
    # First select train samples from k_shot_train_df
    k_shot_samples = k_shot_train_df[k_shot_train_df[class_name_column] == target_class]
    
    n_k_shot = len(k_shot_samples)

    # Keep track of how many samples short we are
    n_short = 0
    if n_k_shot < n_train:
        train_samples = [k_shot_samples]
        pool = train_pool_df[train_pool_df[class_name_column] == target_class]
        n_needed = n_train - n_k_shot
        if n_needed > len(pool):
            utils.informal_log("Not enough samples for {} class, selecting all {} samples from train pool".format(
                    target_class, len(pool)), log_path)
            n_short += n_needed - len(pool)
            n_needed = len(pool)
        
        train_samples.append(pool.sample(n=n_needed, random_state=rng))
        train_samples = pd.concat(train_samples)

    elif n_k_shot > n_train:
        k_shot_samples = k_shot_samples.sample(n=n_train, random_state=rng)
        train_samples = k_shot_samples
    else:
        train_samples = k_shot_samples

    assert len(train_samples) == n_train - n_short
    return train_samples, n_short


def get_train_all_classes(k_shot_train_df,
                          train_pool_df,
                          class_name_column,
                          n_train,
                          select_train_seed,
                          drop_duplicates_subset=['index', 'filename'],
                          log_path=None):
    '''
    Given a k-shot train df and the pool, obtain correct number of training samples per class,
    pulling from k-shot train df first.

    Returns:
        train_df : pd.DataFrame with n_train * n_classes rows
    '''
    class_list = list(sorted(set(k_shot_train_df[class_name_column].to_list())))

    train_dfs = []
    n_short = 0
    for target_class in class_list:
        train_df, n_short_target_class = get_train_single_class(
            k_shot_train_df=k_shot_train_df,
            train_pool_df=train_pool_df,
            class_name_column=class_name_column,
            target_class=target_class,
            n_train=n_train,
            select_train_seed=select_train_seed,
            drop_duplicates_subset=drop_duplicates_subset,
            log_path=log_path
        )
        train_dfs.append(train_df)
        n_short += n_short_target_class

    train_df = pd.concat(train_dfs)

    assert len(train_df) == len(class_list) * n_train - n_short
    return train_df, n_short