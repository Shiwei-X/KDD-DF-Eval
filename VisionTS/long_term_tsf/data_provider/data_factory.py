from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader, Subset
import numpy as np
import random

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader
}


def create_few_shot_subset(dataset, percent, seed=42):
    """
    Create a few-shot subset of the dataset using percent parameter

    Args:
        dataset: original dataset
        percent: percentage of data to keep (e.g., 0.1 for 10%)
        seed: random seed for reproducible sampling
    """
    if percent >= 1.0:
        return dataset

    # Set random seed for reproducible sampling
    random.seed(seed)
    np.random.seed(seed)

    total_size = len(dataset)
    few_shot_size = max(1, int(total_size * percent))  # At least 1 sample

    # Create random indices
    indices = list(range(total_size))
    sampled_indices = random.sample(indices, few_shot_size)

    # Create subset
    subset = Subset(dataset, sampled_indices)

    print(f"Few-shot sampling: {few_shot_size}/{total_size} samples ({percent*100:.1f}%)")

    return subset


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )

        # Apply few-shot sampling ONLY to training data
        if flag == 'train' and hasattr(args, 'percent') and args.percent < 1.0:
            data_set = create_few_shot_subset(data_set, args.percent, getattr(args, 'seed', 42))

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
        )

        # Apply few-shot sampling ONLY to training data
        if flag == 'train' and hasattr(args, 'percent') and args.percent < 1.0:
            data_set = create_few_shot_subset(data_set, args.percent, getattr(args, 'seed', 42))

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )

        # Apply few-shot sampling ONLY to training data, val/test keep original size
        if flag == 'train' and hasattr(args, 'percent') and args.percent < 1.0:
            data_set = create_few_shot_subset(data_set, args.percent, getattr(args, 'seed', 42))

        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
