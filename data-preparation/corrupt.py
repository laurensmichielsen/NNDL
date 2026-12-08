import numpy as np
import pandas as pd


# Decision 1: start with filling with 0s and doing regular normalization with knowing these values are corrupted
class DataCorruptorMCAR:
    def __init__(self, df, seed, groups, label):
        self.df = df
        print(seed)
        np.random.seed(seed)
        self.label = label

        # ensure label is in the cols
        if label not in self.df.columns:
            raise RuntimeError("The provided label is not part of the dataframe")
        # groups is a list of sets and cols - label = union of groups
        self.groups = groups
        total_length = 0

        full_set = set()
        self.col_to_group = {}
        for i, group in enumerate(self.groups):
            print(i, group)
            full_set = full_set.union(set(group))
            total_length += len(group)
            for col in group:
                if col in self.col_to_group.keys():
                    print(col)
                    raise RuntimeError("Column part of multiple groups")
                self.col_to_group[col] = i


        if label in full_set:
            raise RuntimeError("The label should not be part of any of the groups")
        if len(full_set) != total_length:
            raise RuntimeError("One feature is part of multiple groups")
        # sum of the lengths of the groups = length of the unions
        all_cols = set(self.df.columns)
        all_cols.remove(label)
        if full_set != all_cols:
            raise RuntimeError("The full set of features does not match the dataframe")

        # generate the mask for the groups
        self._generate_mask_groups()




    def _generate_mask_groups(self):
        self.mask_for_groups = np.random.uniform(size=(len(self.df.index), len(self.groups)))

        print(self.df.shape)
        print(self.mask_for_groups.shape)

    def corrupt_data(self, noise_level):
        if noise_level < 0 or noise_level > 1:
            raise RuntimeError("noise_level should be between 0 and 1")
        mask_for_noise_level = np.where(self.mask_for_groups < noise_level, True, False)

        # create the mask for the df
        col_to_mask_dict = {}

        for col in self.df.columns:
            if col == self.label:
                col_to_mask_dict[col] = np.full(len(self.df.index), True, dtype=bool)
            else:
                col_to_mask_dict[col] = mask_for_noise_level[:, self.col_to_group[col]]
        mask_df = pd.DataFrame(col_to_mask_dict)
        return self.df.where(mask_df, 0.0)

