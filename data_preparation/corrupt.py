import numpy as np
import pandas as pd


class DataCorruptorMCAR:
    def __init__(self, df, seed, groups, label):
        self.df = df
        self.label = label

        # The dataframe should contain only features.
        if label in self.df.columns:
            raise RuntimeError("The provided label is part of the dataframe while it shouldn't")
        # groups is a list of sets and cols - label = union of groups
        self.groups = groups
        total_length = 0

        full_set = set()
        self.col_to_group = {}
        for i, group in enumerate(self.groups):
            full_set = full_set.union(set(group))
            total_length += len(group)
            for col in group:
                if col in self.col_to_group.keys():
                    raise RuntimeError("Column part of multiple groups")
                self.col_to_group[col] = i


        if label in full_set:
            raise RuntimeError("The label should not be part of any of the groups")
        if len(full_set) != total_length:
            raise RuntimeError("One feature is part of multiple groups")
        # sum of the lengths of the groups = length of the unions
        all_cols = set(self.df.columns)
        if full_set != all_cols:
            raise RuntimeError("The full set of features does not match the dataframe")

        # generate the mask for the groups
        self._generate_mask_groups(seed)

    def _generate_mask_groups(self, seed):
        rng = np.random.RandomState(seed)
        self.mask_for_groups = rng.uniform(size=(len(self.df.index), len(self.groups)))

    def corrupt_data(self, noise_level, imputed_value):
        if not 0 <= noise_level <= 1:
            raise RuntimeError("noise_level should be between 0 and 1")
        mask_for_noise_level = np.where(self.mask_for_groups >= noise_level, True, False)

        # create the mask for the df
        col_to_mask_dict = {}

        for col in self.df.columns:
           col_to_mask_dict[col] = mask_for_noise_level[:, self.col_to_group[col]]
        mask_df = pd.DataFrame(col_to_mask_dict, index=self.df.index, columns=self.df.columns)
        return self.df.where(mask_df, imputed_value)

