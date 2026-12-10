import math

import pandas as pd
from sklearn.model_selection import train_test_split

class CreateDataFrame:
    def __init__(self, csv_files, cols_to_drop, categorical_cols, one_hot_encode, label, train_percentage, val_percentage, test_percentage, seed):
        self.csv_files = csv_files
        self.cols_to_drop = cols_to_drop
        self.categorical_cols = categorical_cols
        self.label = label

        self.train_percentage = train_percentage
        self.val_percentage = val_percentage
        self.test_percentage = test_percentage
        self.seed = seed

        # sanity check
        if len(csv_files) == 0:
            raise RuntimeError("No csv files provided.")
        percentages = (train_percentage, val_percentage, test_percentage)
        if not all(0 < value < 1 for value in percentages) or not math.isclose(sum(percentages), 1.0):
            raise ValueError("Train, validation, and test percentages must be positive fractions that sum to 1.")

        # convert the csv files into 1 dataframe
        self._get_dataframe_from_csv_files()

        # update the categorical cols to be 1 hot encoded
        if len(set(self.categorical_cols).intersection(set(self.cols_to_drop))) != 0:
            raise RuntimeError("The categorical columns contain one of the columns to drop. Ensure to remove this.")
        self._drop_cols()
        # One hot encode the categorical cols
        if one_hot_encode:
            self._one_hot_cols()


    def _get_dataframe_from_csv_files(self):
        # 1. create Dataframes from the csv files
        dfs = []
        for csv_file in self.csv_files:
            try:
                df = pd.read_csv(csv_file)
                dfs.append(df)
            except FileNotFoundError:
                raise FileNotFoundError(f"File {csv_file} not found, ensure that the paths are correct.")

        # 2. Ensure the dfs have the same cols
        col_set = set(dfs[0].columns)
        for df in dfs:
            compare_set = set(df.columns)
            if compare_set != col_set:
                raise RuntimeError("The columns of one of the csv files does not match the others. Double check your CSV list.")

        # 3. concat
        self.df = pd.concat(dfs)

    def _drop_cols(self):
        if not set(self.cols_to_drop).issubset(set(self.df.columns)):
            raise RuntimeError("At least one of the columns to drop is not present")
        self.df.drop(self.cols_to_drop, axis='columns', inplace=True)

    def _one_hot_cols(self):
        if not isinstance(self.categorical_cols, list):
            raise RuntimeError("The categorical columns should be a list.")
        if not set(self.categorical_cols).issubset(set(self.df.columns)):
            raise RuntimeError("The categorical columns contain columns that are not present in the data.")
        if len(self.categorical_cols) == 0:
            return

        self.df = pd.get_dummies(self.df, columns=self.categorical_cols)

    def get_dataframe_train_val_test(self):
        df_without_label = self.df.drop(self.label, axis=1)
        df_label = self.df[[self.label]]

        print(df_without_label.shape, df_label.shape)

        test_size = math.ceil(len(self.df) * self.test_percentage)
        val_size = math.ceil(len(self.df) * self.val_percentage)
        train_val_X, test_X, train_val_y, test_y = train_test_split(df_without_label, df_label, test_size=test_size, stratify=df_label, random_state=self.seed)
        print(train_val_X.shape, train_val_y.shape, test_X.shape, test_y.shape)
        train_X, val_X, train_y, val_y = train_test_split(train_val_X, train_val_y, test_size=val_size, stratify=train_val_y, random_state=self.seed)

        return train_X, train_y, val_X, val_y, test_X, test_y
