import pandas as pd

class CreateDataFrame():
    def __init__(self, csv_files, cols_to_drop, categorical_cols, one_hot_encode):
        self.csv_files = csv_files
        self.cols_to_drop = cols_to_drop
        self.categorical_cols = categorical_cols


        # sanity check
        if len(csv_files) == 0:
            raise RuntimeError("No csv files provided.")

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

    def get_dataframe(self):
        return self.df