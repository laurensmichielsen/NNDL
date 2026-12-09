from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from .CustomDataset import CustomDataset

class DataNormalizer:
    def __init__(self, train_x, train_y, val_x, val_y, test_x, test_y, columns_to_normalize, batch_size):
        self.train_x = train_x.copy()
        self.train_y = train_y
        self.val_x = val_x.copy()
        self.val_y = val_y
        self.test_x = test_x.copy()
        self.test_y = test_y

        self.columns_to_normalize = columns_to_normalize
        self.col_to_normalizer = {}
        self.batch_size = batch_size

        self._normalize()


    # has to be redone for every noise level
    def _normalize(self):
        if len(self.columns_to_normalize) == 0:
            return

        # get the standard scalers and apply them
        for column in self.columns_to_normalize:
            scaler = StandardScaler()

            # Important to document this decision in the final report
            column_data = self.train_x[[column]]
            scaler.fit(column_data)
            self.col_to_normalizer[column] = scaler.transform(column_data)

            rescaled_train_column = scaler.transform(column_data)
            self.train_x[column] = rescaled_train_column

            rescaled_val_column = scaler.transform(self.val_x[[column]])
            self.val_x[column] = rescaled_val_column

            rescaled_test_column = scaler.transform(self.test_x[[column]])
            self.test_x[column] = rescaled_test_column

    def get_dataloaders(self):
        train_dataset = CustomDataset(self.train_x, self.train_y)
        val_dataset = CustomDataset(self.val_x, self.val_y)
        test_dataset = CustomDataset(self.test_x, self.test_y)

        return DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0), \
                DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0), \
            DataLoader(test_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
