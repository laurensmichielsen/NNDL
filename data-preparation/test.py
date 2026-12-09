from create_dataset import *
from corrupt import *

csv_files = ["./data/covtype/covtype.csv"]

create_df = CreateDataFrame(csv_files, [], [], False, "Cover_Type", 0.7, 0.1, 0.2, 4)

train_x, train_y, val_x, val_y, test_x, test_y = create_df.get_dataframe_train_val_test()
groups = list(train_x.columns)

groups = [[group] for group in groups]
corrupt = DataCorruptorMCAR(train_x, 42, groups, "Cover_Type")

corrupted_df = corrupt.corrupt_data(0.3, 0.0)

print(corrupted_df)