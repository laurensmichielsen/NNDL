from create_dataframe import *
from corrupt import *
from normalize import *

csv_files = ["./data/covtype/covtype.csv"]

create_df = CreateDataFrame(csv_files, [], [], False, "Cover_Type", 0.7, 0.1, 0.2, 4)

train_x, train_y, val_x, val_y, test_x, test_y = create_df.get_dataframe_train_val_test()
groups = list(train_x.columns)

groups = [[group] for group in groups]
corrupt = DataCorruptorMCAR(train_x, 42, groups, "Cover_Type")

corrupted_df = corrupt.corrupt_data(0.3, 0.0)

print(corrupted_df)

print(corrupted_df.describe())
corrupted_df.to_csv("./data/covtype/covtype_test1.csv")

train_before = train_x.copy()
val_before = val_x.copy()
test_before = test_x.copy()

normalizer = DataNormalizer(
    train_x, train_y,
    val_x, val_y,
    test_x, test_y,
    ["Elevation", "Aspect", "Slope"],
    4,
)

normalizer.get_dataloaders()

pd.testing.assert_frame_equal(train_x, train_before)
pd.testing.assert_frame_equal(val_x, val_before)
pd.testing.assert_frame_equal(test_x, test_before)

# normalize
normalizer = DataNormalizer(corrupted_df, train_y, val_x, val_y, test_x, test_y, ["Elevation", "Aspect", "Slope"], 4)
train_data_loader, _, _ = normalizer.get_dataloaders()

corrupted_df.to_csv("./data/covtype/covtype_test2.csv")
#TODO figure out if changes are carried over]


for X, y in train_data_loader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(X)
    print(f"Shape of y: {y.shape} {y.dtype}")
    print(y)
    break