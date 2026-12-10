from xgboost import XGBClassifier


def build_xgb(
    num_classes: int,
    *,
    n_estimators: int = 100,  # how many boosting rounds to run
    max_depth: int = 4,  # number of successive splits a tree can make along a path
    learning_rate: float = 0.1,
    seed: int = 101,
) -> XGBClassifier:
    """Build a classifier for a binary or multiclass tabular task"""
    if num_classes < 2:
        raise ValueError("Classification requires at least 2 classes.")

    if num_classes == 2:
        task_params = {"objective": "binary:logistic", "eval_metric": "logloss"}

    else:
        task_params = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": num_classes,
        }

    return XGBClassifier(
        **task_params,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        tree_method="hist",
        random_state=seed,
    )
