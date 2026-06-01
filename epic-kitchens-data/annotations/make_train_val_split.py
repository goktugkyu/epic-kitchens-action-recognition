import pandas as pd
from pathlib import Path


in_path = Path("train_clips_all_kept_only_clean.csv")


# Outputs (same format, just split)
out_train = in_path.with_name("train_clips_all_kept_only_clean_train.csv")
out_val   = in_path.with_name("train_clips_all_kept_only_clean_val.csv")

df = pd.read_csv(in_path)

print("Total clips:", len(df))

def stratified_group_split(df, label_col='noun_class', val_frac=0.1, random_state=0):
    train_idx = []
    val_idx = []

    for c, group in df.groupby(label_col):
        n = len(group)
        # at least 1 sample per class in val
        n_val = max(1, int(round(n * val_frac)))
        val_indices = group.sample(
            n=n_val,
            random_state=random_state
        ).index.tolist()
        val_idx.extend(val_indices)

    val_idx = sorted(set(val_idx))
    mask = df.index.isin(val_idx)

    val_df = df.loc[mask].reset_index(drop=True)
    train_df = df.loc[~mask].reset_index(drop=True)

    return train_df, val_df

train_df, val_df = stratified_group_split(df, label_col="noun_class", val_frac=0.1)

train_df.to_csv(out_train, index=False)
val_df.to_csv(out_val, index=False)

print("Train clips:", len(train_df))
print("Val clips:", len(val_df))
print("Saved:")
print("  ", out_train)
print("  ", out_val)
