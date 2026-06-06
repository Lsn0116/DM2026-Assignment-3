import os
import glob
import copy
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from scipy.stats import skew, kurtosis

from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==============================
# 1. Path settings
# ==============================

DATA_DIR = "./"
TRAIN_DIR = os.path.join(DATA_DIR, "train/train")
TEST_DIR = os.path.join(DATA_DIR, "test/test")
SAMPLE_SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")

OUTPUT_SUBMISSION = "submission_resnet1d_fusion_tab64_3seed.csv"
OUTPUT_PROB = "submission_resnet1d_fusion_tab64_3seed_prob.csv"
OUTPUT_OOF_PROB = "oof_prob_resnet1d_fusion_tab64_3seed.csv"

SEQ_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
MEAN_COLS = ["mean_x", "mean_y", "mean_z"]

SEQ_LEN = 300
INPUT_CHANNELS = 6
NUM_CLASSES = 6

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================
# 2. Experiment settings
# ==============================

SEEDS = [42, 123, 2026]

N_SPLITS = 5
EPOCHS = 40
BATCH_SIZE = 64
LR = 1e-3
LABEL_SMOOTHING = 0.05


# ==============================
# 3. Seed control
# ==============================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ==============================
# 4. Handcrafted feature extraction
# ==============================

def safe_corr(a, b):
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    value = np.corrcoef(a, b)[0, 1]
    if np.isnan(value) or np.isinf(value):
        return 0.0
    return float(value)


def safe_value(x):
    if pd.isna(x) or np.isinf(x):
        return 0.0
    return float(x)


def extract_handcrafted_features(df):
    """
    Extract statistical features from one CSV.
    This branch supplements the ResNet sequence branch with global window statistics.
    """
    features = {}

    if "index" in df.columns:
        df = df.sort_values("index").reset_index(drop=True)

    # Basic statistics for each channel
    for col in SEQ_COLS:
        x = df[col].values.astype(np.float32)

        features[f"{col}_mean"] = np.mean(x)
        features[f"{col}_std"] = np.std(x)
        features[f"{col}_min"] = np.min(x)
        features[f"{col}_max"] = np.max(x)
        features[f"{col}_median"] = np.median(x)
        features[f"{col}_q25"] = np.percentile(x, 25)
        features[f"{col}_q75"] = np.percentile(x, 75)
        features[f"{col}_iqr"] = np.percentile(x, 75) - np.percentile(x, 25)
        features[f"{col}_range"] = np.max(x) - np.min(x)

        features[f"{col}_skew"] = skew(x)
        features[f"{col}_kurtosis"] = kurtosis(x)

        features[f"{col}_energy"] = np.mean(x ** 2)
        features[f"{col}_abs_mean"] = np.mean(np.abs(x))

        dx = np.diff(x)
        if len(dx) > 0:
            features[f"{col}_diff_mean"] = np.mean(dx)
            features[f"{col}_diff_std"] = np.std(dx)
            features[f"{col}_diff_abs_mean"] = np.mean(np.abs(dx))
            features[f"{col}_diff_max"] = np.max(dx)
            features[f"{col}_diff_min"] = np.min(dx)
        else:
            features[f"{col}_diff_mean"] = 0.0
            features[f"{col}_diff_std"] = 0.0
            features[f"{col}_diff_abs_mean"] = 0.0
            features[f"{col}_diff_max"] = 0.0
            features[f"{col}_diff_min"] = 0.0

    # Magnitude features from mean_x/y/z
    mx = df["mean_x"].values.astype(np.float32)
    my = df["mean_y"].values.astype(np.float32)
    mz = df["mean_z"].values.astype(np.float32)

    mag = np.sqrt(mx ** 2 + my ** 2 + mz ** 2)

    features["mag_mean"] = np.mean(mag)
    features["mag_std"] = np.std(mag)
    features["mag_min"] = np.min(mag)
    features["mag_max"] = np.max(mag)
    features["mag_median"] = np.median(mag)
    features["mag_q25"] = np.percentile(mag, 25)
    features["mag_q75"] = np.percentile(mag, 75)
    features["mag_iqr"] = np.percentile(mag, 75) - np.percentile(mag, 25)
    features["mag_range"] = np.max(mag) - np.min(mag)
    features["mag_energy"] = np.mean(mag ** 2)
    features["mag_abs_mean"] = np.mean(np.abs(mag))
    features["mag_skew"] = skew(mag)
    features["mag_kurtosis"] = kurtosis(mag)

    dmag = np.diff(mag)
    if len(dmag) > 0:
        features["mag_diff_mean"] = np.mean(dmag)
        features["mag_diff_std"] = np.std(dmag)
        features["mag_diff_abs_mean"] = np.mean(np.abs(dmag))
        features["mag_diff_max"] = np.max(dmag)
        features["mag_diff_min"] = np.min(dmag)
    else:
        features["mag_diff_mean"] = 0.0
        features["mag_diff_std"] = 0.0
        features["mag_diff_abs_mean"] = 0.0
        features["mag_diff_max"] = 0.0
        features["mag_diff_min"] = 0.0

    # Signal magnitude area
    features["sma"] = np.mean(np.abs(mx) + np.abs(my) + np.abs(mz))

    # Axis correlations
    features["corr_xy"] = safe_corr(mx, my)
    features["corr_xz"] = safe_corr(mx, mz)
    features["corr_yz"] = safe_corr(my, mz)

    # Extra std magnitude
    sx = df["std_x"].values.astype(np.float32)
    sy = df["std_y"].values.astype(np.float32)
    sz = df["std_z"].values.astype(np.float32)
    std_mag = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)

    features["std_mag_mean"] = np.mean(std_mag)
    features["std_mag_std"] = np.std(std_mag)
    features["std_mag_max"] = np.max(std_mag)
    features["std_mag_energy"] = np.mean(std_mag ** 2)

    # Clean NaN / inf
    for k, v in list(features.items()):
        features[k] = safe_value(v)

    return features


# ==============================
# 5. Load sequence + handcrafted data
# ==============================

def read_one_csv(path, is_train=True):
    df = pd.read_csv(path)

    if "index" in df.columns:
        df = df.sort_values("index").reset_index(drop=True)

    # Sequence input: original 6 channels
    x_seq = df[SEQ_COLS].values.astype(np.float32)

    if len(x_seq) < SEQ_LEN:
        pad_len = SEQ_LEN - len(x_seq)
        pad = np.zeros((pad_len, len(SEQ_COLS)), dtype=np.float32)
        x_seq = np.vstack([x_seq, pad])
    elif len(x_seq) > SEQ_LEN:
        x_seq = x_seq[:SEQ_LEN]

    x_seq = x_seq.T  # 6 x 300

    # Handcrafted tabular features
    hand_feats = extract_handcrafted_features(df)

    if "file_id" in df.columns:
        file_id = int(df["file_id"].iloc[0])
    else:
        file_id = int(os.path.splitext(os.path.basename(path))[0])

    if is_train:
        y = int(df["label"].iloc[0])
    else:
        y = None

    user_id = os.path.basename(os.path.dirname(path))

    return x_seq, hand_feats, y, user_id, file_id


def load_fusion_dataset(root_dir, is_train=True):
    csv_paths = sorted(glob.glob(os.path.join(root_dir, "User_*", "*.csv")))

    X_seq_list = []
    feat_rows = []
    y_list = []
    groups = []
    file_ids = []

    print(f"Found {len(csv_paths)} files in {root_dir}")

    for i, path in enumerate(csv_paths):
        if i % 500 == 0:
            print(f"Processing {i}/{len(csv_paths)} files...")

        x_seq, hand_feats, y, user_id, file_id = read_one_csv(path, is_train=is_train)

        X_seq_list.append(x_seq)
        feat_rows.append(hand_feats)
        groups.append(user_id)
        file_ids.append(file_id)

        if is_train:
            y_list.append(y)

    X_seq = np.stack(X_seq_list)  # N x 6 x 300
    X_tab_df = pd.DataFrame(feat_rows).fillna(0.0)

    if is_train:
        y = np.array(y_list, dtype=np.int64)
    else:
        y = None

    return X_seq, X_tab_df, y, np.array(groups), np.array(file_ids)


# ==============================
# 6. Dataset
# ==============================

class HARFusionDataset(Dataset):
    def __init__(self, X_seq, X_tab, y=None):
        self.X_seq = torch.tensor(X_seq, dtype=torch.float32)
        self.X_tab = torch.tensor(X_tab, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X_seq)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X_seq[idx], self.X_tab[idx]

        return self.X_seq[idx], self.X_tab[idx], self.y[idx]


# ==============================
# 7. ResNet sequence branch
# ==============================

class BasicBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, dropout=0.25):
        super().__init__()

        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout)

        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout2(out)

        out = out + residual
        out = self.relu(out)

        return out


class ResNetSequenceEncoder(nn.Module):
    def __init__(
        self,
        input_channels=6,
        base_channels=64,
        dropout=0.25,
        output_dim=256
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                base_channels,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )

        self.layer1 = nn.Sequential(
            BasicBlock1D(base_channels, base_channels, kernel_size=7, stride=1, dropout=dropout),
            BasicBlock1D(base_channels, base_channels, kernel_size=7, stride=1, dropout=dropout),
        )

        self.layer2 = nn.Sequential(
            BasicBlock1D(base_channels, base_channels * 2, kernel_size=5, stride=2, dropout=dropout),
            BasicBlock1D(base_channels * 2, base_channels * 2, kernel_size=5, stride=1, dropout=dropout),
        )

        self.layer3 = nn.Sequential(
            BasicBlock1D(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, dropout=dropout),
            BasicBlock1D(base_channels * 4, base_channels * 4, kernel_size=3, stride=1, dropout=dropout),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_channels * 4, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)

        h = self.pool(h).squeeze(-1)
        h = self.proj(h)

        return h


# ==============================
# 8. Fusion model
# ==============================

class FusionResNetMLPClassifier(nn.Module):
    def __init__(
        self,
        input_channels=6,
        tab_dim=128,
        num_classes=6,
        base_channels=64,
        seq_dim=256,
        tab_hidden=128,
        fusion_hidden=256,
        dropout=0.25
    ):
        super().__init__()

        self.seq_encoder = ResNetSequenceEncoder(
            input_channels=input_channels,
            base_channels=base_channels,
            dropout=dropout,
            output_dim=seq_dim
        )

        self.tab_encoder = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden),
            nn.BatchNorm1d(tab_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(tab_hidden, tab_hidden),
            nn.BatchNorm1d(tab_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Sequential(
            nn.Linear(seq_dim + tab_hidden, fusion_hidden),
            nn.BatchNorm1d(fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(fusion_hidden, num_classes)
        )

    def forward(self, x_seq, x_tab):
        h_seq = self.seq_encoder(x_seq)
        h_tab = self.tab_encoder(x_tab)

        h = torch.cat([h_seq, h_tab], dim=1)

        out = self.classifier(h)
        return out


# ==============================
# 9. Train and evaluate
# ==============================

def predict_proba_with_model(model, X_seq_data, X_tab_data, batch_size=64):
    loader = DataLoader(
        HARFusionDataset(X_seq_data, X_tab_data, None),
        batch_size=batch_size,
        shuffle=False
    )

    model.eval()
    all_probs = []

    with torch.no_grad():
        for xb_seq, xb_tab in loader:
            xb_seq = xb_seq.to(DEVICE)
            xb_tab = xb_tab.to(DEVICE)

            logits = model(xb_seq, xb_tab)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)

    return np.vstack(all_probs)


def train_one_fold(
    X_seq_train,
    X_tab_train,
    y_train,
    X_seq_valid,
    X_tab_valid,
    y_valid,
    class_weights,
    tab_dim,
    seed,
    fold,
    epochs=40,
    batch_size=64,
    lr=1e-3
):
    g = torch.Generator()
    g.manual_seed(seed + fold)

    train_loader = DataLoader(
        HARFusionDataset(X_seq_train, X_tab_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=g
    )

    valid_loader = DataLoader(
        HARFusionDataset(X_seq_valid, X_tab_valid, y_valid),
        batch_size=batch_size,
        shuffle=False
    )

    model = FusionResNetMLPClassifier(
        input_channels=INPUT_CHANNELS,
        tab_dim=tab_dim,
        num_classes=NUM_CLASSES,
        base_channels=64,
        seq_dim=256,
        tab_hidden=64,#64
        fusion_hidden=256,
        dropout=0.25
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE),
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4
    )

    best_f1 = -1
    best_state = None
    patience = 10
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0

        for xb_seq, xb_tab, yb in train_loader:
            xb_seq = xb_seq.to(DEVICE)
            xb_tab = xb_tab.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb_seq, xb_tab)
            loss = criterion(logits, yb)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            train_loss += loss.item() * len(xb_seq)

        train_loss /= len(train_loader.dataset)

        model.eval()
        valid_preds = []
        valid_true = []

        with torch.no_grad():
            for xb_seq, xb_tab, yb in valid_loader:
                xb_seq = xb_seq.to(DEVICE)
                xb_tab = xb_tab.to(DEVICE)

                logits = model(xb_seq, xb_tab)
                pred = torch.argmax(logits, dim=1).cpu().numpy()

                valid_preds.extend(pred)
                valid_true.extend(yb.numpy())

        valid_f1 = f1_score(valid_true, valid_preds, average="macro")
        scheduler.step(valid_f1)

        print(
            f"Seed {seed} | Fold {fold} | "
            f"Epoch {epoch:02d} | loss={train_loss:.5f} | valid macro F1={valid_f1:.5f}"
        )

        if valid_f1 > best_f1:
            best_f1 = valid_f1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print(f"Seed {seed} | Fold {fold} | Early stopping")
            break

    model.load_state_dict(best_state)

    valid_probs = predict_proba_with_model(
        model,
        X_seq_valid,
        X_tab_valid,
        batch_size=batch_size
    )
    valid_preds = np.argmax(valid_probs, axis=1)

    return model, valid_probs, valid_preds, best_f1


# ==============================
# 10. Main
# ==============================

def main():
    print("Device:", DEVICE)
    print("Seeds:", SEEDS)
    print("Model: ResNet sequence branch + handcrafted feature MLP branch")
    print("Label smoothing:", LABEL_SMOOTHING)

    print("Loading train fusion data...")
    X_seq, X_tab_df, y, groups, train_file_ids = load_fusion_dataset(TRAIN_DIR, is_train=True)

    print("Loading test fusion data...")
    X_seq_test, X_tab_test_df, _, test_groups, test_file_ids = load_fusion_dataset(TEST_DIR, is_train=False)

    print("Train sequence shape:", X_seq.shape)
    print("Test sequence shape:", X_seq_test.shape)

    print("Train handcrafted feature shape:", X_tab_df.shape)
    print("Test handcrafted feature shape:", X_tab_test_df.shape)

    print("\nLabel distribution:")
    print(pd.Series(y).value_counts().sort_index())

    # Make sure train/test tabular columns are aligned
    X_tab_test_df = X_tab_test_df.reindex(columns=X_tab_df.columns, fill_value=0.0)

    tab_feature_cols = list(X_tab_df.columns)
    tab_dim = len(tab_feature_cols)

    # ==============================
    # Normalize sequence by training data
    # ==============================

    seq_mean = X_seq.mean(axis=(0, 2), keepdims=True)
    seq_std = X_seq.std(axis=(0, 2), keepdims=True) + 1e-6

    X_seq = (X_seq - seq_mean) / seq_std
    X_seq_test = (X_seq_test - seq_mean) / seq_std

    # ==============================
    # Normalize tabular handcrafted features
    # Important: fit scaler only on train
    # ==============================

    scaler = StandardScaler()
    X_tab = scaler.fit_transform(X_tab_df.values).astype(np.float32)
    X_tab_test = scaler.transform(X_tab_test_df.values).astype(np.float32)

    # Clean NaN / inf after scaling
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_tab_test = np.nan_to_num(X_tab_test, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # ==============================
    # Class weights: sqrt inverse frequency
    # ==============================

    counts = np.bincount(y, minlength=NUM_CLASSES)
    class_weights = counts.sum() / (NUM_CLASSES * counts)
    class_weights = np.sqrt(class_weights)

    print("\nClass weights:")
    print(class_weights)

    print("\nTabular feature dim:", tab_dim)

    # ==============================
    # Multi-seed GroupKFold CV
    # ==============================

    all_seed_test_probs = []
    all_seed_oof_probs = []
    all_seed_scores = []

    for seed in SEEDS:
        print("\n" + "#" * 70)
        print(f"Start training seed {seed}")
        print("#" * 70)

        set_seed(seed)

        gkf = GroupKFold(n_splits=N_SPLITS)

        oof_probs = np.zeros((len(X_seq), NUM_CLASSES), dtype=np.float32)

        fold_scores = []
        fold_test_probs = []

        for fold, (train_idx, valid_idx) in enumerate(gkf.split(X_seq, y, groups), 1):
            print("\n" + "=" * 60)
            print(f"Seed {seed} | Fold {fold}")
            print("=" * 60)

            X_seq_train, X_seq_valid = X_seq[train_idx], X_seq[valid_idx]
            X_tab_train, X_tab_valid = X_tab[train_idx], X_tab[valid_idx]
            y_train, y_valid = y[train_idx], y[valid_idx]

            model, valid_probs, valid_pred, best_f1 = train_one_fold(
                X_seq_train,
                X_tab_train,
                y_train,
                X_seq_valid,
                X_tab_valid,
                y_valid,
                class_weights=class_weights,
                tab_dim=tab_dim,
                seed=seed,
                fold=fold,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                lr=LR
            )

            oof_probs[valid_idx] = valid_probs
            fold_scores.append(best_f1)

            test_probs_fold = predict_proba_with_model(
                model,
                X_seq_test,
                X_tab_test,
                batch_size=BATCH_SIZE
            )
            fold_test_probs.append(test_probs_fold)

            print(f"Seed {seed} | Fold {fold} Best Macro F1: {best_f1:.5f}")

        seed_test_probs = np.mean(fold_test_probs, axis=0)

        seed_oof_pred = np.argmax(oof_probs, axis=1)
        seed_oof_f1 = f1_score(y, seed_oof_pred, average="macro")

        all_seed_test_probs.append(seed_test_probs)
        all_seed_oof_probs.append(oof_probs)
        all_seed_scores.append(seed_oof_f1)

        print("\n" + "-" * 60)
        print(f"Seed {seed} CV fold mean F1: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")
        print(f"Seed {seed} OOF Macro F1: {seed_oof_f1:.5f}")

        print("\nSeed classification report:")
        print(classification_report(y, seed_oof_pred, digits=4))

        print("Seed validation prediction distribution:")
        print(pd.Series(seed_oof_pred).value_counts().sort_index())

    # ==============================
    # Multi-seed ensemble
    # ==============================

    ensemble_oof_probs = np.mean(all_seed_oof_probs, axis=0)
    ensemble_oof_pred = np.argmax(ensemble_oof_probs, axis=1)

    ensemble_test_probs = np.mean(all_seed_test_probs, axis=0)
    final_test_pred = np.argmax(ensemble_test_probs, axis=1)

    print("\n" + "=" * 70)
    print("Fusion ResNet + Handcrafted MLP Ensemble CV Results")
    print("=" * 70)

    print("Single-seed OOF scores:")
    for seed, score in zip(SEEDS, all_seed_scores):
        print(f"Seed {seed}: {score:.5f}")

    print(f"\nEnsemble OOF Macro F1: {f1_score(y, ensemble_oof_pred, average='macro'):.5f}")

    print("\nEnsemble classification report:")
    print(classification_report(y, ensemble_oof_pred, digits=4))

    print("Ensemble confusion matrix:")
    print(confusion_matrix(y, ensemble_oof_pred))

    print("\nEnsemble validation prediction distribution:")
    print(pd.Series(ensemble_oof_pred).value_counts().sort_index())

    # ==============================
    # Save OOF probability file
    # ==============================

    oof_df = pd.DataFrame({
        "Id": train_file_ids,
        "Label": y
    })

    for c in range(NUM_CLASSES):
        oof_df[f"prob_{c}"] = ensemble_oof_probs[:, c]

    oof_df = oof_df.sort_values("Id").reset_index(drop=True)
    oof_df.to_csv(OUTPUT_OOF_PROB, index=False)

    print(f"\nSaved OOF probability file to: {OUTPUT_OOF_PROB}")

    # ==============================
    # Save test probability file
    # ==============================

    prob_df = pd.DataFrame({
        "Id": test_file_ids
    })

    for c in range(NUM_CLASSES):
        prob_df[f"prob_{c}"] = ensemble_test_probs[:, c]

    prob_df = prob_df.sort_values("Id").reset_index(drop=True)
    prob_df.to_csv(OUTPUT_PROB, index=False)

    print(f"\nSaved probability file to: {OUTPUT_PROB}")

    # ==============================
    # Create submission
    # ==============================

    if os.path.exists(SAMPLE_SUB_PATH):
        submission = pd.read_csv(SAMPLE_SUB_PATH)

        pred_map = dict(zip(test_file_ids, final_test_pred))
        submission["Label"] = submission["Id"].map(pred_map)

        if submission["Label"].isna().sum() > 0:
            print("Warning: Some sample_submission IDs not found.")
            print(submission[submission["Label"].isna()].head())

        submission["Label"] = submission["Label"].astype(int)

    else:
        submission = pd.DataFrame({
            "Id": test_file_ids,
            "Label": final_test_pred.astype(int)
        }).sort_values("Id").reset_index(drop=True)

    submission.to_csv(OUTPUT_SUBMISSION, index=False)

    print(f"\nSaved submission to: {OUTPUT_SUBMISSION}")

    print("\nTest prediction label distribution:")
    print(submission["Label"].value_counts().sort_index())

    print(submission.head())


if __name__ == "__main__":
    main()