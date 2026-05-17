#!/usr/bin/env python3
"""
Flood Risk Image Classification
Multi-model benchmark with LOYO cross-validation and ablation study.
Adapted from Kaggle notebook for local/remote execution.
"""

import os
import sys
import random
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import timm
from torchvision import transforms

from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, accuracy_score
)

# Load environment variables — must happen before wandb import so WANDB_API_KEY is set
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Optional wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

warnings.filterwarnings("ignore")

# ------------------------------
# Logging setup
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# ------------------------------
# WandB login
# ------------------------------
def setup_wandb() -> bool:
    """Login to WandB using WANDB_API_KEY from environment / .env file."""
    if not WANDB_AVAILABLE:
        logger.warning("wandb not installed — skipping WandB setup.")
        return False

    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    if not api_key:
        logger.warning(
            "WANDB_API_KEY not found in environment / .env — WandB logging disabled."
        )
        return False

    try:
        wandb.login(key=api_key, relogin=True)
        logger.info("WandB login successful.")
        return True
    except Exception as e:
        logger.warning(f"WandB login failed: {e} — continuing without WandB.")
        return False


# ------------------------------
# Configuration class
# ------------------------------
class Config:
    def __init__(self, args):
        # Paths
        self.csv_path = args.csv_path
        self.augmented_csv_path = args.augmented_csv_path
        self.image_base_dir = args.image_base_dir
        self.output_dir = args.output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Predictions output dir
        self.predictions_dir = args.predictions_dir
        os.makedirs(self.predictions_dir, exist_ok=True)

        # Column names
        self.col_filepath = args.col_filepath
        self.col_date = args.col_date
        self.col_label = args.col_label

        # Training
        self.image_size = args.image_size
        self.batch_size = args.batch_size
        self.num_epochs = args.num_epochs
        self.lr = args.lr
        self.lr_min = args.lr_min
        self.weight_decay = args.weight_decay
        self.num_workers = args.num_workers
        self.early_stopping_patience = args.early_stopping_patience

        # Models
        self.models = {
            "resnet50.a1_in1k": "ResNet-50",
            "tf_efficientnetv2_s.in1k": "EfficientNetV2-S",
            "convnext_tiny.in12k_ft_in1k": "ConvNeXt-T",
            "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k": "Swin-T",
            "vit_base_patch16_224.augreg2_in21k_ft_in1k": "ViT-B/16",
        }
        if args.models:
            filtered = {}
            for m in args.models.split(','):
                m = m.strip()
                if m in self.models:
                    filtered[m] = self.models[m]
                else:
                    logger.warning(f"Model '{m}' not recognized, skipping.")
            if filtered:
                self.models = filtered

        # Ablation conditions
        self.ablation_conditions = [
            {"name": "A_baseline",      "use_aug": False, "extra_transforms": []},
            {"name": "B_rebalance",     "use_aug": False, "extra_transforms": ["standard"]},
            {"name": "C_composite",     "use_aug": True,  "extra_transforms": []},
            {"name": "D_full_pipeline", "use_aug": True,  "extra_transforms": ["standard"]},
        ]

        # WandB — enabled by default when credentials are available
        self.use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
        self.wandb_project = args.wandb_project
        self.wandb_entity = args.wandb_entity if args.wandb_entity else None

        # Misc
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = args.seed
        self.stage = args.stage
        self.verbose = args.verbose

    def __repr__(self):
        return str(self.__dict__)


# ------------------------------
# Reproducibility
# ------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Set seed to {seed}")


# ------------------------------
# Data loading
# ------------------------------
def load_csv(cfg: Config) -> pd.DataFrame:
    """Load and validate the main annotations CSV."""
    logger.info(f"Loading CSV from {cfg.csv_path}")
    df = pd.read_csv(cfg.csv_path)
    required = [cfg.col_filepath, cfg.col_date, cfg.col_label]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Found: {list(df.columns)}")
    df[cfg.col_date] = pd.to_datetime(df[cfg.col_date])
    df["year"] = df[cfg.col_date].dt.year
    df["is_synthetic"] = False

    if cfg.image_base_dir:
        sample_path = df[cfg.col_filepath].iloc[0]
        if not os.path.isabs(sample_path):
            df[cfg.col_filepath] = df[cfg.col_filepath].apply(
                lambda x: os.path.join(cfg.image_base_dir, x)
            )
            logger.info(f"Prepended image base dir to paths: {cfg.image_base_dir}")

    logger.info(f"Loaded {len(df)} images. Years: {sorted(df['year'].unique())}")
    return df


def load_augmented_csv(cfg: Config) -> Optional[pd.DataFrame]:
    """Load augmented CSV if provided."""
    if cfg.augmented_csv_path is None:
        return None
    logger.info(f"Loading augmented CSV from {cfg.augmented_csv_path}")
    aug = pd.read_csv(cfg.augmented_csv_path)
    aug[cfg.col_date] = pd.to_datetime(aug[cfg.col_date])
    aug["year"] = aug[cfg.col_date].dt.year
    aug["is_synthetic"] = True
    if "fold_year" not in aug.columns:
        raise ValueError(
            "Augmented CSV must have a 'fold_year' column indicating which LOYO "
            "fold each synthetic image belongs to."
        )
    if cfg.image_base_dir:
        sample_path = aug[cfg.col_filepath].iloc[0]
        if not os.path.isabs(sample_path):
            aug[cfg.col_filepath] = aug[cfg.col_filepath].apply(
                lambda x: os.path.join(cfg.image_base_dir, x)
            )
    logger.info(f"Loaded {len(aug)} augmented images")
    return aug


# ------------------------------
# Dataset class
# ------------------------------
class FloodDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: Config, transform=None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.transform = transform
        self.classes = sorted(df[cfg.col_label].unique())
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row[self.cfg.col_filepath]
        label = row[self.cfg.col_label]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            image = Image.new("RGB", (self.cfg.image_size, self.cfg.image_size))
        if self.transform:
            image = self.transform(image)
        label_idx = self.class_to_idx[label]
        return image, label_idx


# ------------------------------
# Model definition
# ------------------------------
def get_model(model_name: str, num_classes: int, device: torch.device) -> nn.Module:
    logger.debug(f"Loading model {model_name}")
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    model = model.to(device)
    return model


# ------------------------------
# Training and evaluation functions
# ------------------------------
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, verbose=False):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if verbose and batch_idx % 50 == 0:
            logger.debug(f"Epoch {epoch} Batch {batch_idx}/{len(dataloader)} Loss: {loss.item():.4f}")

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device, verbose=False):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_targets)


# ------------------------------
# LOYO cross-validation
# ------------------------------
def run_loyo(
    cfg: Config,
    df_main: pd.DataFrame,
    df_aug: Optional[pd.DataFrame],
    model_name: str,
    model_label: str,
):
    logger.info(f"Running LOYO for model: {model_label} ({model_name})")
    years = sorted(df_main['year'].unique())
    results = {}

    # One WandB run per model
    run = None
    if cfg.use_wandb:
        run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name=f"loyo_{model_label.replace('/', '_')}",
            config={
                "model_name": model_name,
                "model_label": model_label,
                "image_size": cfg.image_size,
                "batch_size": cfg.batch_size,
                "num_epochs": cfg.num_epochs,
                "lr": cfg.lr,
                "lr_min": cfg.lr_min,
                "weight_decay": cfg.weight_decay,
                "early_stopping_patience": cfg.early_stopping_patience,
                "seed": cfg.seed,
            },
            reinit=True,
        )

    for test_year in years:
        logger.info(f"  Fold: test_year = {test_year}")
        train_df = df_main[df_main['year'] != test_year].copy()
        test_df = df_main[df_main['year'] == test_year].copy()

        if df_aug is not None and cfg.ablation_conditions[0]['use_aug']:
            aug_train = df_aug[df_aug['fold_year'] != test_year].copy()
            train_df = pd.concat([train_df, aug_train], ignore_index=True)
            logger.debug(f"    Added {len(aug_train)} augmented images to training set")

        train_transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        val_transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_dataset = FloodDataset(train_df, cfg, transform=train_transform)
        test_dataset = FloodDataset(test_df, cfg, transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False,
                                 num_workers=cfg.num_workers, pin_memory=True)

        num_classes = len(train_dataset.classes)
        idx_to_class = train_dataset.idx_to_class

        model = get_model(model_name, num_classes, cfg.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.lr_min)

        best_acc = 0.0
        patience_counter = 0
        best_model_state = None

        for epoch in range(1, cfg.num_epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer,
                cfg.device, epoch, verbose=cfg.verbose
            )
            test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, cfg.device)
            scheduler.step()

            logger.info(
                f"    Epoch {epoch}/{cfg.num_epochs} — "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                f"Val Loss: {test_loss:.4f} Acc: {test_acc:.2f}%"
            )

            # Log per-epoch metrics to WandB
            if run is not None:
                run.log({
                    f"fold_{test_year}/train_loss": train_loss,
                    f"fold_{test_year}/train_acc": train_acc,
                    f"fold_{test_year}/val_loss": test_loss,
                    f"fold_{test_year}/val_acc": test_acc,
                    f"fold_{test_year}/epoch": epoch,
                })

            if test_acc > best_acc:
                best_acc = test_acc
                patience_counter = 0
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    logger.info(f"    Early stopping at epoch {epoch}")
                    break

        # Evaluate best model on test fold
        model.load_state_dict(best_model_state)
        _, test_acc, preds, targets = evaluate(model, test_loader, criterion, cfg.device)
        fold_f1 = f1_score(targets, preds, average='weighted')

        logger.info(
            f"    Final test accuracy for year {test_year}: {test_acc:.2f}% | F1: {fold_f1:.4f}"
        )

        # Log per-fold summary metrics
        if run is not None:
            run.log({
                f"fold_{test_year}/best_val_acc": test_acc,
                f"fold_{test_year}/best_val_f1": fold_f1,
            })

        results[test_year] = {
            'accuracy': test_acc,
            'f1': fold_f1,
            'predictions': preds,
            'targets': targets,
            'idx_to_class': idx_to_class,
        }

        # -----------------------------------------------
        # Save predictions for this fold to CSV
        # -----------------------------------------------
        pred_labels = [idx_to_class[int(p)] for p in preds]
        true_labels = [idx_to_class[int(t)] for t in targets]
        pred_df = pd.DataFrame({
            'year': test_year,
            'true_label': true_labels,
            'predicted_label': pred_labels,
        })
        safe_model_label = model_label.replace('/', '_').replace(' ', '_')
        pred_path = Path(cfg.predictions_dir) / f"{safe_model_label}_year{test_year}.csv"
        pred_df.to_csv(pred_path, index=False)
        logger.info(f"    Saved predictions → {pred_path}")

    # Overall metrics across all folds
    all_preds = np.concatenate([res['predictions'] for res in results.values()])
    all_targets = np.concatenate([res['targets'] for res in results.values()])
    overall_acc = accuracy_score(all_targets, all_preds)
    overall_f1 = f1_score(all_targets, all_preds, average='weighted')

    logger.info(
        f"Overall LOYO — {model_label}: "
        f"Accuracy: {overall_acc*100:.2f}%, F1: {overall_f1:.4f}"
    )

    # Log overall summary and finish run
    if run is not None:
        run.summary["overall_accuracy"] = overall_acc * 100
        run.summary["overall_f1"] = overall_f1
        # Also log a per-fold accuracy table
        fold_table = wandb.Table(
            columns=["year", "accuracy", "f1"],
            data=[[yr, res['accuracy'], res['f1']] for yr, res in results.items()]
        )
        run.log({"loyo_fold_results": fold_table})
        run.finish()

    return overall_acc, overall_f1


# ------------------------------
# Ablation study
# ------------------------------
def run_ablation(cfg: Config, df_main: pd.DataFrame, df_aug: Optional[pd.DataFrame]):
    logger.info("Starting ablation study")
    results = {}
    model_name = "resnet50.a1_in1k"
    model_label = "ResNet-50"

    # One WandB run for the whole ablation
    run = None
    if cfg.use_wandb:
        run = wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity,
            name="ablation_study",
            config={
                "model_name": model_name,
                "image_size": cfg.image_size,
                "batch_size": cfg.batch_size,
                "num_epochs": cfg.num_epochs,
                "lr": cfg.lr,
                "seed": cfg.seed,
            },
            reinit=True,
        )

    for condition in cfg.ablation_conditions:
        logger.info(f"Running condition: {condition['name']}")
        use_aug = condition['use_aug']
        extra_transforms = condition['extra_transforms']

        years = sorted(df_main['year'].unique())
        test_year = years[-1]
        train_df = df_main[df_main['year'] != test_year].copy()
        test_df = df_main[df_main['year'] == test_year].copy()

        if use_aug and df_aug is not None:
            train_df = pd.concat([train_df, df_aug], ignore_index=True)
            logger.debug(f"    Added {len(df_aug)} augmented images to training set")

        base_transform = [transforms.Resize((cfg.image_size, cfg.image_size))]
        if "standard" in extra_transforms:
            base_transform.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ])
        train_transform = transforms.Compose(base_transform + [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        val_transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        train_dataset = FloodDataset(train_df, cfg, transform=train_transform)
        test_dataset = FloodDataset(test_df, cfg, transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False,
                                 num_workers=cfg.num_workers, pin_memory=True)

        num_classes = len(train_dataset.classes)
        model = get_model(model_name, num_classes, cfg.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=cfg.lr_min)

        best_acc = 0.0
        patience_counter = 0
        best_model_state = None

        for epoch in range(1, cfg.num_epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer,
                cfg.device, epoch, verbose=cfg.verbose
            )
            test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, cfg.device)
            scheduler.step()

            if run is not None:
                run.log({
                    f"{condition['name']}/train_loss": train_loss,
                    f"{condition['name']}/train_acc": train_acc,
                    f"{condition['name']}/val_loss": test_loss,
                    f"{condition['name']}/val_acc": test_acc,
                    f"{condition['name']}/epoch": epoch,
                })

            if test_acc > best_acc:
                best_acc = test_acc
                patience_counter = 0
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= cfg.early_stopping_patience:
                    break

        results[condition['name']] = best_acc
        logger.info(f"  Condition {condition['name']} best validation accuracy: {best_acc:.2f}%")

    logger.info("Ablation results:")
    for cond, acc in results.items():
        logger.info(f"  {cond}: {acc:.2f}%")

    if run is not None:
        ablation_table = wandb.Table(
            columns=["condition", "best_val_accuracy"],
            data=[[cond, acc] for cond, acc in results.items()]
        )
        run.log({"ablation_results": ablation_table})
        for cond, acc in results.items():
            run.summary[f"ablation/{cond}_best_acc"] = acc
        run.finish()

    return results


# ------------------------------
# EDA visualizations (optional)
# ------------------------------
def run_eda(cfg: Config, df_main: pd.DataFrame):
    logger.info("Generating EDA plots")
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    class_counts = df_main[cfg.col_label].value_counts().sort_index()
    axes[0].bar(class_counts.index.astype(str), class_counts.values, color="steelblue")
    axes[0].set_title("Overall class distribution")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    for i, v in enumerate(class_counts.values):
        axes[0].text(i, v + 1, str(v), ha="center", fontsize=9)

    pivot = df_main.groupby(["year", cfg.col_label]).size().unstack(fill_value=0)
    pivot.plot(kind="bar", ax=axes[1], colormap="tab10")
    axes[1].set_title("Class distribution per year")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Count")
    axes[1].legend(title="Class", bbox_to_anchor=(1.01, 1))
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(output_dir / "eda_class_distribution.png", dpi=120, bbox_inches="tight")
    logger.info(f"Saved EDA plot to {output_dir / 'eda_class_distribution.png'}")
    plt.close()

    CLASSES = sorted(df_main[cfg.col_label].unique())
    N_SAMPLES = 4
    fig, axes = plt.subplots(len(CLASSES), N_SAMPLES, figsize=(N_SAMPLES * 3, len(CLASSES) * 3))
    if len(CLASSES) == 1:
        axes = [axes]

    for row, cls in enumerate(CLASSES):
        samples = df_main[df_main[cfg.col_label] == cls].sample(
            min(N_SAMPLES, len(df_main[df_main[cfg.col_label] == cls])),
            random_state=cfg.seed
        )
        for col, (_, row_data) in enumerate(samples.iterrows()):
            fpath = row_data[cfg.col_filepath]
            try:
                img = Image.open(fpath).convert("RGB")
                axes[row][col].imshow(img)
            except Exception:
                axes[row][col].text(0.5, 0.5, "Not found", ha="center", va="center")
            axes[row][col].axis("off")
            if col == 0:
                axes[row][col].set_ylabel(f"Class {cls}", fontsize=11)

    plt.suptitle("Sample images per class", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "eda_samples.png", dpi=100, bbox_inches="tight")
    logger.info(f"Saved sample images to {output_dir / 'eda_samples.png'}")
    plt.close()


# ------------------------------
# Main
# ------------------------------
def main():
    parser = argparse.ArgumentParser(description="Flood Image Classification Training")
    # Paths
    parser.add_argument("--csv_path", type=str, required=True,
                        help="Path to main annotations CSV")
    parser.add_argument("--augmented_csv_path", type=str, default=None,
                        help="Path to augmented CSV (optional)")
    parser.add_argument("--image_base_dir", type=str, default="",
                        help="Base directory to prepend to relative image paths in CSV")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Output directory for results and plots")
    parser.add_argument("--predictions_dir", type=str, default="./predictions",
                        help="Directory where per-fold prediction CSVs are saved")

    # CSV column names
    parser.add_argument("--col_filepath", type=str, default="path",
                        help="Column name for image file path")
    parser.add_argument("--col_date", type=str, default="datetime",
                        help="Column name for datetime")
    parser.add_argument("--col_label", type=str, default="level",
                        help="Column name for label")

    # Training hyperparameters
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_min", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--early_stopping_patience", type=int, default=7)

    # Models
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated list of timm model names to use (default all five).")
    # Ablation
    parser.add_argument("--skip_ablation", action="store_true",
                        help="Skip ablation study")
    # WandB — enabled by default; pass --no_wandb to disable
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable Weights & Biases logging (enabled by default when WANDB_API_KEY is set)")
    parser.add_argument("--wandb_project", type=str, default="flood-classification",
                        help="WandB project name")
    parser.add_argument("--wandb_entity", type=str, default="",
                        help="WandB entity/username")
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", type=str, default="all",
                        choices=["eda", "train", "ablation", "all"],
                        help="Which stage to run")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()
    cfg = Config(args)

    # WandB login from .env / environment
    if cfg.use_wandb:
        cfg.use_wandb = setup_wandb()

    set_seed(cfg.seed)
    logger.info(f"Configuration: {cfg}")
    logger.info(f"Device: {cfg.device}")
    logger.info(f"WandB enabled: {cfg.use_wandb}")
    logger.info(f"Predictions will be saved to: {cfg.predictions_dir}")

    # Load data
    df_main = load_csv(cfg)
    df_aug = load_augmented_csv(cfg)

    # EDA
    if cfg.stage in ["eda", "all"]:
        run_eda(cfg, df_main)

    # LOYO for each model
    if cfg.stage in ["train", "all"]:
        all_results = {}
        for model_name, model_label in cfg.models.items():
            logger.info(f"===== Training model: {model_label} =====")
            acc, f1 = run_loyo(cfg, df_main, df_aug, model_name, model_label)
            all_results[model_label] = {'accuracy': acc, 'f1': f1}

        logger.info("\n" + "=" * 50)
        logger.info("Final LOYO Results Summary:")
        logger.info(f"{'Model':<25} {'Accuracy (%)':<15} {'F1 Score':<10}")
        for name, res in all_results.items():
            logger.info(f"{name:<25} {res['accuracy']*100:>14.2f} {res['f1']:>10.4f}")
        logger.info("=" * 50)

        # Log the cross-model summary to a final WandB run
        if cfg.use_wandb:
            summary_run = wandb.init(
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                name="loyo_summary",
                reinit=True,
            )
            summary_table = wandb.Table(
                columns=["model", "accuracy_pct", "f1"],
                data=[[n, r['accuracy'] * 100, r['f1']] for n, r in all_results.items()]
            )
            summary_run.log({"loyo_model_comparison": summary_table})
            summary_run.finish()

    # Ablation study
    if not args.skip_ablation and cfg.stage in ["ablation", "all"]:
        run_ablation(cfg, df_main, df_aug)

    logger.info("Script finished successfully.")


if __name__ == "__main__":
    main()