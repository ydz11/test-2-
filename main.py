import json
from itertools import product as grid_product
from pathlib import Path
import pandas as pd
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data_utils import (
    build_train_uir,
    filter_user_interactions,
    get_num_users_items,
    load_ratings,
    ratio_split_with_eval_neg,
    reindex_ids,
)
from dataset import RatingTrainDataset, SasRecTrainDataset
from evaluate import build_eval_candidates, evaluate_model
from mf_model import MF
from ncf_model import NCF
from neighbor_aware_model import NeighborAware
from neighbor_retrieval import build_neighbor_dicts
from pretrain_sasrec import pretrain_sasrec
from sasrec_ncf import SASRecNCF

DATA_PATH = "ml-1m/ratings.dat"
OUTPUT_DIR = Path("outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_BATCH_SIZE = 256
TRAIN_EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 10
SASREC_MAXLEN = 300
SASREC_EPOCHS = 40
SASREC_BATCH_SIZE = 128
TOP_K = 10
EVAL_KS = [5, 10, 20]
NUM_NEG_EVAL = 99
RATING_THRESHOLD = 4
MAX_HISTORY_LEN = 300
MIN_USER_INTERACTIONS = 10
MIN_ITEM_INTERACTIONS = 5
BASELINE_CONFIG = {
    "factor": 16,
    "lr": 1e-4,
    "dropout": 0.2,
    "sasrec_num_neg": 5,
    "neighbor_k": 10,
    "num_layers": 2,
}

PROPOSED_GRID = {
    "factor": [8, 16],
    "lr": [1e-4],
    "dropout": [0.2, 0.3],
    "sasrec_num_neg": [5],
    "neighbor_k": [5, 10],
    "num_layers": [2],
}


def train_rating_model(
    model,
    train_dataset,
    valid_rating_dataset,
    valid_df,
    valid_candidates_dict,
    model_name,
    lr=LR,
):
    model = model.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
    )
    loss_fn = torch.nn.MSELoss()

    best_val_mse = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True
    )

    valid_rating_loader = DataLoader(
        valid_rating_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=False
    )

    for epoch in range(1, TRAIN_EPOCHS + 1):
        # -------------------
        # Training phase
        # -------------------
        model.train()
        train_mse_values = []

        for user, item, rating in train_loader:
            user = user.to(DEVICE)
            item = item.to(DEVICE)
            rating = rating.to(DEVICE).view(-1)

            pred = model(user, item).view(-1)

            mse = loss_fn(pred, rating)

            optimizer.zero_grad()
            mse.backward()

            # Gradient clipping (stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            train_mse_values.append(mse.item())

        train_mse = float(np.mean(train_mse_values))

        # -------------------
        # Validation phase (MSE)
        # -------------------
        model.eval()
        val_mse_values = []

        with torch.no_grad():
            for u, i, r in valid_rating_loader:
                u = u.to(DEVICE)
                i = i.to(DEVICE)
                r = r.to(DEVICE).view(-1)

                pred = model(u, i).view(-1)
                val_mse_values.append(loss_fn(pred, r).item())

        val_mse = float(np.mean(val_mse_values))

        # -------------------
        # Ranking evaluation (monitoring only)
        # -------------------
        valid_metrics = evaluate_model(
            model,
            valid_candidates_dict,
            valid_df,
            EVAL_KS,
            DEVICE,
            debug=(epoch == 1),
        )

        main_hr = valid_metrics[TOP_K]["hr"]
        main_ndcg = valid_metrics[TOP_K]["ndcg"]

        print(
            f"[{model_name}] epoch={epoch:02d} | "
            f"train_mse={train_mse:.4f} | "
            f"valid_mse={val_mse:.4f}  |"
            f"HR@{TOP_K}={main_hr:.4f} | "
            f"NDCG@{TOP_K}={main_ndcg:.4f}"
        )

        # -------------------
        # Model selection (based on MSE)
        # -------------------
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1

            if no_improve >= PATIENCE:
                print(
                    f"[{model_name}] Early stopping at epoch {epoch} "
                    f"(best_epoch={best_epoch}, best_val_mse={best_val_mse:.4f})"
                )
                break

    # -------------------
    # Restore best model
    # -------------------
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_mse


def plot_results(results, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    factors = sorted(results.keys())
    model_names = sorted({name for factor in factors for name in results[factor].keys()})

    plt.figure(figsize=(8, 5))
    for name in model_names:
        x = [f for f in factors if name in results[f]]
        y = [results[f][name]["ndcg"] for f in x]
        plt.plot(x, y, marker="o", label=name)
    plt.xlabel("Factor")
    plt.ylabel(f"NDCG@{TOP_K}")
    plt.title("NDCG Comparison across Factors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "ndcg_compare.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    for name in model_names:
        x = [f for f in factors if name in results[f]]
        y = [results[f][name]["hr"] for f in x]
        plt.plot(x, y, marker="o", label=name)
    plt.xlabel("Factor")
    plt.ylabel(f"HR@{TOP_K}")
    plt.title("HR Comparison across Factors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "hr_compare.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    for name in model_names:
        x = [f for f in factors if name in results[f]]
        y = [results[f][name]["mse"] for f in x]
        plt.plot(x, y, marker="o", label=name)
    plt.xlabel("Factor")
    plt.ylabel("Validation MSE")
    plt.title("Validation MSE Comparison across Factors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "mse_compare.png", dpi=200)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Using device: {DEVICE}")
    df = load_ratings(DATA_PATH)
    print(f"Raw data: {len(df)} interactions, {df['user_id'].nunique()} users, {df['item_id'].nunique()} items")
    
    avg_inter = df.groupby("user_id").size().mean()
    min_inter = df.groupby("user_id").size().min()
    max_inter = df.groupby("user_id").size().max()
    print(f"Avg interactions per user: {avg_inter:.1f}, min: {min_inter}, max: {max_inter}")
    
    
    df = filter_user_interactions(df, min_user_interactions=MIN_USER_INTERACTIONS, max_user_interactions=MAX_HISTORY_LEN)
    print(f"After filtering: {len(df)} interactions, {df['user_id'].nunique()} users, {df['item_id'].nunique()} items")

    df = reindex_ids(df)
    n_users, n_items = get_num_users_items(df)
    print(f"After reindexing: n_users={n_users}, n_items={n_items}")
    train_df, valid_pos_df, valid_neg_df, test_pos_df, test_neg_df = ratio_split_with_eval_neg(df, rating_threshold=RATING_THRESHOLD)
    print(f"Split: #train={len(train_df)}, #valid_pos={len(valid_pos_df)}, #valid_neg={len(valid_neg_df)}, #test_pos={len(test_pos_df)}, #test_neg={len(test_neg_df)}")
    
    valid_df=pd.concat([valid_pos_df, valid_neg_df], ignore_index=True)
    test_df=pd.concat([test_pos_df, test_neg_df], ignore_index=True)
    
    


    train_uir = build_train_uir(train_df)
    train_dataset = RatingTrainDataset(train_df)
    valid_rating_dataset = RatingTrainDataset(valid_df)
    user_history = {}
    for user_id, group in train_df.groupby("user_id"):
        user_history[int(user_id)] = group.sort_values("timestamp").tail(SASREC_MAXLEN)["item_id"].astype(int).tolist()

    print("\n--- Step 1: Computing neighbors ---")
    max_neighbor_k = max([BASELINE_CONFIG["neighbor_k"]] + PROPOSED_GRID["neighbor_k"])
    user_neighbors, item_neighbors = build_neighbor_dicts(
        train_uir=train_uir,
        n_users=n_users,
        n_items=n_items,
        k=max_neighbor_k,
        max_history_len=MAX_HISTORY_LEN,
    )

    valid_uir = valid_df[["user_id", "item_id", "rating"]].to_numpy(dtype=np.float64)
    test_uir = test_df[["user_id", "item_id", "rating"]].to_numpy(dtype=np.float64)
    print("valid_neg_df size:", len(valid_neg_df))
    print("test_neg_df size:", len(test_neg_df))
    print("rating stats:", valid_neg_df["rating"].describe())
    print("num rating < 3:", (valid_neg_df["rating"] < 3).sum())

    valid_usr_2_candidates = build_eval_candidates(
        valid_uir, valid_neg_df, num_neg=NUM_NEG_EVAL, seed=42
    )
    test_usr_2_candidates = build_eval_candidates(
        test_uir, test_neg_df, num_neg=NUM_NEG_EVAL, seed=43
    )

    all_tuning_results = []
    best_per_model = {}

    print(f"\n{'=' * 60}")
    print("Training baseline models with paper hyperparameters")
    print(f"{'=' * 60}")

    baseline_sasrec_train_dataset = SasRecTrainDataset(
        user_history=user_history,
        n_users=n_users,
        n_items=n_items,
        max_len=SASREC_MAXLEN,
        sasrec_num_neg=BASELINE_CONFIG["sasrec_num_neg"],
        seed=42,
    )
    user_emb, item_emb = pretrain_sasrec(
        train_dataset=baseline_sasrec_train_dataset,
        user_history=user_history,
        n_users=n_users,
        n_items=n_items,
        device=DEVICE,
        hidden_units=BASELINE_CONFIG["factor"],
        max_len=SASREC_MAXLEN,
        num_blocks=2,
        num_heads=1,
        dropout_rate=0.2,
        batch_size=SASREC_BATCH_SIZE,
        lr=1e-3,
        epochs=SASREC_EPOCHS,
    )

    for name in ["MF", "NCF", "SASRec-NCF"]:
        if name == "MF":
            model = MF(
                n_users,
                n_items,
                embedding_dim=BASELINE_CONFIG["factor"]
            )
        elif name == "NCF":
            model = NCF(
                n_users,
                n_items,
                factor_num=BASELINE_CONFIG["factor"],
                num_layers=BASELINE_CONFIG["num_layers"],
                dropout=BASELINE_CONFIG["dropout"],
            )
        else:
            model = SASRecNCF(
                user_emb,
                item_emb,
                hidden_dims=[
                    BASELINE_CONFIG["factor"] * 2,
                    BASELINE_CONFIG["factor"],
                ],
                freeze_pretrained=False,
            )

        print("\n" + "=" * 80)
        print(f"Training Model: {name} | paper hyperparameters")
        print("=" * 80)

        trained_model, val_mse = train_rating_model(
            model,
            train_dataset,
            valid_rating_dataset,
            valid_df,
            valid_usr_2_candidates,
            name,
            lr=BASELINE_CONFIG["lr"]
        )

        valid_metrics = evaluate_model(
            trained_model,
            valid_usr_2_candidates,
            pd.concat([valid_df, test_df], ignore_index=True),
            EVAL_KS,
            DEVICE,
            debug=True
        )

        test_metrics = evaluate_model(
            trained_model,
            test_usr_2_candidates,
            pd.concat([valid_df, test_df], ignore_index=True),
            EVAL_KS,
            DEVICE,
            debug=True
        )

        valid_hr = valid_metrics[TOP_K]["hr"]
        valid_ndcg = valid_metrics[TOP_K]["ndcg"]
        test_hr = test_metrics[TOP_K]["hr"]
        test_ndcg = test_metrics[TOP_K]["ndcg"]

        result_row = {
            "config_idx": 0,
            "model": name,
            "search_type": "paper_setting",
            **BASELINE_CONFIG,
            "valid_mse": val_mse,
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
            "valid_hr": valid_hr,
            "valid_ndcg": valid_ndcg,
            "test_hr": test_hr,
            "test_ndcg": test_ndcg,
        }

        all_tuning_results.append(result_row)
        best_per_model[name] = result_row.copy()

        print("\n[Validation]")
        print(f"  MSE        : {val_mse:.6f}")
        print(f"  HR@{TOP_K:<2}     : {valid_hr:.4f}")
        print(f"  NDCG@{TOP_K:<2}   : {valid_ndcg:.4f}")

        print("\n[Test]")
        print(f"  HR@{TOP_K:<2}     : {test_hr:.4f}")
        print(f"  NDCG@{TOP_K:<2}   : {test_ndcg:.4f}")

        print("\n[Multi-K Validation]")
        for k in EVAL_KS:
            print(f"  K={k}: HR={valid_metrics[k]['hr']:.4f}, NDCG={valid_metrics[k]['ndcg']:.4f}")

        print("\n[Multi-K Test]")
        for k in EVAL_KS:
            print(f"  K={k}: HR={test_metrics[k]['hr']:.4f}, NDCG={test_metrics[k]['ndcg']:.4f}")
        print("=" * 80)

    grid_keys = list(PROPOSED_GRID.keys())
    grid_values = list(PROPOSED_GRID.values())
    total_configs = np.prod([len(v) for v in grid_values])
    print(f"\n{'=' * 60}")
    print(f"GridSearch for our models only: {total_configs} total configurations")
    print(f"{'=' * 60}")

    for config_idx, combo in enumerate(grid_product(*grid_values), start=1):
        config = dict(zip(grid_keys, combo))
        config["search_type"] = "grid_search"
        print(f"\n{'=' * 60}")
        print(f"[Config {config_idx}/{total_configs}] {config}")
        print(f"{'=' * 60}")
        print(f"\n--- Step 2: Pretraining SASRec (dim={config['factor']}, sasrec_num_neg={config['sasrec_num_neg']}) ---")

        sasrec_train_dataset = SasRecTrainDataset(
            user_history=user_history,
            n_users=n_users,
            n_items=n_items,
            max_len=SASREC_MAXLEN,
            sasrec_num_neg=config["sasrec_num_neg"],
            seed=42,
        )
        user_emb, item_emb = pretrain_sasrec(
            train_dataset=sasrec_train_dataset,
            user_history=user_history,
            n_users=n_users,
            n_items=n_items,
            device=DEVICE,
            hidden_units=config["factor"],
            max_len=SASREC_MAXLEN,
            num_blocks=2,
            num_heads=1,
            dropout_rate=0.2,
            batch_size=SASREC_BATCH_SIZE,
            lr=1e-3,
            epochs=SASREC_EPOCHS,
        )

        model = NeighborAware(
            user_emb, item_emb, user_neighbors, item_neighbors, n_users, n_items,
            k=config["neighbor_k"], freeze_pretrained=False,
            dropout=config["dropout"], num_layers=config["num_layers"]
        )

        print("\n" + "=" * 80)
        print(f"Training Model: NeighborAware | Config #{config_idx}")
        print("=" * 80)

        trained_model, val_mse = train_rating_model(
            model,
            train_dataset,
            valid_rating_dataset,
            valid_df,
            valid_usr_2_candidates,
            f"NeighborAware-cfg{config_idx}",
            lr=config["lr"]
        )

        valid_metrics = evaluate_model(
            trained_model,
            valid_usr_2_candidates,
            pd.concat([valid_df, test_df], ignore_index=True),
            EVAL_KS,
            DEVICE,
            debug=True
        )

        test_metrics = evaluate_model(
            trained_model,
            test_usr_2_candidates,
            pd.concat([valid_df, test_df], ignore_index=True),
            EVAL_KS,
            DEVICE,
            debug=True
        )

        valid_hr = valid_metrics[TOP_K]["hr"]
        valid_ndcg = valid_metrics[TOP_K]["ndcg"]
        test_hr = test_metrics[TOP_K]["hr"]
        test_ndcg = test_metrics[TOP_K]["ndcg"]

        result_row = {
            "config_idx": config_idx,
            "model": "NeighborAware",
            **config,
            "valid_mse": val_mse,
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
            "valid_hr": valid_hr,
            "valid_ndcg": valid_ndcg,
            "test_hr": test_hr,
            "test_ndcg": test_ndcg,
        }

        all_tuning_results.append(result_row)

        if (
            "NeighborAware" not in best_per_model
            or val_mse < best_per_model["NeighborAware"]["valid_mse"]
        ):
            best_per_model["NeighborAware"] = result_row.copy()

        print("\n[Validation]")
        print(f"  MSE        : {val_mse:.6f}")
        print(f"  HR@{TOP_K:<2}     : {valid_hr:.4f}")
        print(f"  NDCG@{TOP_K:<2}   : {valid_ndcg:.4f}")

        print("\n[Test]")
        print(f"  HR@{TOP_K:<2}     : {test_hr:.4f}")
        print(f"  NDCG@{TOP_K:<2}   : {test_ndcg:.4f}")

        print("\n[Multi-K Validation]")
        for k in EVAL_KS:
            print(f"  K={k}: HR={valid_metrics[k]['hr']:.4f}, NDCG={valid_metrics[k]['ndcg']:.4f}")

        print("\n[Multi-K Test]")
        for k in EVAL_KS:
            print(f"  K={k}: HR={test_metrics[k]['hr']:.4f}, NDCG={test_metrics[k]['ndcg']:.4f}")
        print("=" * 80)

        with open(OUTPUT_DIR / "gridsearch_all_results.json", "w", encoding="utf-8") as f:
            json.dump(all_tuning_results, f, indent=2)
    with open(OUTPUT_DIR / "gridsearch_best_per_model.json", "w", encoding="utf-8") as f:
        json.dump(best_per_model, f, indent=2)

    all_results = {}
    for row in all_tuning_results:
        factor = row["factor"]
        name = row["model"]
        all_results.setdefault(factor, {})
        if name not in all_results[factor] or row["valid_mse"] < all_results[factor][name]["mse"]:
            all_results[factor][name] = {
                "hr": row["test_hr"],
                "ndcg": row["test_ndcg"],
                "mse": row["valid_mse"],
            }
    with open(OUTPUT_DIR / "results_by_factor.json", "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2)
    if all_results:
        plot_results(all_results, OUTPUT_DIR)

    print(f"\nGridSearch complete. All {len(all_tuning_results)} results saved to {OUTPUT_DIR}")
    print("\n" + "=" * 80)
    print("BEST CONFIG PER MODEL")
    print("=" * 80)

    for name, best in best_per_model.items():
        print(f"\n{name}")
        print("-" * 80)

        print("Config")
        print(f"  Config ID     : {best['config_idx']}")
        print(f"  Search Type   : {best['search_type']}")
        print(f"  Factor        : {best['factor']}")
        print(f"  Learning Rate : {best['lr']}")
        if best["search_type"] == "grid_search":
            print(f"  Dropout       : {best['dropout']}")
            print(f"  SASRec Neg    : {best['sasrec_num_neg']}")
            print(f"  Neighbor K    : {best['neighbor_k']}")
            print(f"  Num Layers    : {best['num_layers']}")
        else:
            print("  Setting       : original paper hyperparameters")

        print("\nValidation")
        print(f"  MSE           : {best['valid_mse']:.4f}")
        print(f"  HR@10         : {best['valid_hr']:.4f}")
        print(f"  NDCG@10       : {best['valid_ndcg']:.4f}")

        print("\nTest")
        print(f"  HR@10         : {best['test_hr']:.4f}")
        print(f"  NDCG@10       : {best['test_ndcg']:.4f}")

        print("\nDetailed Metrics")
        print(f"{'K':<6}{'Valid HR':<12}{'Valid NDCG':<15}{'Test HR':<12}{'Test NDCG':<15}")

        for k in [5, 10, 20]:
            vm = best['valid_metrics'][k]
            tm = best['test_metrics'][k]

            print(
                f"{k:<6}"
                f"{vm['hr']:<12.4f}"
                f"{vm['ndcg']:<15.4f}"
                f"{tm['hr']:<12.4f}"
                f"{tm['ndcg']:<15.4f}"
            )

    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

