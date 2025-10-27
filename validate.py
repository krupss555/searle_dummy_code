# validate.py (complete updated version)
import json
import pickle
from argparse import ArgumentParser
from typing import List, Dict, Tuple

import inspect
import clip
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from clip.model import CLIP
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_utils import collate_fn, PROJECT_ROOT, targetpad_transform
from datasets import FashionIQDataset, CIRRDataset, CIRCODataset
from encode_with_pseudo_tokens import encode_with_pseudo_tokens
from phi import Phi, create_phi
from utils import extract_image_features, device

torch.multiprocessing.set_sharing_strategy('file_system')


# === START: UPDATED FUNCTION ===
@torch.no_grad()
def extract_pseudo_tokens_with_phi(clip_model: CLIP, phi: nn.Module, dataset: Dataset):
    """
    FIXED: Return raw multi-tokens WITHOUT averaging!
    """
    data_loader = DataLoader(
        dataset=dataset, 
        batch_size=32, 
        num_workers=10, 
        pin_memory=False,
        collate_fn=collate_fn,
        shuffle=False
    )
    predicted_tokens = []
    names_list = []
    
    print(f"Extracting tokens using {phi.__class__.__name__}")
    
    for batch in tqdm(data_loader):
        images = batch.get('reference_image')
        names = batch.get('reference_name')
        
        if images is None:
            images = batch.get('image')
        if names is None:
            names = batch.get('image_name')

        images = images.to(device)
        image_features = clip_model.encode_image(images)
        
        batch_predicted_tokens = phi(image_features)
                
        # === CRITICAL: DO NOT AVERAGE - Keep multi-tokens as is! ===
        # If single token: [B, D]
        # If multi-token: [B, K, D] ← KEEP THIS SHAPE!
                
        predicted_tokens.append(batch_predicted_tokens.cpu())
        names_list.extend(names)

    # Stack tokens
    if not predicted_tokens:
        return torch.empty(0), []
        
    if predicted_tokens[0].dim() == 2:  # Single token
        predicted_tokens = torch.vstack(predicted_tokens)  # [N, D]
    else:  # Multi-token
        predicted_tokens = torch.cat(predicted_tokens, dim=0)  # [N, K, D]
        
    return predicted_tokens, names_list
# === END: UPDATED FUNCTION ===


# ======================= CIRR FUNCTIONS =======================

@torch.no_grad()
def cirr_compute_val_metrics(relative_val_dataset: Dataset, clip_model: CLIP, 
                             index_features: torch.Tensor, index_names: List[str],
                             ref_names_list: List[str], pseudo_tokens: torch.Tensor) -> Dict[str, float]:
    """
    Compute validation metrics on CIRR dataset.
    Compatible with both single-token and multi-token phi outputs.
    """
    # Determine number of tokens
    num_tokens = 1
    if pseudo_tokens.dim() == 3:
        num_tokens = pseudo_tokens.size(1)
    
    # Create mapping from reference name to pseudo token
    ref_name_to_token = {name: token for name, token in zip(ref_names_list, pseudo_tokens)}
    
    # Move index features to device
    index_features = index_features.to(device).float()
    index_features = F.normalize(index_features, dim=-1)
    
    # Create data loader
    relative_val_loader = DataLoader(
        dataset=relative_val_dataset, 
        batch_size=32, 
        num_workers=10,
        pin_memory=False, 
        collate_fn=collate_fn, 
        shuffle=False
    )
    
    # Storage for predictions
    all_predicted_features = []
    all_target_names = []
    all_group_members = []
    
    for batch in tqdm(relative_val_loader, desc="Computing CIRR metrics"):
        reference_names = batch['reference_name']
        target_names = batch['target_name']
        relative_captions = batch['relative_caption']
        group_members = batch.get('group_members', [[] for _ in range(len(reference_names))])
        
        # Get tokens for this batch
        batch_tokens_list = []
        valid_indices = []
        for i, name in enumerate(reference_names):
            if name in ref_name_to_token:
                batch_tokens_list.append(ref_name_to_token[name])
                valid_indices.append(i)
        
        if not valid_indices:
            continue
        
        batch_tokens = torch.stack(batch_tokens_list).to(device)
        
        # Filter batch data to valid indices
        target_names = [target_names[i] for i in valid_indices]
        relative_captions = [relative_captions[i] for i in valid_indices]
        group_members = [group_members[i] for i in valid_indices]
        
        # Create input captions with placeholder
        placeholder = " ".join(["$"] * num_tokens)
        input_captions = [f"a photo of {placeholder} that {caption}" for caption in relative_captions]
        tokenized_input_captions = clip.tokenize(input_captions, context_length=77).to(device)
        
        # Encode with pseudo tokens
        composed_features = encode_with_pseudo_tokens(clip_model, tokenized_input_captions, batch_tokens, num_tokens)
        predicted_features = F.normalize(composed_features)
        
        all_predicted_features.append(predicted_features.cpu())
        all_target_names.extend(target_names)
        all_group_members.extend(group_members)
    
    # Concatenate all predictions
    all_predicted_features = torch.vstack(all_predicted_features).to(device)
    
    # Compute similarities
    similarity_matrix = all_predicted_features @ index_features.T
    
    # Compute metrics
    recall_at1 = []
    recall_at5 = []
    recall_at10 = []
    recall_at50 = []
    
    recall_subset_at1 = []
    recall_subset_at2 = []
    recall_subset_at3 = []
    
    for i in range(len(all_target_names)):
        target_name = all_target_names[i]
        group_member_names = all_group_members[i]
        
        # Get similarities for this query
        similarities = similarity_matrix[i]
        
        # Sort by similarity
        sorted_indices = torch.argsort(similarities, descending=True)
        sorted_names = [index_names[idx] for idx in sorted_indices.cpu().numpy()]
        
        # Standard recall metrics
        recall_at1.append(1 if target_name in sorted_names[:1] else 0)
        recall_at5.append(1 if target_name in sorted_names[:5] else 0)
        recall_at10.append(1 if target_name in sorted_names[:10] else 0)
        recall_at50.append(1 if target_name in sorted_names[:50] else 0)
        
        # Subset recall (only among group members)
        if len(group_member_names) > 0:
            # Filter to only group members
            group_similarities = []
            for name in group_member_names:
                if name in index_names:
                    idx = index_names.index(name)
                    group_similarities.append((similarities[idx].item(), name))
            
            # Sort group members by similarity
            group_similarities.sort(key=lambda x: x[0], reverse=True)
            group_sorted_names = [name for _, name in group_similarities]
            
            if len(group_sorted_names) >= 1:
                recall_subset_at1.append(1 if target_name in group_sorted_names[:1] else 0)
            if len(group_sorted_names) >= 2:
                recall_subset_at2.append(1 if target_name in group_sorted_names[:2] else 0)
            if len(group_sorted_names) >= 3:
                recall_subset_at3.append(1 if target_name in group_sorted_names[:3] else 0)
    
    # Compute final metrics
    metrics = {
        'cirr_recall_at1': np.mean(recall_at1) * 100,
        'cirr_recall_at5': np.mean(recall_at5) * 100,
        'cirr_recall_at10': np.mean(recall_at10) * 100,
        'cirr_recall_at50': np.mean(recall_at50) * 100,
    }
    
    if len(recall_subset_at1) > 0:
        metrics['cirr_recall_subset_at1'] = np.mean(recall_subset_at1) * 100
    if len(recall_subset_at2) > 0:
        metrics['cirr_recall_subset_at2'] = np.mean(recall_subset_at2) * 100
    if len(recall_subset_at3) > 0:
        metrics['cirr_recall_subset_at3'] = np.mean(recall_subset_at3) * 100
    
    return metrics


# ======================= CIRCO FUNCTIONS =======================

# === START: UPDATED FUNCTION ===
@torch.no_grad()
def circo_compute_val_metrics(relative_val_dataset: Dataset, clip_model: CLIP, index_features: torch.Tensor,
                              index_names: List[str], ref_names_list: List[str],
                              pseudo_tokens: torch.Tensor) -> Dict[str, float]:
    """
    FIXED: Use multi-tokens SEQUENTIALLY, not averaged!
    """
    # Determine number of tokens
    num_tokens = 1
    if pseudo_tokens.dim() == 3:
        num_tokens = pseudo_tokens.size(1)
    print(f"Using {num_tokens} pseudo-tokens for validation")
    
    ref_name_to_token = {name: token for name, token in zip(ref_names_list, pseudo_tokens)}

    ap_at5, ap_at10, ap_at25, ap_at50 = [], [], [], []
    recall_at5, recall_at10, recall_at25, recall_at50 = [], [], [], []

    index_features = index_features.to(device).float()
    index_features = F.normalize(index_features, dim=-1)

    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=32, num_workers=10,
                                     pin_memory=False, collate_fn=collate_fn, shuffle=False)

    for batch in tqdm(relative_val_loader, desc="CIRCO validation"):
        reference_names = batch['reference_name']
        target_names = batch['target_name']
        relative_captions = batch.get('relative_caption', None)
        gt_img_ids_batch = np.array(batch['gt_img_ids']).T.tolist()

        batch_tokens_list = []
        valid_indices = []
        for i, name in enumerate(reference_names):
            if name in ref_name_to_token:
                batch_tokens_list.append(ref_name_to_token[name])
                valid_indices.append(i)

        if not valid_indices:
            continue

        batch_tokens = torch.stack(batch_tokens_list).to(device) # [B, num_tokens, dim]

        target_names = [target_names[i] for i in valid_indices]
        if relative_captions is not None:
            relative_captions = [relative_captions[i] for i in valid_indices]
        else:
            relative_captions = [""] * len(valid_indices)

        gt_img_ids_batch = [gt_img_ids_batch[i] for i in valid_indices]

        # === CRITICAL FIX: Create prompts with multiple $ ===
        placeholders = " ".join(["$"] * num_tokens)
        input_captions = [f"a photo of {placeholders} that {caption}" for caption in relative_captions]
        tokenized_input_captions = clip.tokenize(input_captions, context_length=77).to(device)

        # Encode with pseudo tokens (tokens go to their respective $ positions)
        composed_features = encode_with_pseudo_tokens(
            clip_model, 
            tokenized_input_captions, 
            batch_tokens,
            num_tokens  # CRITICAL: pass num_tokens
        )
        predicted_features = F.normalize(composed_features)

        for i in range(len(predicted_features)):
            predicted_feature = predicted_features[i]
            target_name = target_names[i]
            gt_img_ids = np.array(gt_img_ids_batch[i])
            gt_img_ids = gt_img_ids[gt_img_ids != '']

            similarity = predicted_feature @ index_features.T
            sorted_indices = torch.topk(similarity, dim=-1, k=50).indices.cpu()
            sorted_index_names = np.array(index_names)[sorted_indices]

            map_labels = torch.tensor(np.isin(sorted_index_names, gt_img_ids), dtype=torch.uint8)
            precisions = torch.cumsum(map_labels, dim=0) * map_labels
            precisions = precisions / torch.arange(1, map_labels.shape[0] + 1)

            ap_at5.append(float(torch.sum(precisions[:5]) / min(len(gt_img_ids), 5)))
            ap_at10.append(float(torch.sum(precisions[:10]) / min(len(gt_img_ids), 10)))
            ap_at25.append(float(torch.sum(precisions[:25]) / min(len(gt_img_ids), 25)))
            ap_at50.append(float(torch.sum(precisions[:50]) / min(len(gt_img_ids), 50)))
            
            # This logic is from the user's prompt
            single_gt_labels = torch.tensor(sorted_index_names == target_name)
            recall_at5.append(float(torch.sum(single_gt_labels[:5])))
            recall_at10.append(float(torch.sum(single_gt_labels[:10])))
            recall_at25.append(float(torch.sum(single_gt_labels[:25])))
            recall_at50.append(float(torch.sum(single_gt_labels[:50])))

    # Added this local function back from the original file
    def safe_mean(lst):
        return float(np.mean(lst)) * 100 if len(lst) > 0 else 0.0

    return {
        'circo_map_at5': safe_mean(ap_at5),
        'circo_map_at10': safe_mean(ap_at10),
        'circo_map_at25': safe_mean(ap_at25),
        'circo_map_at50': safe_mean(ap_at50),
        'circo_recall_at5': safe_mean(recall_at5),
        'circo_recall_at10': safe_mean(recall_at10),
        'circo_recall_at25': safe_mean(recall_at25),
        'circo_recall_at50': safe_mean(recall_at50),
    }
# === END: UPDATED FUNCTION ===


@torch.no_grad()
def circo_val_retrieval(dataset_path: str, clip_model_name: str, phi: nn.Module, preprocess: callable) -> Dict[str, float]:
    """
    Perform CIRCO validation retrieval.
    """
    clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
    clip_model = clip_model.float().eval().requires_grad_(False)

    classic_val_dataset = CIRCODataset(dataset_path, 'val', 'classic', preprocess)
    index_features, index_names = extract_image_features(classic_val_dataset, clip_model)
    relative_val_dataset = CIRCODataset(dataset_path, 'val', 'relative', preprocess)

    val_pseudo_tokens, val_ref_names_list = extract_pseudo_tokens_with_phi(
        clip_model, phi, relative_val_dataset
    )

    return circo_compute_val_metrics(
        relative_val_dataset, clip_model, index_features, index_names,
        val_ref_names_list, val_pseudo_tokens.to(device)
    )


# ======================= FASHIONIQ FUNCTIONS =======================

@torch.no_grad()
def fashioniq_val_retrieval(dataset_path: str, clip_model_name: str, phi: nn.Module, preprocess: callable) -> Dict[str, float]:
    """
    Perform FashionIQ validation retrieval.
    """
    clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
    clip_model = clip_model.float().eval().requires_grad_(False)
    
    results = {}
    
    # Determine number of tokens from phi output
    num_tokens = 1
    
    for dress_type in ['dress', 'shirt', 'toptee']:
        # Load datasets
        classic_val_dataset = FashionIQDataset(dataset_path, 'val', [dress_type], 'classic', preprocess)
        index_features, index_names = extract_image_features(classic_val_dataset, clip_model)
        
        relative_val_dataset = FashionIQDataset(dataset_path, 'val', [dress_type], 'relative', preprocess)
        
        # Extract pseudo tokens
        val_pseudo_tokens, val_ref_names_list = extract_pseudo_tokens_with_phi(
            clip_model, phi, relative_val_dataset
        )
        
        # Detect number of tokens
        if val_pseudo_tokens.dim() == 3:
            num_tokens = val_pseudo_tokens.size(1)
        
        # Compute metrics
        ref_name_to_token = {name: token for name, token in zip(val_ref_names_list, val_pseudo_tokens)}
        
        index_features = index_features.to(device).float()
        index_features = F.normalize(index_features, dim=-1)
        
        recall_at10 = []
        recall_at50 = []
        
        relative_val_loader = DataLoader(
            dataset=relative_val_dataset, 
            batch_size=32, 
            num_workers=10,
            pin_memory=False, 
            collate_fn=collate_fn, 
            shuffle=False
        )
        
        for batch in tqdm(relative_val_loader, desc=f"FashionIQ {dress_type}"):
            reference_names = batch['reference_name']
            target_names = batch['target_name']
            relative_captions = batch['relative_caption']
            
            batch_tokens_list = []
            valid_indices = []
            for i, name in enumerate(reference_names):
                if name in ref_name_to_token:
                    batch_tokens_list.append(ref_name_to_token[name])
                    valid_indices.append(i)
            
            if not valid_indices:
                continue
            
            batch_tokens = torch.stack(batch_tokens_list).to(device)
            target_names = [target_names[i] for i in valid_indices]
            relative_captions = [relative_captions[i] for i in valid_indices]
            
            placeholder = " ".join(["$"] * num_tokens)
            input_captions = [f"a photo of {placeholder} that {caption}" for caption in relative_captions]
            tokenized_input_captions = clip.tokenize(input_captions, context_length=77).to(device)
            
            composed_features = encode_with_pseudo_tokens(clip_model, tokenized_input_captions, batch_tokens, num_tokens)
            predicted_features = F.normalize(composed_features)
            
            similarity_matrix = predicted_features @ index_features.T
            
            for i in range(len(target_names)):
                target_name = target_names[i]
                similarities = similarity_matrix[i]
                
                sorted_indices = torch.argsort(similarities, descending=True)
                sorted_names = [index_names[idx] for idx in sorted_indices.cpu().numpy()]
                
                recall_at10.append(1 if target_name in sorted_names[:10] else 0)
                recall_at50.append(1 if target_name in sorted_names[:50] else 0)
        
        results[f'fashioniq_{dress_type}_recall_at10'] = np.mean(recall_at10) * 100
        results[f'fashioniq_{dress_type}_recall_at50'] = np.mean(recall_at50) * 100
    
    # Compute average across dress types
    results['fashioniq_avg_recall_at10'] = np.mean([
        results['fashioniq_dress_recall_at10'],
        results['fashioniq_shirt_recall_at10'],
        results['fashioniq_toptee_recall_at10']
    ])
    results['fashioniq_avg_recall_at50'] = np.mean([
        results['fashioniq_dress_recall_at50'],
        results['fashioniq_shirt_recall_at50'],
        results['fashioniq_toptee_recall_at50']
    ])
    
    return results


# ======================= MAIN FUNCTION =======================

def main():
    parser = ArgumentParser()
    parser.add_argument("--exp-name", type=str, help="Experiment to evaluate")
    parser.add_argument("--eval-type", type=str, choices=['oti', 'phi', 'searle', 'searle-xl'], required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=['cirr', 'fashioniq', 'circo'])
    parser.add_argument("--dataset-path", type=str, help="Path to the dataset", required=True)
    parser.add_argument("--preprocess-type", default="targetpad", type=str, choices=['clip', 'targetpad'])
    parser.add_argument("--phi-checkpoint-name", type=str, help="Phi checkpoint to use")
    args = parser.parse_args()

    if args.eval_type == 'phi':
        if args.exp_name is None or args.phi_checkpoint_name is None:
            raise ValueError("Both --exp-name and --phi-checkpoint-name are required for 'phi' eval type")

        phi_path = PROJECT_ROOT / 'data' / "phi_models" / args.exp_name

        with open(phi_path / "hyperparameters.json", 'r') as f:
            hyperparameters = json.load(f)

        clip_model_name = hyperparameters['clip_model_name']
        clip_model, clip_preprocess = clip.load(clip_model_name, device=device, jit=False)

        try:
            phi = create_phi(
                input_dim=clip_model.visual.output_dim,
                hidden_dim=clip_model.visual.output_dim * 4,
                output_dim=clip_model.token_embedding.embedding_dim,
                dropout=hyperparameters.get('phi_dropout', 0.3),
                phi_type=hyperparameters.get('phi_type', 'original'),
                num_tokens=hyperparameters.get('num_tokens', 1)
            ).to(device)

            ckpt = torch.load(phi_path / 'checkpoints' / args.phi_checkpoint_name, map_location=device)

            loaded = False
            
            # Try different loading strategies
            for key in [phi.__class__.__name__, 'model_state_dict', 'state_dict']:
                if key in ckpt:
                    try:
                        phi.load_state_dict(ckpt[key], strict=False)
                        loaded = True
                        print(f"Successfully loaded checkpoint using key '{key}'")
                        break
                    except Exception as e:
                        print(f"Failed to load with key '{key}': {e}")
                        continue

            if not loaded:
                # Try loading directly (checkpoint might be just the state dict)
                try:
                    phi.load_state_dict(ckpt, strict=False)
                    loaded = True
                    print("Successfully loaded checkpoint directly")
                except Exception as e:
                    print(f"Failed direct load: {e}")
                    loaded = False

            if not loaded:
                raise RuntimeError("Could not find matching state_dict key in checkpoint")

            print(f"Loaded Phi model ({phi.__class__.__name__}) with {hyperparameters.get('num_tokens', 1)} tokens.")
        except Exception as e:
            print(f"Warning: {e}. Trying baseline Phi instead.")
            phi = Phi(input_dim=clip_model.visual.output_dim,
                      hidden_dim=clip_model.visual.output_dim * 4,
                      output_dim=clip_model.token_embedding.embedding_dim,
                      dropout=hyperparameters.get('phi_dropout', 0.3)).to(device)
            ckpt = torch.load(phi_path / 'checkpoints' / args.phi_checkpoint_name, map_location=device)
            if phi.__class__.__name__ in ckpt:
                phi.load_state_dict(ckpt[phi.__class__.__name__])
            elif 'model_state_dict' in ckpt:
                phi.load_state_dict(ckpt['model_state_dict'])
            else:
                phi.load_state_dict(ckpt)
            print("Loaded baseline Phi model.")

        phi = phi.eval()

    elif args.eval_type in ['searle', 'searle-xl']:
        clip_model_name = 'ViT-B/32' if args.eval_type == 'searle' else 'ViT-L/14'
        phi, _ = torch.hub.load(repo_or_dir='miccunifi/SEARLE', model='searle', source='github', 
                                backbone=clip_model_name, trust_repo=True)
        phi = phi.to(device).eval()
        clip_model, clip_preprocess = clip.load(clip_model_name, device=device, jit=False)
    else:
        raise ValueError("Eval type 'oti' not supported.")

    preprocess = targetpad_transform(1.25, clip_model.visual.input_resolution) if args.preprocess_type == 'targetpad' else clip_preprocess
    clip_model = clip_model.float().to(device)

    print(f"\nEval type = {args.eval_type} \t exp name = {args.exp_name}\n")

    if args.dataset.lower() == 'circo':
        circo_metrics = circo_val_retrieval(args.dataset_path, clip_model_name, phi, preprocess)
        print("\n" + "="*60)
        print("CIRCO Validation Results:")
        print("="*60)
        for k, v in circo_metrics.items():
            print(f"{k:30s} = {v:6.2f}")
        print("="*60 + "\n")
    
    elif args.dataset.lower() == 'cirr':
        cirr_metrics = cirr_val_retrieval(args.dataset_path, clip_model_name, phi, preprocess)
        print("\n" + "="*60)
        print("CIRR Validation Results:")
        print("="*60)
        for k, v in cirr_metrics.items():
            print(f"{k:30s} = {v:6.2f}")
        print("="*60 + "\n")
    
    elif args.dataset.lower() == 'fashioniq':
        fiq_metrics = fashioniq_val_retrieval(args.dataset_path, clip_model_name, phi, preprocess)
        print("\n" + "="*60)
        print("FashionIQ Validation Results:")
        print("="*60)
        for k, v in fiq_metrics.items():
            print(f"{k:30s} = {v:6.2f}")
        print("="*60 + "\n")


def cirr_val_retrieval(dataset_path: str, clip_model_name: str, phi: nn.Module, preprocess: callable) -> Dict[str, float]:
    """
    Perform CIRR validation retrieval.
    """
    clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
    clip_model = clip_model.float().eval().requires_grad_(False)

    # Load datasets
    classic_val_dataset = CIRRDataset(dataset_path, 'val', 'classic', preprocess)
    index_features, index_names = extract_image_features(classic_val_dataset, clip_model)
    
    relative_val_dataset = CIRRDataset(dataset_path, 'val', 'relative', preprocess)

    # Extract pseudo tokens
    val_pseudo_tokens, val_ref_names_list = extract_pseudo_tokens_with_phi(
        clip_model, phi, relative_val_dataset
    )

    # Compute metrics
    return cirr_compute_val_metrics(
        relative_val_dataset, clip_model, index_features, index_names,
        val_ref_names_list, val_pseudo_tokens.to(device)
    )


if __name__ == '__main__':
    main()