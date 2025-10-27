import json
import os
import pickle
import random
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal, Tuple, Dict, List, Set

from comet_ml import Experiment
import clip
import numpy as np
import pandas as pd
import torch
from clip.model import CLIP
from torch import optim, nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_utils import targetpad_transform, PROJECT_ROOT
from datasets import CIRCODataset, ImageNetDataset
from encode_with_pseudo_tokens import encode_with_pseudo_tokens
from phi import Phi, ImprovedPhi, MultiTokenPhi, create_phi
from utils import collate_fn, extract_image_features, device, CustomTensorDataset, contrastive_loss, \
    extract_pseudo_tokens_with_phi, cosine_similarity_loss, get_cosine_schedule_with_warmup
from validate import circo_compute_val_metrics

torch.multiprocessing.set_sharing_strategy('file_system')


def update_train_running_results(train_running_results, total_loss: torch.Tensor, gpt_loss: torch.Tensor,
                                 distillation_loss: torch.Tensor, images_in_batch: int):
    """
    Update the running results of the training
    """
    train_running_results['accumulated_total_loss'] += total_loss.cpu().detach().item() * images_in_batch
    train_running_results['accumulated_gpt_loss'] += gpt_loss.cpu().detach().item() * images_in_batch
    train_running_results['accumulated_distillation_loss'] += distillation_loss.cpu().detach().item() * images_in_batch
    train_running_results["images_in_epoch"] += images_in_batch


def set_train_bar_description(train_bar, epoch: int, num_epochs: int, train_running_results: dict):
    """
    Set the description of the tqdm training bar
    """
    train_bar.set_description(
        desc=f"[{epoch}/{num_epochs}] "
             f"total: {train_running_results['accumulated_total_loss'] / train_running_results['images_in_epoch']:.3f} "
             f"gpt: {train_running_results['accumulated_gpt_loss'] / train_running_results['images_in_epoch']:.3f} "
             f"distil: {train_running_results['accumulated_distillation_loss'] / train_running_results['images_in_epoch']:.3f}"
    )


def save_phi(name: str, cur_epoch: int, model_to_save: nn.Module, training_path: Path) -> None:
    """
    Save the weights of Phi during training
    """
    models_path = training_path / "checkpoints"
    models_path.mkdir(exist_ok=True, parents=True)
    model_name = model_to_save.__class__.__name__
    
    # Get state dict - this already includes token_aggregation_weights if it's a parameter
    state_dict = model_to_save.state_dict()
    
    save_dict = {
        'epoch': cur_epoch,
        model_name: state_dict,
        'model_state_dict': state_dict,  # Also save under this key for compatibility
    }
    
    torch.save(save_dict, str(models_path / f'{name}.pt'))


def get_model_oti_tokens_preprocess(args, clip_model_name: str, exp_name: str, gpt_exp_name: str, oti_exp_name: str,
                                    preprocess_type: Literal['clip', 'targetpad']) -> \
        Tuple[CLIP, callable, Path, Dict[str, List[str]], Set[str], List[str], torch.Tensor]:
    """
    Get the CLIP model, the oti tokens and the preprocess function
    """

    training_path: Path = Path(PROJECT_ROOT / 'data' / "phi_models" / exp_name)

    if training_path.exists():
        print("BE CAREFUL: training path already exists, you are about to overwrite it", flush=True)

    # Save all the hyperparameters on a file
    training_path.mkdir(exist_ok=True, parents=True)
    with open(training_path / "hyperparameters.json", 'w+') as file:
        json.dump(vars(args), file, sort_keys=True, indent=4)

    # Load the CLIP model
    clip_model, clip_preprocess = clip.load(clip_model_name, device=device, jit=False)
    clip_model.eval().float()

    # Define the preprocess function
    if preprocess_type == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used for training')
    elif preprocess_type == "targetpad":
        preprocess = targetpad_transform(1.25, clip_model.visual.input_resolution)
        print(f'Target pad preprocess pipeline is used for training')
    else:
        raise ValueError(f"preprocess_type should be either clip or targetpad, got {preprocess_type}")

    # Load GPT phrases for regularization
    concepts_to_filter_out = set()
    with open(PROJECT_ROOT / 'data' / 'GPT_phrases' / gpt_exp_name / 'concept_to_phrases.pkl', 'rb') as f:
        concept_to_phrases = pickle.load(f)
    print('filtering problematic concepts')
    for k, v in tqdm(concept_to_phrases.items()):
        for phrase in v:
            p = phrase.replace(k, " $ ", 1)
            if '$' not in p:
                concepts_to_filter_out.add(k)

    # Load OTI tokens
    with open(PROJECT_ROOT / 'data' / 'oti_pseudo_tokens' / 'imagenet' / 'test' / oti_exp_name / f"image_names.pkl",
              'rb') as f:
        names_list = pickle.load(f)

    oti_tokens = torch.load(
        PROJECT_ROOT / 'data' / 'oti_pseudo_tokens' / 'imagenet' / 'test' / oti_exp_name / f'ema_oti_pseudo_tokens.pt',
        map_location=device)

    return clip_model, preprocess, training_path, concept_to_phrases, concepts_to_filter_out, names_list, oti_tokens


def train_one_epoch(train_loader: DataLoader, clip_model: CLIP, epoch: int, phi: nn.Module, lambda_distil: float,
                    lambda_gpt: float, name_to_concepts: Dict[str, List[str]], concept_to_phrases: Dict[str, List[str]],
                    num_epochs: int, optimizer: optim.Optimizer, scaler: GradScaler, temperature: float,
                    top_k_concepts: int, training_log_frame: pd.DataFrame, training_path: Path,
                    concepts_to_filter_out: Set[str], names_list: List[str], oti_pseudo_tokens: torch.Tensor,
                    scheduler=None, use_improved_losses: bool = True) -> pd.DataFrame:
    
    with experiment.train():
        phi.train()

        # Use improved loss functions
        if use_improved_losses:
            distillation_criterion = contrastive_loss
            gpt_criterion = cosine_similarity_loss
        else:
            distillation_criterion = contrastive_loss
            gpt_criterion = nn.CosineEmbeddingLoss()
            gpt_criterion_target = torch.as_tensor([1], device=device)

        train_running_results = {'images_in_epoch': 0, 'accumulated_total_loss': 0, 'accumulated_gpt_loss': 0,
                                 'accumulated_distillation_loss': 0}

        train_bar = tqdm(train_loader, ncols=150)
        for idx, batch in enumerate(train_bar):
            images_features = batch['image'].to(device)
            names = batch['image_name']

            images_in_batch = images_features.size(0)
            step = len(train_bar) * (epoch - 1) + idx
            
            optimizer.zero_grad(set_to_none=True)  # More efficient

            # Get the concepts for the current batch
            batch_concepts = [random.choice(name_to_concepts[name][:top_k_concepts]) for name in names]
            attempts = 0
            while sum([concept in concepts_to_filter_out for concept in batch_concepts]) != 0 and attempts < 10:
                batch_concepts = [random.choice(name_to_concepts[name][:top_k_concepts]) for name in names]
                attempts += 1

            with torch.cuda.amp.autocast():
                # Get the estimated tokens using Phi
                estimated_tokens = phi(images_features)
                
                # Handle multi-token output
                is_multi_token = estimated_tokens.dim() == 3

                # ===== DISTILLATION LOSS =====
                distillation_loss = torch.tensor(0.0, device=device)
                if lambda_distil > 0:
                    target_oti_tokens = torch.vstack(
                        [oti_pseudo_tokens[names_list.index(ref)].unsqueeze(0) for ref in names])
                    
                    if is_multi_token:
                        # Check if aggregation weights exist, if not create them
                        if not hasattr(phi, 'token_aggregation_weights'):
                            num_tokens = estimated_tokens.size(1)
                            # Create as a parameter and add to model
                            phi.token_aggregation_weights = nn.Parameter(
                                torch.ones(num_tokens, device=device) / num_tokens
                            )
                            # Register it properly in the module
                            phi.register_parameter('token_aggregation_weights', phi.token_aggregation_weights)
                            # Add to optimizer
                            optimizer.add_param_group({
                                'params': [phi.token_aggregation_weights],
                                'lr': optimizer.param_groups[0]['lr']
                            })
                            print(f"Created token_aggregation_weights parameter with shape {phi.token_aggregation_weights.shape}")
                        
                        # Method 1: Weighted aggregation loss
                        agg_weights = torch.softmax(phi.token_aggregation_weights, dim=0)
                        estimated_tokens_agg = torch.einsum('bnd,n->bd', estimated_tokens, agg_weights)
                        loss_agg = distillation_criterion(target_oti_tokens, estimated_tokens_agg, temperature)
                        
                        # Method 2: Per-token loss with augmentation
                        num_tokens = estimated_tokens.size(1)
                        target_expanded = target_oti_tokens.unsqueeze(1).expand(-1, num_tokens, -1)
                        
                        # Add small noise to create diverse targets
                        noise = torch.randn_like(target_expanded) * 0.03
                        target_augmented = torch.nn.functional.normalize(target_expanded + noise, dim=-1)
                        
                        loss_per_token = 0
                        for i in range(num_tokens):
                            loss_per_token += distillation_criterion(
                                target_augmented[:, i, :],
                                estimated_tokens[:, i, :],
                                temperature * 0.7  # Lower temp for per-token
                            )
                        loss_per_token /= num_tokens
                        
                        # Combined distillation loss
                        distillation_loss = 0.6 * loss_agg + 0.4 * loss_per_token
                        
                    else:
                        # Single token: standard distillation
                        distillation_loss = distillation_criterion(target_oti_tokens, estimated_tokens, temperature)

                # ===== GPT REGULARIZATION LOSS =====
                gpt_loss = torch.tensor(0.0, device=device)
                if lambda_gpt > 0:
                    reg_gpt_phrases = [random.choice(concept_to_phrases[concept]) for concept in batch_concepts]
                    token_gpt_phrases = [gpt_phrase.replace(w, " $ ", 1) for w, gpt_phrase in
                                         zip(batch_concepts, reg_gpt_phrases)]

                    tokenized_reg_gpt_phrases = clip.tokenize(reg_gpt_phrases, truncate=True).to(device)
                    tokenized_tokens_gpt_phrases = clip.tokenize(token_gpt_phrases, truncate=True).to(device)

                    gpt_phrases_embeddings = clip_model.encode_text(tokenized_reg_gpt_phrases)
                    
                    # Use first token for GPT loss if multi-token
                    tokens_for_gpt = estimated_tokens[:, 0, :] if is_multi_token else estimated_tokens
                    
                    gpt_pseudo_tokens_phrases_embeddings = encode_with_pseudo_tokens(
                        clip_model, tokenized_tokens_gpt_phrases, tokens_for_gpt)
                    
                    if use_improved_losses:
                        gpt_loss = gpt_criterion(gpt_pseudo_tokens_phrases_embeddings, gpt_phrases_embeddings)
                    else:
                        gpt_loss = gpt_criterion(gpt_phrases_embeddings, gpt_pseudo_tokens_phrases_embeddings,
                                                 gpt_criterion_target)

                # ===== TOTAL LOSS =====
                total_loss = lambda_distil * distillation_loss + lambda_gpt * gpt_loss
                
                # Add token diversity regularization for multi-token (ORIGINAL)
                if is_multi_token and estimated_tokens.size(1) > 1:
                    tokens_norm = torch.nn.functional.normalize(estimated_tokens, dim=-1)
                    # Compute pairwise similarity
                    similarity_matrix = torch.einsum('bnd,bmd->bnm', tokens_norm, tokens_norm)
                    
                    # Penalize high off-diagonal similarity (encourage diversity)
                    batch_size = similarity_matrix.size(0)
                    num_tokens_div = similarity_matrix.size(1)
                    
                    # Create mask for off-diagonal elements
                    mask = ~torch.eye(num_tokens_div, dtype=torch.bool, device=device)
                    off_diag_sim = similarity_matrix[:, mask].reshape(batch_size, num_tokens_div, num_tokens_div - 1)
                    
                    # Diversity loss: penalize high similarity between different tokens
                    diversity_loss = off_diag_sim.abs().mean()
                    total_loss = total_loss + 0.05 * diversity_loss
                    experiment.log_metric('step_diversity_loss (original)', diversity_loss.detach().cpu().item(), step=step)


                # === START: ADD NOVELTY 3: Diversity Loss ===
                if is_multi_token and estimated_tokens.size(1) > 1:
                    if hasattr(phi, 'compute_diversity_loss'):
                        novelty_diversity_loss = phi.compute_diversity_loss(estimated_tokens)
                        total_loss = total_loss + 0.1 * novelty_diversity_loss  # Weight: 0.1
                        # Log it
                        experiment.log_metric('step_novelty_diversity_loss', novelty_diversity_loss.detach().cpu().item(), step=step)
                # === END: ADD NOVELTY 3 ===

            # Backpropagate and update the weights
            scaler.scale(total_loss).backward()
            
            # Gradient clipping for stability
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(phi.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            # Update learning rate scheduler
            if scheduler is not None:
                scheduler.step()

            # Update running results and tqdm bar
            experiment.log_metric('step_total_loss', total_loss.detach().cpu().item(), step=step)
            experiment.log_metric('step_gpt_loss', gpt_loss.detach().cpu().item(), step=step)
            experiment.log_metric('step_distillation_loss', distillation_loss.detach().cpu().item(), step=step)
            
            if scheduler is not None:
                experiment.log_metric('learning_rate', scheduler.get_last_lr()[0], step=step)

            update_train_running_results(train_running_results, total_loss, gpt_loss, distillation_loss,
                                         images_in_batch)
            set_train_bar_description(train_bar, epoch, num_epochs, train_running_results)

        # Epoch logging
        epoch_total_loss = float(
            train_running_results['accumulated_total_loss'] / train_running_results['images_in_epoch'])
        epoch_gpt_loss = float(
            train_running_results['accumulated_gpt_loss'] / train_running_results['images_in_epoch'])
        epoch_distillation_loss = float(
            train_running_results['accumulated_distillation_loss'] / train_running_results['images_in_epoch'])

        experiment.log_metric('epoch_total_loss', epoch_total_loss, epoch=epoch)
        experiment.log_metric('epoch_gpt_loss', epoch_gpt_loss, epoch=epoch)
        experiment.log_metric('epoch_distillation_loss', epoch_distillation_loss, epoch=epoch)

        # Training CSV logging
        training_log_frame = pd.concat(
            [training_log_frame,
             pd.DataFrame(data={'epoch': epoch, 'epoch_total_loss': epoch_total_loss,
                                'epoch_gpt_loss': epoch_gpt_loss, 'epoch_distillation_loss': epoch_distillation_loss},
                          index=[0])])
        training_log_frame.to_csv(str(training_path / 'train_metrics.csv'), index=False)
        
        return training_log_frame


def train_phi(args):
    clip_model, preprocess, training_path, concept_to_phrases, concepts_to_filter_out, names_list, oti_tokens = \
        get_model_oti_tokens_preprocess(args, args.clip_model_name, args.exp_name, args.gpt_exp_name, args.oti_exp_name,
                                        args.preprocess_type)

    # Define the phi model based on phi_type
    embedding_dim = clip_model.token_embedding.embedding_dim
    
    print(f"\n{'='*80}")
    print(f"Creating Phi model: type={args.phi_type}, num_tokens={args.num_tokens}")
    print(f"{'='*80}\n")
    
    phi = create_phi(
        input_dim=clip_model.visual.output_dim,
        hidden_dim=clip_model.visual.output_dim * 4,
        output_dim=embedding_dim,
        dropout=args.phi_dropout,
        phi_type=args.phi_type,
        num_tokens=args.num_tokens
    )
    phi.to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in phi.parameters() if p.requires_grad)
    print(f"Phi model has {num_params:,} trainable parameters")

    # Define the train datasets
    train_dataset = ImageNetDataset(args.imagenet_dataset_path, 'test', preprocess)

    # Extract the image features of the ImageNet test set
    training_image_features, training_image_names = extract_image_features(train_dataset, clip_model)
    training_image_features = training_image_features.cpu()

    # Create a dataloader for the training set for directly yielding the features along with the image names
    tensor_classic_train_dataset = CustomTensorDataset(training_image_features, training_image_names)
    classic_train_loader = DataLoader(dataset=tensor_classic_train_dataset, batch_size=args.batch_size,
                                      num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
                                      shuffle=True, drop_last=True)

    # Load the concepts associated with each image
    similar_concepts_df = pd.read_csv(PROJECT_ROOT / 'data' / "similar_concepts" / 'imagenet' / 'test' /
                                      f"{args.clip_model_name.replace('/', '')}_top_250_ensembling_image_texts.csv")
    name_to_concepts = {str(el[0]): el[1:] for el in similar_concepts_df.values.tolist()}

    # Define CIRCO validation set (CHANGED FROM CIRR)
    circo_relative_val_dataset = CIRCODataset(args.circo_dataset_path, 'val', 'relative', preprocess)
    circo_classic_val_dataset = CIRCODataset(args.circo_dataset_path, 'val', 'classic', preprocess)

    # Extract the features for the CIRCO validation set
    circo_val_index_features, circo_val_index_names = extract_image_features(circo_classic_val_dataset, clip_model)

    # Define the optimizer
    optimizer = optim.AdamW(phi.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = GradScaler()
    
    # Create learning rate scheduler with warmup
    if args.use_scheduler:
        num_training_steps = len(classic_train_loader) * args.num_epochs
        num_warmup_steps = args.warmup_epochs * len(classic_train_loader)
        print(f"\nUsing LR scheduler: warmup_steps={num_warmup_steps}, total_steps={num_training_steps}")
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=0.01
        )
    else:
        scheduler = None

    # Define dataframes for CSV logging
    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    # Start with the training loop
    print('\n' + '='*80)
    print('Training loop started')
    print('='*80 + '\n')
    
    for epoch in range(1, args.num_epochs + 1):
        training_log_frame = train_one_epoch(
            classic_train_loader, clip_model, epoch, phi, args.lambda_distil, args.lambda_gpt,
            name_to_concepts, concept_to_phrases, args.num_epochs, optimizer,
            scaler, args.temperature, args.top_k_concepts, training_log_frame, training_path,
            concepts_to_filter_out, names_list, oti_tokens, scheduler, args.use_improved_losses
        )

        # Validation on CIRCO (CHANGED FROM CIRR)
        if epoch % args.validation_frequency == 0:
            print(f"\n{'='*80}")
            print(f"Running CIRCO validation at epoch {epoch}")
            print('='*80)
            
            with experiment.validate():
                phi.eval()

                # Extract the pseudo tokens for the CIRCO validation set using Phi
                circo_val_pseudo_tokens, circo_val_ref_names_list = extract_pseudo_tokens_with_phi(
                    clip_model, phi, circo_relative_val_dataset
                )
                circo_val_pseudo_tokens = circo_val_pseudo_tokens.to(device)

                # Compute the CIRCO validation metrics
                circo_results_dict = circo_compute_val_metrics(
                    circo_relative_val_dataset, clip_model,
                    circo_val_index_features, circo_val_index_names,
                    circo_val_ref_names_list, circo_val_pseudo_tokens
                )

                print(json.dumps(circo_results_dict, indent=4))

                experiment.log_metrics(circo_results_dict, epoch=epoch)

                # Validation CSV logging
                val_log_dict = {'epoch': epoch}
                val_log_dict.update(circo_results_dict)
                validation_log_frame = pd.concat([validation_log_frame, pd.DataFrame(data=val_log_dict, index=[0])])
                validation_log_frame.to_csv(str(training_path / 'validation_metrics.csv'), index=False)

        if args.save_training:
            if epoch > 0 and epoch % args.save_frequency == 0:
                save_phi(f'phi_{epoch}', epoch, phi, training_path)
            save_phi(f'phi_last', epoch, phi, training_path)


def parse_args():
    parser = ArgumentParser()

    parser.add_argument("--exp-name", required=True, type=str, help="Experiment name")
    parser.add_argument("--clip-model-name", required=True, type=str,
                        help="CLIP model to use, e.g 'ViT-B/32', 'ViT-L/14'")
    parser.add_argument("--imagenet-dataset-path", type=str, help="Path to ImageNet dataset", required=True)
    parser.add_argument("--circo-dataset-path", type=str, help="Path to CIRCO dataset", required=True)
    parser.add_argument("--oti-exp-name", type=str, required=True,
                        help="Name of the ImageNet OTI tokens experiment")

    parser.add_argument("--gpt-exp-name", type=str, default="GPTNeo27B",
                        help="Name of the GPT generation phrases experiment")
    parser.add_argument("--preprocess-type", default="targetpad", type=str, choices=['clip', 'targetpad'],
                        help="Preprocess pipeline to use")
    
    # Model architecture
    parser.add_argument("--phi-type", default="original", type=str, 
                        choices=['original', 'improved', 'multi_token'],
                        help="Phi architecture: original (baseline), improved (with LayerNorm), multi_token (with cross-attention)")
    parser.add_argument("--num-tokens", default=1, type=int,
                        help="Number of tokens for multi_token phi (default: 1)")
    parser.add_argument("--phi-dropout", default=0.3, type=float, 
                        help="Dropout probability for the phi network")
    
    # Training hyperparameters
    parser.add_argument("--batch-size", default=128, type=int, help="Phi training batch size")
    parser.add_argument("--num-workers", default=10, type=int, help="Number of workers")
    parser.add_argument("--learning-rate", default=5e-5, type=float, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num-epochs", default=50, type=int, help="Number training epochs")
    
    # Loss hyperparameters
    parser.add_argument("--lambda-distil", type=float, default=1.0, help="Distillation loss weight")
    parser.add_argument("--lambda-gpt", type=float, default=0.25, help="GPT loss weight")
    parser.add_argument("--temperature", default=0.07, type=float, help="Distillation loss temperature")
    parser.add_argument("--use-improved-losses", action='store_true', default=True,
                        help="Use improved loss functions (cosine similarity instead of CosineEmbeddingLoss)")
    
    # Scheduler
    parser.add_argument("--use-scheduler", action='store_true', default=True,
                        help="Use learning rate scheduler with warmup")
    parser.add_argument("--warmup-epochs", type=int, default=2,
                        help="Number of warmup epochs for scheduler")
    
    # Validation and saving
    parser.add_argument("--validation-frequency", default=1, type=int, help="Validation frequency expressed in epochs")
    parser.add_argument("--save-frequency", default=5, type=int, help="Saving frequency expressed in epochs")
    parser.add_argument("--save-training", dest="save_training", action='store_true',
                        help="Whether save the model checkpoints or not")
    parser.add_argument("--top-k-concepts", type=int, default=150, help="Number of concepts associated to each image")

    # Logging
    parser.add_argument("--api-key", type=str, help="Api for Comet logging")
    parser.add_argument("--workspace", type=str, help="Workspace of Comet logging")
    parser.add_argument("--seed", type=int, default=42, help="seed for reproducibility")

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.api_key and args.workspace:
        print("Comet logging ENABLED")
        experiment = Experiment(
            api_key=args.api_key,
            project_name=f"phi training",
            workspace=args.workspace,
            disabled=False
        )
    else:
        print("Comet logging DISABLED, to enable it please provide an api key and a workspace")
        experiment = Experiment(
            api_key="",
            project_name=f"",
            workspace="",
            disabled=True)

    experiment.set_name(args.exp_name)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    np.random.seed(args.seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    experiment.log_code(folder=str(PROJECT_ROOT / 'src'))
    experiment.log_parameters(args)

    train_phi(args)