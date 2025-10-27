from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from tqdm import tqdm

from data_utils import collate_fn

if torch.cuda.is_available():
    device = torch.device("cuda")
    dtype = torch.float16
else:
    device = torch.device("cpu")
    dtype = torch.float32


@torch.no_grad()
def extract_image_features(dataset: Dataset, clip_model: CLIP, batch_size: Optional[int] = 32,
                           num_workers: Optional[int] = 10) -> Tuple[torch.Tensor, List[str]]:
    """
    Extracts image features from a dataset using a CLIP model.
    """
    # Create data loader
    loader = DataLoader(dataset=dataset, batch_size=batch_size,
                        num_workers=num_workers, pin_memory=True, collate_fn=collate_fn)

    index_features = []
    index_names = []
    try:
        print(f"extracting image features {dataset.__class__.__name__} - {dataset.split}")
    except Exception as e:
        pass

    # Extract features
    for batch in tqdm(loader):
        images = batch.get('image')
        names = batch.get('image_name')
        if images is None:
            images = batch.get('reference_image')
        if names is None:
            names = batch.get('reference_name')

        images = images.to(device)
        with torch.no_grad():
            batch_features = clip_model.encode_image(images)
            index_features.append(batch_features.cpu())
            index_names.extend(names)

    index_features = torch.vstack(index_features)
    return index_features, index_names


def contrastive_loss(v1: torch.Tensor, v2: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Improved contrastive loss with better numerical stability.
    Based on PALAVRA implementation.
    """
    # Normalize FIRST for numerical stability
    v1 = F.normalize(v1, dim=-1, p=2)
    v2 = F.normalize(v2, dim=-1, p=2)

    # Compute similarity matrix
    logits = torch.matmul(v1, v2.t()) / temperature
    
    # Create labels (diagonal elements are positive pairs)
    batch_size = v1.size(0)
    labels = torch.arange(batch_size, device=v1.device)
    
    # Symmetric loss (both directions)
    loss_i2j = F.cross_entropy(logits, labels)
    loss_j2i = F.cross_entropy(logits.t(), labels)
    
    loss = (loss_i2j + loss_j2i) / 2
    
    return loss


def cosine_similarity_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Direct cosine similarity loss - simpler and more stable than CosineEmbeddingLoss.
    Minimizes (1 - cosine_similarity).
    """
    pred = F.normalize(pred, dim=-1, p=2)
    target = F.normalize(target, dim=-1, p=2)
    
    # Compute cosine similarity
    similarity = (pred * target).sum(dim=-1)
    
    # Loss: maximize similarity = minimize (1 - similarity)
    loss = (1 - similarity).mean()
    
    return loss


@torch.no_grad()
def extract_pseudo_tokens_with_phi(clip_model: CLIP, phi: nn.Module, dataset: Dataset) -> Tuple[torch.Tensor, List[str]]:
    """
    Extracts pseudo tokens from a dataset using a CLIP model and a phi model.
    Handles both single-token and multi-token outputs.
    """
    data_loader = DataLoader(dataset=dataset, batch_size=32, num_workers=10, pin_memory=False,
                             collate_fn=collate_fn)
    predicted_tokens = []
    names_list = []
    print(f"Extracting tokens using {phi.__class__.__name__} model")
    
    for batch in tqdm(data_loader):
        images = batch.get('image')
        names = batch.get('image_name')
        if images is None:
            images = batch.get('reference_image')
        if names is None:
            names = batch.get('reference_name')

        images = images.to(device)
        image_features = clip_model.encode_image(images)

        batch_predicted_tokens = phi(image_features)
        
        # Handle multi-token output: average pool to single token
        if batch_predicted_tokens.dim() == 3:  # (batch, num_tokens, dim)
            # Use learnable aggregation weights if available
            if hasattr(phi, 'token_aggregation_weights'):
                weights = F.softmax(phi.token_aggregation_weights, dim=0)
                batch_predicted_tokens = torch.einsum('bnd,n->bd', batch_predicted_tokens, weights)
            else:
                # Simple average pooling
                batch_predicted_tokens = batch_predicted_tokens.mean(dim=1)
        
        predicted_tokens.append(batch_predicted_tokens.cpu())
        names_list.extend(names)

    predicted_tokens = torch.vstack(predicted_tokens)
    return predicted_tokens, names_list


class CustomTensorDataset(Dataset):
    """
    Custom Tensor Dataset which yields image_features and image_names
    """

    def __init__(self, images: torch.Tensor, names: torch.Tensor):
        self.images = images
        self.names = names

    def __getitem__(self, index) -> dict:
        return {'image': self.images[index],
                'image_name': self.names[index]
                }

    def __len__(self):
        return len(self.images)


def get_templates():
    """
    Return a list of templates
    Same templates as in PALAVRA: https://arxiv.org/abs/2204.01694
    """
    return [
        "This is a photo of a {}",
        "This photo contains a {}",
        "A photo of a {}",
        "This is an illustration of a {}",
        "This illustration contains a {}",
        "An illustrations of a {}",
        "This is a sketch of a {}",
        "This sketch contains a {}",
        "A sketch of a {}",
        "This is a diagram of a {}",
        "This diagram contains a {}",
        "A diagram of a {}",
        "A {}",
        "We see a {}",
        "{}",
        "We see a {} in this photo",
        "We see a {} in this image",
        "We see a {} in this illustration",
        "We see a {} photo",
        "We see a {} image",
        "We see a {} illustration",
        "{} photo",
        "{} image",
        "{} illustration",
    ]


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int, 
                                    min_lr_ratio: float = 0.01):
    """
    Create a learning rate scheduler with linear warmup and cosine decay.
    
    Args:
        optimizer: The optimizer to schedule
        num_warmup_steps: Number of steps for linear warmup
        num_training_steps: Total number of training steps
        min_lr_ratio: Minimum learning rate as a ratio of initial lr (default: 0.01)
    """
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265359)).item())
        
        # Scale to min_lr_ratio
        return max(min_lr_ratio, cosine_decay)
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)