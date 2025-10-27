import torch
import torch.nn as nn
import torch.nn.functional as F


class Phi(nn.Module):
    """
    Original Textual Inversion Phi network (baseline).
    Takes as input the visual features of an image and outputs the pseudo-word embedding.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


class ImprovedPhi(nn.Module):
    """
    Enhanced Phi with Layer Normalization for better training stability.
    Use this as a drop-in replacement for baseline Phi.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(p=dropout)
        
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout2 = nn.Dropout(p=dropout)
        
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        # Proper initialization
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x):
        # Input projection with residual
        identity = x
        x = self.input_proj(x)
        x = self.norm1(x)
        x = F.gelu(x)
        x = self.dropout1(x)
        
        # Hidden layer with residual (if dimensions match)
        x_hidden = self.hidden(x)
        x_hidden = self.norm2(x_hidden)
        x_hidden = F.gelu(x_hidden)
        x_hidden = self.dropout2(x_hidden)
        x = x + x_hidden  # Residual connection
        
        # Output projection
        x = self.output_proj(x)
        
        return x


class MultiTokenPhi(nn.Module):
    """
    Multi-token Phi with cross-attention.
    Generates multiple pseudo-tokens for richer representation.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 dropout: float, num_tokens: int = 2):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = output_dim
        
        # Initial feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout)
        )
        
        # Learnable token queries initialized from a small distribution
        self.token_queries = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        
        # Positional embeddings for token positions
        self.position_embeddings = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)
        
        # Query projection to create initial queries from image features
        self.query_init = nn.Linear(hidden_dim, hidden_dim)
        
        # Cross-attention layer
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Post-attention processing
        self.attn_norm = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(p=dropout)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        
        # Final projection to output dimension
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
        # Learnable weights for token aggregation (registered as buffer, not parameter initially)
        # This will be converted to parameter during training if needed
        self.register_buffer('_token_aggregation_weights', torch.ones(num_tokens) / num_tokens)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, image_features):
        """
        Args:
            image_features: (batch_size, input_dim)
        Returns:
            tokens: (batch_size, num_tokens, output_dim)
        """
        batch_size = image_features.size(0)
        
        # Project image features
        hidden = self.feature_proj(image_features)  # (B, hidden_dim)
        
        # Initialize queries from image features
        query_init = self.query_init(hidden)  # (B, hidden_dim)
        
        # Expand learnable queries for batch and add position embeddings
        queries = self.token_queries.unsqueeze(0).expand(batch_size, -1, -1)  # (B, num_tokens, hidden_dim)
        queries = queries + self.position_embeddings.unsqueeze(0)  # Add positional info
        
        # Add image-specific initialization
        queries = queries + query_init.unsqueeze(1)  # Broadcast across tokens
        
        # Prepare keys and values from image features
        keys_values = hidden.unsqueeze(1)  # (B, 1, hidden_dim)
        
        # Cross-attention with residual connection
        attn_output, _ = self.cross_attention(queries, keys_values, keys_values)
        queries = self.attn_norm(queries + attn_output)  # Residual + LayerNorm
        
        # Feed-forward network with residual connection
        ffn_output = self.ffn(queries)
        tokens_hidden = self.ffn_norm(queries + ffn_output)  # Residual + LayerNorm
        
        # Project to output dimension
        tokens = self.output_proj(tokens_hidden)  # (B, num_tokens, output_dim)
        
        return tokens
    
    def get_aggregation_weights(self):
        """Get current aggregation weights (for inspection)"""
        if hasattr(self, 'token_aggregation_weights'):
            return F.softmax(self.token_aggregation_weights, dim=0)
        else:
            return F.softmax(self._token_aggregation_weights, dim=0)


def create_phi(input_dim: int, hidden_dim: int, output_dim: int, dropout: float,
               phi_type: str = 'original', num_tokens: int = 1):
    """
    Factory function to create different Phi architectures.
    
    Args:
        phi_type: 'original', 'improved', or 'multi_token'
        num_tokens: number of tokens for multi_token type
    """
    if phi_type == 'original':
        return Phi(input_dim, hidden_dim, output_dim, dropout)
    elif phi_type == 'improved':
        return ImprovedPhi(input_dim, hidden_dim, output_dim, dropout)
    elif phi_type == 'multi_token':
        return MultiTokenPhi(input_dim, hidden_dim, output_dim, dropout, num_tokens)
    else:
        raise ValueError(f"Unknown phi_type: {phi_type}. Choose from: original, improved, multi_token")