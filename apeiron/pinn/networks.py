import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
import numpy as np
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.autograd import grad
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch not available. PINN functionality will be limited.")

from .config import PINNConfig, NetworkType


logger = logging.getLogger("apeiron.pinn.network")


class BasePINNNetwork(nn.Module if HAS_TORCH else object):
    """
    Base class for Physics-Informed Neural Network architectures.
    
    All PINN networks inherit from this base class, providing common
    functionality for gradient computation and physics-constrained learning.
    """
    
    def __init__(self, config: PINNConfig):
        if HAS_TORCH:
            super().__init__()
        
        self.config = config
        self.input_dim = config.input_dim
        self.output_dim = config.output_dim
        self.hidden_layers = config.hidden_layers
        self.hidden_units = config.hidden_units
        self.activation_name = config.activation
        self.use_skip_connections = config.use_skip_connections
        
        self._device = self._setup_device()
        self._activation = self._get_activation()
        self._network = None
        
    def _setup_device(self):
        if not HAS_TORCH:
            return None
        if self.config.use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU")
        return device
    
    def _get_activation(self) -> nn.Module:
        if not HAS_TORCH:
            return None
        
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "sin": SineActivation(),
            "gelu": nn.GELU(),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "swish": nn.SiLU(),
        }
        
        return activations.get(self.activation_name.lower(), nn.Tanh())
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        pass
    
    def compute_gradient(self, 
                         y: torch.Tensor, 
                         x: torch.Tensor,
                         order: int = 1) -> torch.Tensor:
        """
        Compute gradient of y with respect to x using automatic differentiation.
        
        This is the core of PINN - computing PDE residuals requires gradients.
        
        Args:
            y: Output tensor to differentiate
            x: Input tensor to differentiate against
            order: Order of derivative (1 for first derivative, 2 for second)
            
        Returns:
            Gradient tensor
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available for gradient computation")
        
        if y.requires_grad:
            dy_dx = grad(
                outputs=y.sum(),
                inputs=x,
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0]
            
            if order == 1:
                return dy_dx
            elif order == 2:
                d2y_dx2 = grad(
                    outputs=dy_dx.sum(),
                    inputs=x,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                return d2y_dx2
            else:
                raise ValueError(f"Higher order derivatives ({order}) not directly supported")
        else:
            return torch.zeros_like(x)
    
    def compute_laplacian(self, 
                          u: torch.Tensor, 
                          x: torch.Tensor) -> torch.Tensor:
        """
        Compute Laplacian of u with respect to x.
        
        ∇²u = ∂²u/∂x₁² + ∂²u/∂x₂² + ...
        
        Args:
            u: Field values
            x: Coordinates
            
        Returns:
            Laplacian values
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available for Laplacian computation")
        
        batch_size = x.shape[0]
        spatial_dim = x.shape[1]
        laplacian = torch.zeros(batch_size, 1, device=self._device)
        
        for i in range(spatial_dim):
            u_i = u[:, i:i+1] if u.dim() > 1 and u.shape[1] > 1 else u
            first_deriv = grad(
                u.sum(), x, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            
            if first_deriv is not None:
                second_deriv = grad(
                    first_deriv[:, i].sum(), x, create_graph=True, retain_graph=True, allow_unused=True
                )[0]
                
                if second_deriv is not None:
                    laplacian += second_deriv[:, i:i+1]
        
        return laplacian
    
    def compute_hessian(self, 
                        u: torch.Tensor, 
                        x: torch.Tensor) -> torch.Tensor:
        """
        Compute Hessian matrix of u with respect to x.
        
        Args:
            u: Field values
            x: Coordinates
            
        Returns:
            Hessian tensor of shape [batch, output_dim, input_dim, input_dim]
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available for Hessian computation")
        
        batch_size = x.shape[0]
        input_dim = x.shape[1]
        output_dim = u.shape[1] if u.dim() > 1 else 1
        
        hessian = torch.zeros(
            batch_size, output_dim, input_dim, input_dim, 
            device=self._device
        )
        
        for out_idx in range(output_dim):
            for i in range(input_dim):
                u_out = u[:, out_idx:out_idx+1] if u.dim() > 1 else u
                
                first_deriv = grad(
                    u_out.sum(), x, create_graph=True, retain_graph=True, allow_unused=True
                )[0]
                
                if first_deriv is not None:
                    for j in range(input_dim):
                        second_deriv = grad(
                            first_deriv[:, j].sum(), x, create_graph=True, retain_graph=True, allow_unused=True
                        )[0]
                        
                        if second_deriv is not None:
                            hessian[:, out_idx, i, j] = second_deriv[:, i]
        
        return hessian
    
    def get_device(self):
        return self._device
    
    def count_parameters(self) -> int:
        """Count trainable parameters in the network."""
        if not HAS_TORCH:
            return 0
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SineActivation(nn.Module if HAS_TORCH else object):
    """
    Sine activation function for SIREN networks.
    
    Used in sinusoidal representation networks that can represent
    high-frequency signals more accurately.
    """
    
    def __init__(self, omega_0: float = 30.0):
        if HAS_TORCH:
            super().__init__()
        self.omega_0 = omega_0
    
    def forward(self, x):
        if HAS_TORCH:
            return torch.sin(self.omega_0 * x)
        return np.sin(self.omega_0 * x)


class MLPNetwork(BasePINNNetwork):
    """
    Standard Multi-Layer Perceptron for PINN.
    
    This is the most common architecture used in PINNs.
    """
    
    def __init__(self, config: PINNConfig):
        super().__init__(config)
        self._build_network()
    
    def _build_network(self):
        if not HAS_TORCH:
            return
        
        layers = []
        
        layers.append(nn.Linear(self.input_dim, self.hidden_units))
        layers.append(self._activation)
        
        for _ in range(self.hidden_layers - 1):
            layers.append(nn.Linear(self.hidden_units, self.hidden_units))
            layers.append(self._activation)
        
        layers.append(nn.Linear(self.hidden_units, self.output_dim))
        
        self._network = nn.Sequential(*layers)
        self._network.to(self._device)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier/Glorot initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MLP."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        x = x.to(self._device)
        
        if self.use_skip_connections and self.hidden_layers > 2:
            skip_input = x
            
            for i, layer in enumerate(self._network):
                if isinstance(layer, nn.Linear) and i > 0 and (i // 2) % 2 == 0:
                    if x.shape[-1] == skip_input.shape[-1]:
                        x = x + skip_input
                    skip_input = x
                
                x = layer(x)
            
            return x
        
        return self._network(x)


class ResidualBlock(nn.Module if HAS_TORCH else object):
    """
    Residual block for deep PINN architectures.
    
    Helps mitigate vanishing gradients in deep networks.
    """
    
    def __init__(self, hidden_units: int, activation):
        if HAS_TORCH:
            super().__init__()
        
        self.linear1 = nn.Linear(hidden_units, hidden_units) if HAS_TORCH else None
        self.linear2 = nn.Linear(hidden_units, hidden_units) if HAS_TORCH else None
        self.activation = activation
        
        if HAS_TORCH:
            nn.init.xavier_normal_(self.linear1.weight)
            nn.init.zeros_(self.linear1.bias)
            nn.init.xavier_normal_(self.linear2.weight)
            nn.init.zeros_(self.linear2.bias)
    
    def forward(self, x):
        if not HAS_TORCH:
            return x
        
        residual = x
        out = self.activation(self.linear1(x))
        out = self.linear2(out)
        out = out + residual
        out = self.activation(out)
        return out


class ResNetPINN(BasePINNNetwork):
    """
    Residual Network for PINN.
    
    Uses residual connections to enable deeper networks while
    avoiding vanishing gradients.
    """
    
    def __init__(self, config: PINNConfig):
        super().__init__(config)
        self._build_network()
    
    def _build_network(self):
        if not HAS_TORCH:
            return
        
        layers = []
        
        layers.append(nn.Linear(self.input_dim, self.hidden_units))
        layers.append(self._activation)
        
        num_residual_blocks = self.hidden_layers // 2
        for _ in range(num_residual_blocks):
            layers.append(ResidualBlock(self.hidden_units, self._activation))
        
        layers.append(nn.Linear(self.hidden_units, self.output_dim))
        
        self._network = nn.Sequential(*layers)
        self._network.to(self._device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        x = x.to(self._device)
        return self._network(x)


class SIRENNetwork(BasePINNNetwork):
    """
    Sinusoidal Representation Network (SIREN) for PINN.
    
    Uses sine activation functions to represent high-frequency signals.
    Particularly useful for wave equations and problems with oscillatory solutions.
    
    Reference: Sitzmann et al., "Implicit Neural Representations with Periodic
    Activation Functions", NeurIPS 2020
    """
    
    def __init__(self, config: PINNConfig):
        self.omega_0 = 30.0
        super().__init__(config)
        self._activation = SineActivation(self.omega_0)
        self._build_network()
    
    def _build_network(self):
        if not HAS_TORCH:
            return
        
        layers = []
        
        first_layer = nn.Linear(self.input_dim, self.hidden_units)
        nn.init.uniform_(first_layer.weight, -1/self.input_dim, 1/self.input_dim)
        layers.append(first_layer)
        layers.append(SineActivation(self.omega_0))
        
        for _ in range(self.hidden_layers - 1):
            hidden_layer = nn.Linear(self.hidden_units, self.hidden_units)
            limit = np.sqrt(6 / self.hidden_units) / self.omega_0
            nn.init.uniform_(hidden_layer.weight, -limit, limit)
            layers.append(hidden_layer)
            layers.append(SineActivation(self.omega_0))
        
        final_layer = nn.Linear(self.hidden_units, self.output_dim)
        limit = np.sqrt(6 / self.hidden_units) / self.omega_0
        nn.init.uniform_(final_layer.weight, -limit, limit)
        layers.append(final_layer)
        
        self._network = nn.Sequential(*layers)
        self._network.to(self._device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        x = x.to(self._device)
        return self._network(x)


class FourierFeatureNetwork(BasePINNNetwork):
    """
    Fourier Feature Network for PINN.
    
    Uses random Fourier features to enable learning of high-frequency signals
    with standard MLP architectures.
    
    Reference: Tancik et al., "Fourier Features Let Networks Learn High Frequency
    Functions in Low Dimensional Domains", NeurIPS 2020
    """
    
    def __init__(self, config: PINNConfig):
        self.fourier_scale = config.fourier_scale
        self.num_fourier_features = config.fourier_features
        super().__init__(config)
        self._build_network()
    
    def _build_network(self):
        if not HAS_TORCH:
            return
        
        self.register_buffer(
            'B', 
            self.fourier_scale * torch.randn(self.input_dim, self.num_fourier_features)
        )
        
        layers = []
        
        layers.append(nn.Linear(2 * self.num_fourier_features, self.hidden_units))
        layers.append(self._activation)
        
        for _ in range(self.hidden_layers - 1):
            layers.append(nn.Linear(self.hidden_units, self.hidden_units))
            layers.append(self._activation)
        
        layers.append(nn.Linear(self.hidden_units, self.output_dim))
        
        self._network = nn.Sequential(*layers)
        self._network.to(self._device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        x = x.to(self._device)
        
        x_proj = 2 * np.pi * x @ self.B
        x_encoded = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        
        return self._network(x_encoded)


class AttentionBlock(nn.Module if HAS_TORCH else object):
    """
    Self-attention block for PINN.
    
    Allows the network to focus on relevant regions of the domain
    when computing solutions.
    """
    
    def __init__(self, hidden_units: int, num_heads: int = 4):
        if HAS_TORCH:
            super().__init__()
        
        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.head_dim = hidden_units // num_heads
        
        if HAS_TORCH:
            self.qkv = nn.Linear(hidden_units, 3 * hidden_units)
            self.proj = nn.Linear(hidden_units, hidden_units)
            self.norm = nn.LayerNorm(hidden_units)
            
            nn.init.xavier_normal_(self.qkv.weight)
            nn.init.zeros_(self.qkv.bias)
            nn.init.xavier_normal_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
    
    def forward(self, x):
        if not HAS_TORCH:
            return x
        
        batch_size = x.shape[0]
        
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm).reshape(batch_size, 1, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        scale = 1.0 / (self.head_dim ** 0.5)
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v).permute(0, 2, 1, 3).reshape(batch_size, self.hidden_units)
        out = self.proj(out)
        
        return x + out


class AttentionPINN(BasePINNNetwork):
    """
    PINN with self-attention mechanisms.
    
    Combines MLP layers with attention blocks for better
    handling of complex, multi-scale physics problems.
    """
    
    def __init__(self, config: PINNConfig):
        self.use_attention = config.use_attention
        self.attention_heads = config.attention_heads
        self.attention_layers = config.attention_layers
        super().__init__(config)
        self._build_network()
    
    def _build_network(self):
        if not HAS_TORCH:
            return
        
        layers = []
        
        layers.append(nn.Linear(self.input_dim, self.hidden_units))
        layers.append(self._activation)
        
        attention_interval = max(1, self.hidden_layers // self.attention_layers)
        
        for i in range(self.hidden_layers - 1):
            layers.append(nn.Linear(self.hidden_units, self.hidden_units))
            layers.append(self._activation)
            
            if self.use_attention and (i + 1) % attention_interval == 0:
                layers.append(AttentionBlock(self.hidden_units, self.attention_heads))
        
        layers.append(nn.Linear(self.hidden_units, self.output_dim))
        
        self._network = nn.Sequential(*layers)
        self._network.to(self._device)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        
        x = x.to(self._device)
        return self._network(x)


def create_pinn_network(config: PINNConfig) -> BasePINNNetwork:
    """
    Factory function to create PINN network based on configuration.
    
    Args:
        config: PINN configuration
        
    Returns:
        Appropriate PINN network instance
    """
    network_type = config.network_type
    
    network_classes = {
        NetworkType.MLP: MLPNetwork,
        NetworkType.RESNET: ResNetPINN,
        NetworkType.SIREN: SIRENNetwork,
        NetworkType.FOURIER: FourierFeatureNetwork,
        NetworkType.MODIFIED_SIREN: SIRENNetwork,
    }
    
    if network_type not in network_classes:
        logger.warning(f"Unknown network type {network_type}, using MLP")
        network_type = NetworkType.MLP
    
    return network_classes[network_type](config)
