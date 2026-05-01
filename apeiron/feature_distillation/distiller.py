import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import numpy as np
from abc import ABC, abstractmethod

from ..core.config import FeatureDistillationConfig
from ..utils.helpers import set_random_seeds


@dataclass
class LatentRepresentation:
    vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    variance: Optional[np.ndarray] = None
    attention_weights: Optional[np.ndarray] = None
    
    def __len__(self) -> int:
        return len(self.vector)
    
    def to_numpy(self) -> np.ndarray:
        return self.vector
    
    def get_importance_scores(self) -> np.ndarray:
        if self.variance is not None:
            return self.variance
        return np.ones_like(self.vector) / len(self.vector)


class BaseFeatureExtractor(ABC):
    @abstractmethod
    def extract(self, input_data: Any) -> np.ndarray:
        pass
    
    @abstractmethod
    def supports(self, input_data: Any) -> bool:
        pass


class TextFeatureExtractor(BaseFeatureExtractor):
    def __init__(self, config: FeatureDistillationConfig):
        self.config = config
        self.vocab_size = 10000
        self.embedding_dim = config.latent_dim
        
    def extract(self, input_data: Any) -> np.ndarray:
        if isinstance(input_data, str):
            tokens = self._tokenize(input_data)
            return self._embed(tokens)
        elif isinstance(input_data, list) and all(isinstance(x, str) for x in input_data):
            embeddings = [self.extract(text) for text in input_data]
            return np.mean(embeddings, axis=0)
        return np.random.randn(self.config.latent_dim)
    
    def _tokenize(self, text: str) -> List[int]:
        tokens = []
        for char in text.lower():
            tokens.append(ord(char) % self.vocab_size)
        return tokens
    
    def _embed(self, tokens: List[int]) -> np.ndarray:
        if not tokens:
            return np.zeros(self.embedding_dim)
        
        rng = np.random.RandomState(sum(tokens) % 4294967295)
        embedding = rng.randn(self.embedding_dim) * 0.1
        
        for i, token in enumerate(tokens):
            position_weight = 1.0 / (i + 1)
            token_rng = np.random.RandomState(token)
            token_embedding = token_rng.randn(self.embedding_dim)
            embedding += position_weight * token_embedding
        
        return embedding / np.linalg.norm(embedding + 1e-8)
    
    def supports(self, input_data: Any) -> bool:
        return isinstance(input_data, str) or (
            isinstance(input_data, list) and all(isinstance(x, str) for x in input_data)
        )


class NumericFeatureExtractor(BaseFeatureExtractor):
    def __init__(self, config: FeatureDistillationConfig):
        self.config = config
        self.latent_dim = config.latent_dim
        
    def extract(self, input_data: Any) -> np.ndarray:
        if isinstance(input_data, np.ndarray):
            return self._process_numpy(input_data)
        elif isinstance(input_data, (list, tuple)):
            return self._process_list(input_data)
        elif isinstance(input_data, (int, float)):
            return self._process_scalar(input_data)
        return np.random.randn(self.latent_dim)
    
    def _process_numpy(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 0:
            return self._process_scalar(float(arr))
        
        flat = arr.flatten()
        if len(flat) >= self.latent_dim:
            indices = np.linspace(0, len(flat) - 1, self.latent_dim).astype(int)
            return flat[indices]
        else:
            padded = np.zeros(self.latent_dim)
            padded[:len(flat)] = flat
            return padded
    
    def _process_list(self, data: Union[List, Tuple]) -> np.ndarray:
        arr = np.array(data, dtype=float)
        return self._process_numpy(arr)
    
    def _process_scalar(self, value: float) -> np.ndarray:
        rng = np.random.RandomState(int(value * 1000) % 4294967295 if value != 0 else 42)
        base = rng.randn(self.latent_dim)
        return base * (1 + value / (abs(value) + 1e-8))
    
    def supports(self, input_data: Any) -> bool:
        return isinstance(input_data, (int, float, np.ndarray, list, tuple))


class ImageFeatureExtractor(BaseFeatureExtractor):
    def __init__(self, config: FeatureDistillationConfig):
        self.config = config
        self.latent_dim = config.latent_dim
        
    def extract(self, input_data: Any) -> np.ndarray:
        if isinstance(input_data, np.ndarray):
            return self._process_image_array(input_data)
        return np.random.randn(self.latent_dim)
    
    def _process_image_array(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            img = np.mean(img, axis=2)
        
        features = []
        
        features.append(np.mean(img))
        features.append(np.std(img))
        features.append(np.min(img))
        features.append(np.max(img))
        features.append(np.median(img))
        
        if img.ndim == 2:
            h, w = img.shape
            features.append(h)
            features.append(w)
            
            for i in range(min(8, h)):
                features.append(np.mean(img[i, :]))
            for j in range(min(8, w)):
                features.append(np.mean(img[:, j]))
        
        features_array = np.array(features)
        
        if len(features_array) >= self.latent_dim:
            return features_array[:self.latent_dim]
        else:
            rng = np.random.RandomState(int(np.sum(features_array) * 1000) % 4294967295)
            padded = np.zeros(self.latent_dim)
            padded[:len(features_array)] = features_array
            padded[len(features_array):] = rng.randn(self.latent_dim - len(features_array)) * 0.1
            return padded
    
    def supports(self, input_data: Any) -> bool:
        if isinstance(input_data, np.ndarray):
            return input_data.ndim in [2, 3, 4]
        return False


class HybridFeatureExtractor(BaseFeatureExtractor):
    def __init__(self, config: FeatureDistillationConfig):
        self.config = config
        self.extractors = [
            TextFeatureExtractor(config),
            NumericFeatureExtractor(config),
            ImageFeatureExtractor(config),
        ]
    
    def extract(self, input_data: Any) -> np.ndarray:
        if isinstance(input_data, dict):
            return self._extract_from_dict(input_data)
        
        for extractor in self.extractors:
            if extractor.supports(input_data):
                return extractor.extract(input_data)
        
        return np.random.randn(self.config.latent_dim)
    
    def _extract_from_dict(self, data: Dict[str, Any]) -> np.ndarray:
        embeddings = []
        for key, value in data.items():
            for extractor in self.extractors:
                if extractor.supports(value):
                    emb = extractor.extract(value)
                    embeddings.append(emb)
                    break
        
        if not embeddings:
            return np.random.randn(self.config.latent_dim)
        
        return np.mean(embeddings, axis=0)
    
    def supports(self, input_data: Any) -> bool:
        if isinstance(input_data, dict):
            return True
        for extractor in self.extractors:
            if extractor.supports(input_data):
                return True
        return False


class ReverseDistillationNetwork:
    def __init__(self, config: FeatureDistillationConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
        
        self.encoder_weights = []
        self.decoder_weights = []
        
        input_dim = config.latent_dim * 2
        hidden_dim = config.latent_dim
        
        for i in range(config.num_layers):
            if i == 0:
                self.encoder_weights.append(np.random.randn(input_dim, hidden_dim) * 0.01)
            else:
                self.encoder_weights.append(np.random.randn(hidden_dim, hidden_dim) * 0.01)
            self.encoder_weights.append(np.zeros(hidden_dim))
        
        for i in range(config.num_layers):
            if i == config.num_layers - 1:
                self.decoder_weights.append(np.random.randn(hidden_dim, input_dim) * 0.01)
            else:
                self.decoder_weights.append(np.random.randn(hidden_dim, hidden_dim) * 0.01)
            self.decoder_weights.append(np.zeros(hidden_dim if i < config.num_layers - 1 else input_dim))
        
        self.logger.info(f"Reverse distillation network initialized with {config.num_layers} layers")
    
    def _activation(self, x: np.ndarray, activation_type: str) -> np.ndarray:
        if activation_type == "leaky_relu":
            return np.maximum(0.01 * x, x)
        elif activation_type == "relu":
            return np.maximum(0, x)
        elif activation_type == "tanh":
            return np.tanh(x)
        elif activation_type == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(x, -10, 10)))
        return x
    
    def encode(self, x: np.ndarray) -> np.ndarray:
        h = x
        for i in range(0, len(self.encoder_weights), 2):
            h = h @ self.encoder_weights[i] + self.encoder_weights[i + 1]
            h = self._activation(h, self.config.activation)
            h = h * (1 - self.config.dropout_rate)
        return h
    
    def decode(self, z: np.ndarray) -> np.ndarray:
        h = z
        for i in range(0, len(self.decoder_weights), 2):
            h = h @ self.decoder_weights[i] + self.decoder_weights[i + 1]
            if i < len(self.decoder_weights) - 2:
                h = self._activation(h, self.config.activation)
        return h
    
    def reverse_distill(self, features: np.ndarray, 
                       teacher_features: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if teacher_features is None:
            teacher_features = features + np.random.randn(*features.shape) * 0.01
        
        combined = np.concatenate([features, teacher_features], axis=-1)
        
        latent = self.encode(combined)
        
        reconstructed = self.decode(latent)
        
        return latent, reconstructed
    
    def get_importance_scores(self, latent: np.ndarray) -> np.ndarray:
        abs_latent = np.abs(latent)
        return abs_latent / (np.sum(abs_latent) + 1e-8)


class FeatureDistiller:
    def __init__(self, config: FeatureDistillationConfig, logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger if logger else logging.getLogger("apeiron.distiller")
        
        set_random_seeds(config.learning_rate)
        
        self.extractor = HybridFeatureExtractor(config)
        self.distillation_network = ReverseDistillationNetwork(config, self.logger)
        
        self.feature_history: List[np.ndarray] = []
        self.distillation_history: List[Dict[str, float]] = []
        
        self.logger.info(f"Feature distiller initialized with latent dimension: {config.latent_dim}")
    
    def distill(self, input_data: Any, 
                teacher_features: Optional[np.ndarray] = None) -> LatentRepresentation:
        self.logger.debug(f"Distilling features from input type: {type(input_data).__name__}")
        
        raw_features = self.extractor.extract(input_data)
        
        if raw_features.ndim == 1:
            raw_features = raw_features.reshape(1, -1)
        
        latent_vector, reconstructed = self.distillation_network.reverse_distill(
            raw_features, teacher_features
        )
        
        importance_scores = self.distillation_network.get_importance_scores(latent_vector[0])
        
        reconstruction_error = float(np.mean((reconstructed - np.concatenate(
            [raw_features, teacher_features if teacher_features is not None else raw_features],
            axis=-1
        )) ** 2))
        
        self.feature_history.append(latent_vector[0].copy())
        self.distillation_history.append({
            "reconstruction_error": reconstruction_error,
            "timestamp": np.datetime64('now').astype(str)
        })
        
        self.logger.debug(f"Feature distillation complete. Reconstruction error: {reconstruction_error:.6f}")
        
        return LatentRepresentation(
            vector=latent_vector[0],
            metadata={
                "reconstruction_error": reconstruction_error,
                "input_type": type(input_data).__name__,
                "raw_feature_mean": float(np.mean(raw_features)),
                "raw_feature_std": float(np.std(raw_features))
            },
            variance=importance_scores
        )
    
    def incremental_distill(self, input_data: Any, 
                            previous_latent: Optional[LatentRepresentation] = None,
                            momentum: float = 0.9) -> LatentRepresentation:
        new_latent = self.distill(input_data)
        
        if previous_latent is not None:
            blended_vector = momentum * previous_latent.vector + (1 - momentum) * new_latent.vector
            
            if previous_latent.variance is not None and new_latent.variance is not None:
                blended_variance = momentum * previous_latent.variance + (1 - momentum) * new_latent.variance
            else:
                blended_variance = new_latent.variance
            
            return LatentRepresentation(
                vector=blended_vector,
                metadata={
                    **new_latent.metadata,
                    "blended": True,
                    "momentum": momentum
                },
                variance=blended_variance
            )
        
        return new_latent
    
    def get_feature_statistics(self) -> Dict[str, Any]:
        if not self.feature_history:
            return {"status": "no_data"}
        
        history_array = np.array(self.feature_history)
        
        return {
            "num_samples": len(self.feature_history),
            "mean_vector": np.mean(history_array, axis=0).tolist(),
            "std_vector": np.std(history_array, axis=0).tolist(),
            "feature_importance": np.mean(np.abs(history_array), axis=0).tolist(),
            "distillation_metrics": self.distillation_history[-10:] if self.distillation_history else []
        }
    
    def reset(self) -> None:
        self.feature_history = []
        self.distillation_history = []
        self.logger.info("Feature distiller reset")
