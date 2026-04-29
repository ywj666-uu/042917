import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.feature_distillation.distiller import (
    FeatureDistiller, 
    LatentRepresentation,
    TextFeatureExtractor,
    NumericFeatureExtractor,
    ImageFeatureExtractor,
    HybridFeatureExtractor,
    ReverseDistillationNetwork
)
from apeiron.core.config import FeatureDistillationConfig, Configuration


class TestLatentRepresentation(unittest.TestCase):
    
    def setUp(self):
        self.vector = np.random.randn(64)
        self.metadata = {"source": "test"}
        self.variance = np.random.rand(64)
        
    def test_initialization(self):
        rep = LatentRepresentation(
            vector=self.vector,
            metadata=self.metadata,
            variance=self.variance
        )
        
        self.assertEqual(len(rep), 64)
        self.assertEqual(rep.metadata["source"], "test")
        np.testing.assert_array_equal(rep.to_numpy(), self.vector)
        
    def test_importance_scores(self):
        rep = LatentRepresentation(
            vector=self.vector,
            variance=self.variance
        )
        
        importance = rep.get_importance_scores()
        self.assertEqual(len(importance), 64)
        self.assertTrue(np.all(importance >= 0))
        
    def test_importance_scores_no_variance(self):
        rep = LatentRepresentation(vector=self.vector)
        
        importance = rep.get_importance_scores()
        expected = np.ones(64) / 64
        np.testing.assert_array_almost_equal(importance, expected)


class TestFeatureExtractors(unittest.TestCase):
    
    def setUp(self):
        self.config = FeatureDistillationConfig()
        
    def test_text_extractor(self):
        extractor = TextFeatureExtractor(self.config)
        
        text = "Hello, this is a test input."
        features = extractor.extract(text)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(text))
        
    def test_text_extractor_list(self):
        extractor = TextFeatureExtractor(self.config)
        
        texts = ["First text", "Second text", "Third text"]
        features = extractor.extract(texts)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(texts))
        
    def test_numeric_extractor(self):
        extractor = NumericFeatureExtractor(self.config)
        
        arr = np.random.randn(100)
        features = extractor.extract(arr)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(arr))
        
    def test_numeric_extractor_list(self):
        extractor = NumericFeatureExtractor(self.config)
        
        values = [1.0, 2.5, 3.7, 4.2, 5.0]
        features = extractor.extract(values)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(values))
        
    def test_numeric_extractor_scalar(self):
        extractor = NumericFeatureExtractor(self.config)
        
        scalar = 42.5
        features = extractor.extract(scalar)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(scalar))
        
    def test_image_extractor(self):
        extractor = ImageFeatureExtractor(self.config)
        
        img = np.random.rand(64, 64, 3)
        features = extractor.extract(img)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(img))
        
    def test_image_extractor_grayscale(self):
        extractor = ImageFeatureExtractor(self.config)
        
        img = np.random.rand(64, 64)
        features = extractor.extract(img)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(img))
        
    def test_hybrid_extractor_dict(self):
        extractor = HybridFeatureExtractor(self.config)
        
        data = {
            "description": "Test data",
            "values": [1.0, 2.0, 3.0],
            "count": 5
        }
        
        features = extractor.extract(data)
        
        self.assertEqual(len(features), self.config.latent_dim)
        self.assertTrue(extractor.supports(data))
        
    def test_extractor_supports_false(self):
        extractor = TextFeatureExtractor(self.config)
        
        class CustomClass:
            pass
        
        self.assertFalse(extractor.supports(CustomClass()))


class TestReverseDistillationNetwork(unittest.TestCase):
    
    def setUp(self):
        self.config = FeatureDistillationConfig()
        self.logger = type('MockLogger', (), {
            'info': lambda self, msg: None,
            'debug': lambda self, msg: None
        })()
        
    def test_initialization(self):
        network = ReverseDistillationNetwork(self.config, self.logger)
        
        self.assertIsNotNone(network.encoder_weights)
        self.assertIsNotNone(network.decoder_weights)
        
    def test_activation(self):
        network = ReverseDistillationNetwork(self.config, self.logger)
        
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        
        leaky_relu = network._activation(x, "leaky_relu")
        self.assertTrue(np.all(leaky_relu >= -0.02))
        
        tanh = network._activation(x, "tanh")
        self.assertTrue(np.all(tanh >= -1.0) and np.all(tanh <= 1.0))
        
    def test_encode_decode(self):
        network = ReverseDistillationNetwork(self.config, self.logger)
        
        input_vec = np.random.randn(1, self.config.latent_dim * 2)
        
        encoded = network.encode(input_vec)
        self.assertEqual(encoded.shape, (1, self.config.latent_dim))
        
        decoded = network.decode(encoded)
        self.assertEqual(decoded.shape, (1, self.config.latent_dim * 2))
        
    def test_reverse_distill(self):
        network = ReverseDistillationNetwork(self.config, self.logger)
        
        features = np.random.randn(1, self.config.latent_dim)
        teacher = np.random.randn(1, self.config.latent_dim)
        
        latent, reconstructed = network.reverse_distill(features, teacher)
        
        self.assertEqual(latent.shape, (1, self.config.latent_dim))
        self.assertEqual(reconstructed.shape, (1, self.config.latent_dim * 2))
        
    def test_importance_scores(self):
        network = ReverseDistillationNetwork(self.config, self.logger)
        
        latent = np.random.randn(self.config.latent_dim)
        scores = network.get_importance_scores(latent)
        
        self.assertEqual(len(scores), self.config.latent_dim)
        self.assertAlmostEqual(np.sum(scores), 1.0, places=5)


class TestFeatureDistiller(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        self.assertIsNotNone(distiller.extractor)
        self.assertIsNotNone(distiller.distillation_network)
        self.assertEqual(len(distiller.feature_history), 0)
        
    def test_distill_text(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        text = "Create a neural network for image classification"
        result = distiller.distill(text)
        
        self.assertIsInstance(result, LatentRepresentation)
        self.assertEqual(len(result.vector), self.config.feature_distillation.latent_dim)
        self.assertIn("reconstruction_error", result.metadata)
        self.assertGreater(len(distiller.feature_history), 0)
        
    def test_distill_numeric(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        arr = np.random.randn(100)
        result = distiller.distill(arr)
        
        self.assertIsInstance(result, LatentRepresentation)
        self.assertEqual(len(result.vector), self.config.feature_distillation.latent_dim)
        
    def test_distill_dict(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        data = {
            "task": "optimization",
            "dimensions": 10,
            "constraints": ["x > 0", "sum(x) = 1"],
            "values": np.random.randn(5)
        }
        
        result = distiller.distill(data)
        
        self.assertIsInstance(result, LatentRepresentation)
        
    def test_incremental_distill(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        first = distiller.distill("First input")
        second = distiller.incremental_distill("Second input", first, momentum=0.8)
        
        self.assertIsInstance(second, LatentRepresentation)
        self.assertTrue(second.metadata.get("blended", False))
        
    def test_incremental_distill_no_previous(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        result = distiller.incremental_distill("Test input", None)
        
        self.assertIsInstance(result, LatentRepresentation)
        self.assertFalse(result.metadata.get("blended", False))
        
    def test_get_feature_statistics(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        stats = distiller.get_feature_statistics()
        self.assertEqual(stats["status"], "no_data")
        
        distiller.distill("Test input")
        
        stats = distiller.get_feature_statistics()
        self.assertEqual(stats["num_samples"], 1)
        self.assertIn("mean_vector", stats)
        
    def test_reset(self):
        distiller = FeatureDistiller(self.config.feature_distillation)
        
        distiller.distill("Test input")
        self.assertGreater(len(distiller.feature_history), 0)
        
        distiller.reset()
        self.assertEqual(len(distiller.feature_history), 0)


if __name__ == "__main__":
    unittest.main()
