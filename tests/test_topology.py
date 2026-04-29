import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.topology.generator import (
    TopologyGenerator,
    NetworkArchitecture,
    LayerConfig,
    EvolutionaryTopologyStrategy
)
from apeiron.core.config import TopologyConfig, Configuration


class TestLayerConfig(unittest.TestCase):
    
    def setUp(self):
        self.layer = LayerConfig(
            layer_type="dense",
            units=128,
            activation="relu",
            dropout=0.1,
            use_batch_norm=True,
            metadata={"custom": "value"}
        )
        
    def test_initialization(self):
        self.assertEqual(self.layer.layer_type, "dense")
        self.assertEqual(self.layer.units, 128)
        self.assertEqual(self.layer.activation, "relu")
        self.assertEqual(self.layer.dropout, 0.1)
        self.assertTrue(self.layer.use_batch_norm)
        
    def test_to_dict(self):
        layer_dict = self.layer.to_dict()
        
        self.assertEqual(layer_dict["layer_type"], "dense")
        self.assertEqual(layer_dict["units"], 128)
        self.assertEqual(layer_dict["metadata"]["custom"], "value")
        
    def test_from_dict(self):
        layer_dict = {
            "layer_type": "lstm",
            "units": 64,
            "activation": "tanh",
            "dropout": 0.2,
            "use_batch_norm": False,
            "metadata": {"num_heads": 4}
        }
        
        layer = LayerConfig.from_dict(layer_dict)
        
        self.assertEqual(layer.layer_type, "lstm")
        self.assertEqual(layer.units, 64)
        self.assertEqual(layer.metadata["num_heads"], 4)


class TestNetworkArchitecture(unittest.TestCase):
    
    def setUp(self):
        layers = [
            LayerConfig("dense", 256, "relu", 0.1, True),
            LayerConfig("dense", 128, "relu", 0.1, True),
            LayerConfig("dense", 10, "softmax", 0.0, False)
        ]
        
        self.architecture = NetworkArchitecture(
            layers=layers,
            input_shape=(784,),
            output_shape=(10,),
            fitness=0.85,
            metadata={"task": "classification"}
        )
        
    def test_initialization(self):
        self.assertEqual(len(self.architecture), 3)
        self.assertEqual(self.architecture.input_shape, (784,))
        self.assertEqual(self.architecture.output_shape, (10,))
        self.assertEqual(self.architecture.fitness, 0.85)
        
    def test_to_dict(self):
        arch_dict = self.architecture.to_dict()
        
        self.assertEqual(arch_dict["num_layers"], 3)
        self.assertEqual(len(arch_dict["layers"]), 3)
        self.assertEqual(arch_dict["fitness"], 0.85)
        self.assertIn("total_params", arch_dict)
        
    def test_from_dict(self):
        arch_dict = self.architecture.to_dict()
        restored = NetworkArchitecture.from_dict(arch_dict)
        
        self.assertEqual(len(restored), 3)
        self.assertEqual(restored.input_shape, (784,))
        self.assertEqual(restored.fitness, 0.85)
        
    def test_calculate_total_params(self):
        params = self.architecture._calculate_total_params()
        
        self.assertGreater(params, 0)
        
        expected = (784 * 256 + 256) + (256 * 128 + 128) + (128 * 10 + 10)
        self.assertEqual(params, expected)


class TestEvolutionaryTopologyStrategy(unittest.TestCase):
    
    def setUp(self):
        self.config = TopologyConfig()
        self.logger = type('MockLogger', (), {
            'info': lambda self, msg: None,
            'debug': lambda self, msg: None
        })()
        
        self.strategy = EvolutionaryTopologyStrategy(self.config, self.logger)
        
    def test_initialization(self):
        self.assertIsNotNone(self.strategy.activation_functions)
        self.assertIn("function", self.strategy.task_specific_layers)
        
    def test_select_strategy(self):
        layers = self.strategy._get_layer_types_for_task("code_generation")
        self.assertIn("lstm", layers)
        
        layers = self.strategy._get_layer_types_for_task("unknown_task")
        self.assertEqual(layers, self.strategy.task_specific_layers["default"])
        
    def test_sample_layer(self):
        layer = self.strategy._sample_layer(256, ["dense", "lstm"])
        
        self.assertIn(layer.layer_type, ["dense", "lstm"])
        self.assertGreater(layer.units, 0)
        self.assertIn(layer.activation, self.strategy.activation_functions)
        
    def test_sample_layer_last(self):
        layer = self.strategy._sample_layer(256, ["dense", "lstm"], is_last=True)
        
        self.assertEqual(layer.layer_type, "dense")
        self.assertEqual(layer.activation, "linear")
        
    def test_generate(self):
        latent = np.random.randn(64)
        architecture = self.strategy.generate(latent, "code_generation")
        
        self.assertIsInstance(architecture, NetworkArchitecture)
        self.assertGreaterEqual(len(architecture), self.config.min_layers)
        self.assertLessEqual(len(architecture), self.config.max_layers)
        
    def test_extract_vector(self):
        class MockLatent:
            def __init__(self):
                self.vector = np.array([1.0, 2.0, 3.0])
        
        mock = MockLatent()
        vec = self.strategy._extract_vector(mock)
        
        np.testing.assert_array_equal(vec, np.array([1.0, 2.0, 3.0]))
        
        arr = np.array([4.0, 5.0, 6.0])
        vec = self.strategy._extract_vector(arr)
        np.testing.assert_array_equal(vec, arr)
        
        lst = [7.0, 8.0, 9.0]
        vec = self.strategy._extract_vector(lst)
        np.testing.assert_array_equal(vec, np.array(lst))
        
    def test_mutate(self):
        latent = np.random.randn(64)
        original = self.strategy.generate(latent, "code_generation")
        original_layers = len(original.layers)
        
        mutated = self.strategy.mutate(original)
        
        self.assertIsInstance(mutated, NetworkArchitecture)
        self.assertIn("mutation", mutated.metadata)
        
    def test_crossover(self):
        latent1 = np.random.randn(64)
        latent2 = np.random.randn(64)
        
        parent1 = self.strategy.generate(latent1, "code_generation")
        parent2 = self.strategy.generate(latent2, "code_generation")
        
        child = self.strategy.crossover(parent1, parent2)
        
        self.assertIsInstance(child, NetworkArchitecture)
        self.assertIn("crossover_point", child.metadata)


class TestTopologyGenerator(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        generator = TopologyGenerator(self.config.topology)
        
        self.assertIsNotNone(generator.strategy)
        self.assertEqual(len(generator.population), 0)
        self.assertEqual(len(generator.generation_history), 0)
        
    def test_generate(self):
        generator = TopologyGenerator(self.config.topology)
        
        latent = np.random.randn(64)
        architecture = generator.generate(latent, "code_generation", num_generations=3)
        
        self.assertIsInstance(architecture, NetworkArchitecture)
        self.assertGreater(len(generator.population), 0)
        self.assertGreater(len(generator.generation_history), 0)
        
    def test_initialize_population(self):
        generator = TopologyGenerator(self.config.topology)
        
        self.assertEqual(len(generator.population), 0)
        
        latent = np.random.randn(64)
        generator._initialize_population(latent, "code_generation")
        
        self.assertEqual(len(generator.population), self.config.topology.population_size)
        
    def test_evaluate_population(self):
        generator = TopologyGenerator(self.config.topology)
        
        latent = np.random.randn(64)
        generator._initialize_population(latent, "code_generation")
        
        for arch in generator.population:
            self.assertEqual(arch.fitness, 0.0)
        
        generator._evaluate_population(latent)
        
        for arch in generator.population:
            self.assertGreaterEqual(arch.fitness, 0.0)
            
    def test_calculate_fitness(self):
        generator = TopologyGenerator(self.config.topology)
        
        latent = np.random.randn(64)
        generator._initialize_population(latent, "code_generation")
        
        architecture = generator.population[0]
        fitness = generator._calculate_fitness(architecture, latent)
        
        self.assertGreaterEqual(fitness, 0.0)
        
    def test_evolve_population(self):
        generator = TopologyGenerator(self.config.topology)
        
        latent = np.random.randn(64)
        generator._initialize_population(latent, "code_generation")
        generator._evaluate_population(latent)
        
        original_population = [a.fitness for a in generator.population]
        
        generator._evolve_population()
        
        self.assertEqual(len(generator.population), self.config.topology.population_size)
        
    def test_get_evolution_history(self):
        generator = TopologyGenerator(self.config.topology)
        
        history = generator.get_evolution_history()
        self.assertEqual(len(history), 0)
        
        latent = np.random.randn(64)
        generator.generate(latent, "code_generation", num_generations=3)
        
        history = generator.get_evolution_history()
        self.assertEqual(len(history), 3)
        
    def test_get_population_stats(self):
        generator = TopologyGenerator(self.config.topology)
        
        stats = generator.get_population_stats()
        self.assertEqual(stats["status"], "no_population")
        
        latent = np.random.randn(64)
        generator.generate(latent, "code_generation", num_generations=2)
        
        stats = generator.get_population_stats()
        self.assertEqual(stats["population_size"], self.config.topology.population_size)
        self.assertIn("fitness", stats)
        
    def test_reset(self):
        generator = TopologyGenerator(self.config.topology)
        
        latent = np.random.randn(64)
        generator.generate(latent, "code_generation", num_generations=2)
        
        self.assertGreater(len(generator.population), 0)
        self.assertGreater(len(generator.generation_history), 0)
        
        generator.reset()
        
        self.assertEqual(len(generator.population), 0)
        self.assertEqual(len(generator.generation_history), 0)


if __name__ == "__main__":
    unittest.main()
