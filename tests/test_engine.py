import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron import ApeironEngine, Configuration
from apeiron.core.engine import ExecutionResult
from apeiron.feature_distillation.distiller import FeatureDistiller
from apeiron.topology.generator import TopologyGenerator
from apeiron.quantum_optimizer.optimizer import QuantumOptimizer
from apeiron.latent_space.explorer import LatentSpaceExplorer
from apeiron.code_generation.generator import CodeGenerator
from apeiron.physics_constraints.constraints import PhysicsConstraintEngine


class TestExecutionResult(unittest.TestCase):
    
    def test_initialization(self):
        result = ExecutionResult(
            success=True,
            generated_code="def test(): pass",
            latent_representation=np.random.randn(64),
            network_architecture=None,
            optimization_history=[{"loss": 0.5}],
            physics_validation={"valid": True},
            metadata={"test": True},
            error_message=None
        )
        
        self.assertTrue(result.success)
        self.assertEqual(result.generated_code, "def test(): pass")
        self.assertEqual(result.error_message, None)
        
    def test_initialization_failure(self):
        result = ExecutionResult(
            success=False,
            error_message="Something went wrong"
        )
        
        self.assertFalse(result.success)
        self.assertEqual(result.error_message, "Something went wrong")


class TestApeironEngine(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        engine = ApeironEngine(self.config)
        
        self.assertIsNotNone(engine.feature_distiller)
        self.assertIsNotNone(engine.topology_generator)
        self.assertIsNotNone(engine.quantum_optimizer)
        self.assertIsNotNone(engine.latent_space_explorer)
        self.assertIsNotNone(engine.code_generator)
        self.assertIsNotNone(engine.physics_engine)
        
    def test_validate_config(self):
        engine = ApeironEngine(self.config)
        
        valid_config = Configuration()
        self.assertIsNotNone(valid_config)
        
    def test_get_version(self):
        engine = ApeironEngine(self.config)
        
        version = engine._get_version()
        
        self.assertIsInstance(version, str)
        
    def test_extract_vector(self):
        engine = ApeironEngine(self.config)
        
        class MockLatent:
            def __init__(self):
                self.vector = np.random.randn(128)
        
        mock = MockLatent()
        vec = engine._extract_vector(mock)
        
        self.assertEqual(len(vec), 128)
        
        arr = np.random.randn(64)
        vec = engine._extract_vector(arr)
        
        self.assertEqual(len(vec), 64)
        
    def test_process(self):
        engine = ApeironEngine(self.config)
        
        input_data = {
            "task": "test optimization",
            "description": "Simple test task",
            "dimensions": 5
        }
        
        result = engine.process(
            input_data,
            task_type="optimization"
        )
        
        self.assertIsInstance(result, ExecutionResult)
        self.assertTrue(result.success)
        
    def test_process_text_input(self):
        engine = ApeironEngine(self.config)
        
        text_input = "Create a function to calculate the sum of two numbers"
        
        result = engine.process(
            text_input,
            task_type="code_generation"
        )
        
        self.assertIsInstance(result, ExecutionResult)
        self.assertTrue(result.success)
        
    def test_process_numeric_input(self):
        engine = ApeironEngine(self.config)
        
        numeric_input = np.random.randn(100)
        
        result = engine.process(
            numeric_input,
            task_type="neural_network"
        )
        
        self.assertIsInstance(result, ExecutionResult)
        self.assertTrue(result.success)
        
    def test_extract_features(self):
        engine = ApeironEngine(self.config)
        
        input_data = "Test input for feature extraction"
        
        features = engine._extract_features(input_data)
        
        self.assertIsNotNone(features)
        
    def test_generate_topology(self):
        engine = ApeironEngine(self.config)
        
        latent = np.random.randn(64)
        
        architecture = engine._generate_topology(latent, "code_generation")
        
        self.assertIsNotNone(architecture)
        
    def test_optimize_parameters(self):
        engine = ApeironEngine(self.config)
        
        latent = np.random.randn(64)
        
        result = engine._optimize_parameters(latent, None, None)
        
        self.assertIsInstance(result, dict)
        self.assertIn("params", result)
        
    def test_explore_latent_space(self):
        engine = ApeironEngine(self.config)
        
        latent = np.random.randn(128)
        params = {"params": np.random.randn(100)}
        
        result = engine._explore_latent_space(latent, params, "code_generation")
        
        self.assertIsNotNone(result)
        
    def test_generate_output(self):
        engine = ApeironEngine(self.config)
        
        latent = np.random.randn(128)
        
        code = engine._generate_output(latent, "code_generation", None)
        
        self.assertIsInstance(code, str)
        self.assertGreater(len(code), 0)
        
    def test_validate_physics(self):
        engine = ApeironEngine(self.config)
        
        output = {
            "type": "beam",
            "material": "steel",
            "length": 5.0,
            "width": 0.3,
            "height": 0.5,
            "load": 5000.0
        }
        
        result = engine._validate_physics(output, None)
        
        self.assertIsInstance(result, dict)
        self.assertIn("valid", result)
        
    def test_adaptive_refine(self):
        engine = ApeironEngine(self.config)
        
        initial_result = ExecutionResult(
            success=True,
            generated_code="def initial(): pass",
            latent_representation=np.random.randn(128),
            metadata={"task_type": "code_generation"}
        )
        
        feedback = {
            "score": 0.7,
            "direction": np.ones(128) * 0.1
        }
        
        refined = engine.adaptive_refine(
            initial_result,
            feedback,
            iterations=2
        )
        
        self.assertIsInstance(refined, ExecutionResult)
        self.assertEqual(refined.metadata["refinement_iterations"], 2)
        
    def test_get_component_status(self):
        engine = ApeironEngine(self.config)
        
        status = engine.get_component_status()
        
        self.assertIn("feature_distiller", status)
        self.assertIn("topology_generator", status)
        self.assertIn("quantum_optimizer", status)
        self.assertIn("latent_space_explorer", status)
        self.assertIn("code_generator", status)
        self.assertIn("physics_engine", status)
        
        for component, info in status.items():
            self.assertEqual(info["status"], "ready")
            self.assertIn("config", info)


class TestEngineIntegration(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        self.config.feature_distillation.latent_dim = 64
        self.config.topology.population_size = 10
        self.config.quantum_optimizer.epochs = 5
        self.config.latent_space.walk_steps = 10
        self.config.latent_space.num_walkers = 5
        
    def test_full_code_generation_pipeline(self):
        engine = ApeironEngine(self.config)
        
        input_data = {
            "description": "Create a data processing function",
            "requirements": ["handle lists", "return dictionary"],
            "example_input": [1, 2, 3, 4, 5]
        }
        
        result = engine.process(
            input_data,
            task_type="code_generation"
        )
        
        self.assertTrue(result.success)
        self.assertIsNotNone(result.generated_code)
        self.assertIsNotNone(result.latent_representation)
        self.assertIsNotNone(result.network_architecture)
        
        self.assertIn("feature_extraction_time", result.metadata)
        self.assertIn("topology_generation_time", result.metadata)
        self.assertIn("optimization_time", result.metadata)
        self.assertIn("latent_exploration_time", result.metadata)
        self.assertIn("generation_time", result.metadata)
        self.assertIn("total_time", result.metadata)
        
    def test_full_optimization_pipeline(self):
        engine = ApeironEngine(self.config)
        
        input_data = np.random.randn(50)
        
        result = engine.process(
            input_data,
            task_type="optimization"
        )
        
        self.assertTrue(result.success)
        self.assertIsNotNone(result.optimization_history)
        
    def test_full_structural_design_pipeline(self):
        engine = ApeironEngine(self.config)
        
        input_data = {
            "structure_type": "bridge",
            "material": "steel",
            "span_length": 25.0,
            "design_load": 500000.0
        }
        
        result = engine.process(
            input_data,
            task_type="structural_design"
        )
        
        self.assertTrue(result.success)
        
    def test_refinement_loop(self):
        engine = ApeironEngine(self.config)
        
        input_data = "Create a simple function"
        
        initial_result = engine.process(
            input_data,
            task_type="code_generation"
        )
        
        self.assertTrue(initial_result.success)
        
        feedback = {
            "score": 0.6,
            "direction": np.random.randn(128)
        }
        
        refined_result = engine.adaptive_refine(
            initial_result,
            feedback,
            iterations=3
        )
        
        self.assertTrue(refined_result.success)
        
    def test_multiple_task_types(self):
        engine = ApeironEngine(self.config)
        
        task_types = [
            "code_generation",
            "optimization",
            "neural_network",
            "data_processing",
            "structural_design"
        ]
        
        for task_type in task_types:
            with self.subTest(task_type=task_type):
                result = engine.process(
                    f"Test input for {task_type}",
                    task_type=task_type
                )
                
                self.assertTrue(result.success)


if __name__ == "__main__":
    unittest.main()
