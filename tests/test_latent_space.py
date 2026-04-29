import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.latent_space.explorer import (
    LatentSpaceExplorer,
    LatentWalkResult,
    ExplorationPath,
    NonlinearMapper,
    LatentWalker,
    WalkStrategy
)
from apeiron.core.config import LatentSpaceConfig, Configuration


class TestExplorationPath(unittest.TestCase):
    
    def setUp(self):
        self.points = [np.random.randn(128) for _ in range(10)]
        self.scores = [float(i) for i in range(10)]
        self.step_sizes = [0.1 * i for i in range(9)]
        
        self.path = ExplorationPath(
            points=self.points,
            scores=self.scores,
            step_sizes=self.step_sizes,
            metadata={"walker_id": 0}
        )
        
    def test_initialization(self):
        self.assertEqual(len(self.path), 10)
        self.assertEqual(self.path.metadata["walker_id"], 0)
        
    def test_get_best_point(self):
        best_point, best_score = self.path.get_best_point()
        
        self.assertEqual(best_score, 9.0)
        np.testing.assert_array_equal(best_point, self.points[9])
        
    def test_get_best_point_empty(self):
        empty_path = ExplorationPath(
            points=[],
            scores=[],
            step_sizes=[]
        )
        
        with self.assertRaises(ValueError):
            empty_path.get_best_point()
            
    def test_to_dict(self):
        path_dict = self.path.to_dict()
        
        self.assertEqual(path_dict["num_points"], 10)
        self.assertEqual(path_dict["best_score"], 9.0)
        self.assertEqual(path_dict["mean_score"], 4.5)
        self.assertEqual(len(path_dict["points"]), 10)


class TestLatentWalkResult(unittest.TestCase):
    
    def test_initialization(self):
        final_point = np.random.randn(128)
        path = ExplorationPath(
            points=[np.random.randn(128) for _ in range(5)],
            scores=[1.0, 2.0, 3.0, 4.0, 5.0],
            step_sizes=[0.1] * 4
        )
        
        result = LatentWalkResult(
            final_point=final_point,
            path=path,
            explored_regions=[{"curvature": 0.5}],
            metadata={"task": "test"}
        )
        
        np.testing.assert_array_equal(result.final_point, final_point)
        self.assertEqual(len(result.explored_regions), 1)
        
    def test_to_dict(self):
        final_point = np.array([1.0, 2.0, 3.0])
        path = ExplorationPath(
            points=[final_point],
            scores=[1.0],
            step_sizes=[]
        )
        
        result = LatentWalkResult(
            final_point=final_point,
            path=path,
            explored_regions=[]
        )
        
        result_dict = result.to_dict()
        
        self.assertEqual(result_dict["final_point"], [1.0, 2.0, 3.0])
        self.assertIn("path", result_dict)


class TestNonlinearMapper(unittest.TestCase):
    
    def test_initialization(self):
        mapper = NonlinearMapper(
            input_dim=64,
            output_dim=64,
            num_layers=3
        )
        
        self.assertEqual(mapper.input_dim, 64)
        self.assertEqual(mapper.output_dim, 64)
        self.assertEqual(len(mapper.weights), 3)
        
    def test_map_forward(self):
        mapper = NonlinearMapper(64, 64, 2)
        
        x = np.random.randn(64)
        mapped = mapper.map_forward(x)
        
        self.assertEqual(len(mapped), 64)
        
    def test_map_backward(self):
        mapper = NonlinearMapper(64, 64, 2)
        
        z = np.random.randn(64)
        reconstructed = mapper.map_backward(z)
        
        self.assertEqual(len(reconstructed), 64)
        
    def test_activation(self):
        mapper = NonlinearMapper(64, 64, 2)
        
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        
        leaky = mapper._activation(x, "leaky_relu")
        self.assertGreaterEqual(leaky[0], -0.02)
        
        tanh = mapper._activation(x, "tanh")
        self.assertTrue(np.all(tanh >= -1.0) and np.all(tanh <= 1.0))
        
    def test_get_manifold_curvature(self):
        mapper = NonlinearMapper(8, 8, 2)
        
        point = np.random.randn(8)
        curvature = mapper.get_manifold_curvature(point)
        
        self.assertIsInstance(curvature, float)
        self.assertGreaterEqual(curvature, 0.0)


class TestLatentWalker(unittest.TestCase):
    
    def test_initialization(self):
        start_point = np.random.randn(128)
        config = LatentSpaceConfig()
        
        walker = LatentWalker(
            walker_id=0,
            start_point=start_point,
            config=config
        )
        
        self.assertEqual(walker.walker_id, 0)
        np.testing.assert_array_equal(walker.current_position, start_point)
        self.assertEqual(len(walker.path), 1)
        
    def test_random_direction(self):
        config = LatentSpaceConfig()
        walker = LatentWalker(0, np.random.randn(128), config)
        
        direction = walker._random_direction(64)
        
        self.assertEqual(len(direction), 64)
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0, places=5)
        
    def test_levy_step(self):
        config = LatentSpaceConfig()
        walker = LatentWalker(0, np.random.randn(128), config)
        
        step = walker._levy_step(alpha=1.5)
        
        self.assertIsInstance(step, float)
        
    def test_take_step_random(self):
        config = LatentSpaceConfig()
        config.walk_steps = 10
        config.step_size = 0.1
        
        walker = LatentWalker(0, np.zeros(128), config)
        
        original_position = walker.current_position.copy()
        
        new_position = walker.take_step(WalkStrategy.RANDOM)
        
        self.assertFalse(np.array_equal(new_position, original_position))
        self.assertEqual(len(walker.path), 2)
        
    def test_take_step_with_score(self):
        config = LatentSpaceConfig()
        walker = LatentWalker(0, np.zeros(128), config)
        
        def score_fn(point):
            return -np.sum(point ** 2)
        
        walker.take_step(WalkStrategy.METROPOLIS, score_fn=score_fn)
        
        self.assertEqual(len(walker.scores), 1)
        
    def test_take_step_with_gradient(self):
        config = LatentSpaceConfig()
        walker = LatentWalker(0, np.zeros(128), config)
        
        def gradient_fn(point):
            return -2 * point
        
        walker.take_step(WalkStrategy.GRADIENT_GUIDED, gradient_fn=gradient_fn)
        
        self.assertEqual(len(walker.path), 2)
        
    def test_get_path(self):
        config = LatentSpaceConfig()
        walker = LatentWalker(0, np.zeros(128), config)
        
        for _ in range(5):
            walker.take_step(WalkStrategy.RANDOM)
        
        path = walker.get_path()
        
        self.assertIsInstance(path, ExplorationPath)
        self.assertEqual(len(path), 6)
        self.assertEqual(path.metadata["walker_id"], 0)


class TestWalkStrategy(unittest.TestCase):
    
    def test_strategy_values(self):
        strategies = list(WalkStrategy)
        
        self.assertEqual(len(strategies), 5)
        self.assertIn(WalkStrategy.RANDOM, strategies)
        self.assertIn(WalkStrategy.HYBRID, strategies)
        
    def test_strategy_names(self):
        self.assertEqual(WalkStrategy.RANDOM.value, "random")
        self.assertEqual(WalkStrategy.LEVI_FLIGHT.value, "levi_flight")
        self.assertEqual(WalkStrategy.METROPOLIS.value, "metropolis")
        self.assertEqual(WalkStrategy.GRADIENT_GUIDED.value, "gradient_guided")
        self.assertEqual(WalkStrategy.HYBRID.value, "hybrid")


class TestLatentSpaceExplorer(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        self.assertIsNotNone(explorer.mapper)
        self.assertEqual(len(explorer.walkers), 0)
        self.assertEqual(len(explorer.exploration_history), 0)
        
    def test_extract_vector(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        class MockLatent:
            def __init__(self):
                self.vector = np.random.randn(128)
        
        mock = MockLatent()
        vec = explorer._extract_vector(mock)
        
        self.assertEqual(len(vec), self.config.latent_space.dimension)
        
    def test_extract_vector_padding(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        short_vec = np.random.randn(64)
        result = explorer._extract_vector(short_vec)
        
        self.assertEqual(len(result), self.config.latent_space.dimension)
        
        long_vec = np.random.randn(256)
        result = explorer._extract_vector(long_vec)
        
        self.assertEqual(len(result), self.config.latent_space.dimension)
        
    def test_initialize_walkers(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        start_point = np.random.randn(128)
        explorer._initialize_walkers(start_point)
        
        self.assertEqual(len(explorer.walkers), self.config.latent_space.num_walkers)
        
        for i, walker in enumerate(explorer.walkers):
            self.assertEqual(walker.walker_id, i)
            
    def test_select_strategy(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        self.assertEqual(explorer._select_strategy("code_generation"), WalkStrategy.HYBRID)
        self.assertEqual(explorer._select_strategy("creative"), WalkStrategy.LEVI_FLIGHT)
        self.assertEqual(explorer._select_strategy("optimization"), WalkStrategy.GRADIENT_GUIDED)
        self.assertEqual(explorer._select_strategy("unknown"), WalkStrategy.HYBRID)
        
    def test_explore(self):
        config = Configuration()
        config.latent_space.walk_steps = 5
        config.latent_space.num_walkers = 2
        
        explorer = LatentSpaceExplorer(config.latent_space)
        
        start_point = np.random.randn(128)
        
        result = explorer.explore(
            start_point,
            {"params": np.random.randn(10)},
            task_type="code_generation"
        )
        
        self.assertIsInstance(result, LatentWalkResult)
        self.assertGreater(len(result.explored_regions), 0)
        self.assertEqual(len(explorer.exploration_history), 1)
        
    def test_refine(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        point = np.random.randn(128)
        feedback = {
            "score": 0.8,
            "direction": np.ones(128) * 0.1
        }
        
        refined = explorer.refine(point, feedback, num_iterations=3)
        
        self.assertEqual(len(refined), 128)
        
    def test_refine_no_direction(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        point = np.random.randn(128)
        
        feedback_positive = {"score": 0.8}
        refined_positive = explorer.refine(point, feedback_positive, num_iterations=2)
        
        feedback_negative = {"score": -0.5}
        refined_negative = explorer.refine(point, feedback_negative, num_iterations=2)
        
        self.assertEqual(len(refined_positive), 128)
        self.assertEqual(len(refined_negative), 128)
        
    def test_get_manifold_statistics(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        points = [np.random.randn(128) for _ in range(10)]
        stats = explorer.get_manifold_statistics(points)
        
        self.assertEqual(stats["num_points"], 10)
        self.assertIn("curvature", stats)
        self.assertIn("mapped_space", stats)
        
    def test_get_manifold_statistics_empty(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        stats = explorer.get_manifold_statistics([])
        
        self.assertEqual(stats["status"], "no_points")
        
    def test_get_exploration_stats(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        stats = explorer.get_exploration_stats()
        self.assertEqual(stats["status"], "no_explorations")
        
        start_point = np.random.randn(128)
        explorer.explore(start_point, {}, task_type="test")
        
        stats = explorer.get_exploration_stats()
        self.assertEqual(stats["num_explorations"], 1)
        
    def test_reset(self):
        explorer = LatentSpaceExplorer(self.config.latent_space)
        
        start_point = np.random.randn(128)
        explorer.explore(start_point, {}, task_type="test")
        
        self.assertGreater(len(explorer.exploration_history), 0)
        
        explorer.reset()
        
        self.assertEqual(len(explorer.walkers), 0)
        self.assertEqual(len(explorer.exploration_history), 0)


if __name__ == "__main__":
    unittest.main()
