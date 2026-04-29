import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.quantum_optimizer.optimizer import (
    QuantumOptimizer,
    OptimizationResult,
    QuantumBit,
    QuantumRegister,
    VariationalQuantumCircuit,
    QuantumAnnealer
)
from apeiron.core.config import QuantumOptimizerConfig, Configuration


class TestQuantumBit(unittest.TestCase):
    
    def test_initialization(self):
        qubit = QuantumBit(0)
        
        self.assertEqual(qubit.qubit_id, 0)
        self.assertIsNotNone(qubit.alpha)
        self.assertIsNotNone(qubit.beta)
        
    def test_initial_state(self):
        theta = np.pi / 2
        phi = 0
        qubit = QuantumBit(1, (theta, phi))
        
        expected_alpha = np.cos(theta / 2)
        expected_beta = np.exp(1j * phi) * np.sin(theta / 2)
        
        self.assertAlmostEqual(abs(qubit.alpha), abs(expected_alpha), places=5)
        self.assertAlmostEqual(abs(qubit.beta), abs(expected_beta), places=5)
        
    def test_normalization(self):
        qubit = QuantumBit(0)
        
        norm = abs(qubit.alpha) ** 2 + abs(qubit.beta) ** 2
        self.assertAlmostEqual(norm, 1.0, places=5)
        
    def test_measure(self):
        qubit = QuantumBit(0)
        
        result = qubit.measure()
        self.assertIn(result, [0, 1])
        
    def test_hadamard(self):
        qubit = QuantumBit(0)
        
        alpha_before = qubit.alpha
        beta_before = qubit.beta
        
        qubit.apply_hadamard()
        
        self.assertNotEqual(qubit.alpha, alpha_before)
        self.assertNotEqual(qubit.beta, beta_before)
        
    def test_rotations(self):
        qubit = QuantumBit(0)
        
        original_alpha = qubit.alpha
        original_beta = qubit.beta
        
        qubit.apply_rotation_x(np.pi)
        qubit.apply_rotation_y(np.pi / 2)
        qubit.apply_rotation_z(np.pi / 4)
        
        self.assertNotEqual(qubit.alpha, original_alpha)
        self.assertNotEqual(qubit.beta, original_beta)
        
    def test_expectation_value(self):
        qubit = QuantumBit(0)
        
        expectation = qubit.get_expectation_value()
        self.assertIsInstance(expectation, float)
        self.assertGreaterEqual(expectation, -1.0)
        self.assertLessEqual(expectation, 1.0)
        
    def test_state_vector(self):
        qubit = QuantumBit(0)
        
        state = qubit.get_state_vector()
        
        self.assertEqual(len(state), 2)
        self.assertAlmostEqual(abs(state[0]), abs(qubit.alpha), places=5)
        self.assertAlmostEqual(abs(state[1]), abs(qubit.beta), places=5)


class TestQuantumRegister(unittest.TestCase):
    
    def test_initialization(self):
        num_qubits = 4
        register = QuantumRegister(num_qubits)
        
        self.assertEqual(register.num_qubits, num_qubits)
        self.assertEqual(len(register.qubits), num_qubits)
        self.assertEqual(len(register.entanglements), 0)
        
    def test_entangle(self):
        register = QuantumRegister(4)
        
        register.entangle(0, 1, 0.8)
        register.entangle(2, 3, 0.5)
        
        self.assertEqual(len(register.entanglements), 2)
        self.assertEqual(register.entanglements[(0, 1)], 0.8)
        self.assertEqual(register.entanglements[(2, 3)], 0.5)
        
    def test_entangle_invalid_qubits(self):
        register = QuantumRegister(2)
        
        register.entangle(-1, 0, 1.0)
        register.entangle(0, 10, 1.0)
        
        self.assertEqual(len(register.entanglements), 0)
        
    def test_apply_all_hadamard(self):
        register = QuantumRegister(3)
        
        alphas_before = [q.alpha for q in register.qubits]
        betas_before = [q.beta for q in register.qubits]
        
        register.apply_all_hadamard()
        
        for i in range(3):
            self.assertNotEqual(register.qubits[i].alpha, alphas_before[i])
            self.assertNotEqual(register.qubits[i].beta, betas_before[i])
            
    def test_measure_all(self):
        register = QuantumRegister(5)
        
        measurements = register.measure_all()
        
        self.assertEqual(len(measurements), 5)
        for m in measurements:
            self.assertIn(m, [0, 1])
            
    def test_expectation_values(self):
        register = QuantumRegister(4)
        
        expectations = register.get_expectation_values()
        
        self.assertEqual(len(expectations), 4)
        for e in expectations:
            self.assertGreaterEqual(e, -1.0)
            self.assertLessEqual(e, 1.0)
            
    def test_parametric_rotation(self):
        register = QuantumRegister(3)
        
        params = np.random.randn(3 * 3 * 3)
        
        expectations_before = register.get_expectation_values()
        
        register.apply_parametric_rotation(params)
        
        expectations_after = register.get_expectation_values()
        
        for i in range(3):
            self.assertNotEqual(expectations_after[i], expectations_before[i])


class TestVariationalQuantumCircuit(unittest.TestCase):
    
    def test_initialization(self):
        num_qubits = 4
        num_layers = 3
        
        vqc = VariationalQuantumCircuit(num_qubits, num_layers, noise_scale=0.1)
        
        self.assertEqual(vqc.num_qubits, num_qubits)
        self.assertEqual(vqc.num_layers, num_layers)
        self.assertEqual(vqc.num_params, num_layers * num_qubits * 3)
        
    def test_forward(self):
        vqc = VariationalQuantumCircuit(4, 2, noise_scale=0.0)
        
        params = np.random.randn(vqc.num_params)
        input_state = np.random.randn(4)
        
        output = vqc.forward(params, input_state)
        
        self.assertEqual(len(output), 4)
        for val in output:
            self.assertGreaterEqual(val, -1.0)
            self.assertLessEqual(val, 1.0)
            
    def test_forward_no_input(self):
        vqc = VariationalQuantumCircuit(4, 2, noise_scale=0.0)
        
        params = np.random.randn(vqc.num_params)
        
        output = vqc.forward(params)
        
        self.assertEqual(len(output), 4)
        
    def test_forward_wrong_params(self):
        vqc = VariationalQuantumCircuit(4, 2, noise_scale=0.0)
        
        wrong_params = np.random.randn(10)
        
        output = vqc.forward(wrong_params)
        
        self.assertEqual(len(output), 4)


class TestQuantumAnnealer(unittest.TestCase):
    
    def test_initialization(self):
        num_qubits = 6
        temperature = 1.5
        noise_scale = 0.1
        
        annealer = QuantumAnnealer(num_qubits, temperature, noise_scale)
        
        self.assertEqual(annealer.num_qubits, num_qubits)
        self.assertEqual(annealer.initial_temperature, temperature)
        self.assertEqual(annealer.current_temperature, temperature)
        
        self.assertIsNotNone(annealer.hamiltonian)
        self.assertIsNotNone(annealer.bias)
        
    def test_calculate_energy(self):
        annealer = QuantumAnnealer(4, 1.0, 0.1)
        
        state = np.array([-1, 1, -1, 1])
        energy = annealer._calculate_energy(state)
        
        self.assertIsInstance(energy, float)
        
    def test_anneal(self):
        annealer = QuantumAnnealer(4, 2.0, 0.1)
        
        def objective(state):
            return -np.sum(state)
        
        best_state, history = annealer.anneal(
            objective,
            num_steps=50,
            cooling_rate=0.95
        )
        
        self.assertEqual(len(best_state), 4)
        self.assertEqual(len(history), 51)
        
        for s in best_state:
            self.assertIn(s, [-1, 1])
            
    def test_temperature_cooling(self):
        annealer = QuantumAnnealer(4, 2.0, 0.1)
        
        initial_temp = annealer.current_temperature
        
        def objective(state):
            return np.sum(state ** 2)
        
        annealer.anneal(
            objective,
            num_steps=100,
            cooling_rate=0.95
        )
        
        self.assertLess(annealer.current_temperature, initial_temp)


class TestOptimizationResult(unittest.TestCase):
    
    def test_initialization(self):
        params = np.random.randn(100)
        history = [0.5, 0.4, 0.3, 0.25, 0.2]
        metrics = {"num_qubits": 8, "improvement": 0.3}
        
        result = OptimizationResult(
            optimal_params=params,
            loss_history=history,
            quantum_metrics=metrics,
            metadata={"task": "test"},
            converged=True
        )
        
        np.testing.assert_array_equal(result.optimal_params, params)
        self.assertEqual(result.loss_history, history)
        self.assertEqual(result.quantum_metrics["num_qubits"], 8)
        self.assertTrue(result.converged)
        
    def test_to_dict(self):
        params = np.array([1.0, 2.0, 3.0])
        history = [0.5, 0.4, 0.3]
        
        result = OptimizationResult(
            optimal_params=params,
            loss_history=history,
            quantum_metrics={},
            converged=True
        )
        
        result_dict = result.to_dict()
        
        self.assertEqual(result_dict["final_loss"], 0.3)
        self.assertTrue(result_dict["converged"])
        self.assertEqual(result_dict["optimal_params"], [1.0, 2.0, 3.0])


class TestQuantumOptimizer(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        self.assertIsNotNone(optimizer.vqc)
        if self.config.quantum_optimizer.use_quantum_annealing:
            self.assertIsNotNone(optimizer.annealer)
        self.assertEqual(len(optimizer.optimization_history), 0)
        
    def test_optimize(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        latent = np.random.randn(64)
        
        result = optimizer.optimize(
            latent,
            architecture=None,
            epochs=5
        )
        
        self.assertIn("params", result)
        self.assertIn("history", result)
        self.assertIn("result", result)
        self.assertIn("metrics", result)
        
        self.assertIsInstance(result["params"], np.ndarray)
        self.assertIsInstance(result["history"], list)
        
    def test_extract_vector(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        class MockLatent:
            def __init__(self):
                self.vector = np.array([1.0, 2.0, 3.0])
        
        mock = MockLatent()
        vec = optimizer._extract_vector(mock)
        np.testing.assert_array_equal(vec, np.array([1.0, 2.0, 3.0]))
        
        arr = np.array([4.0, 5.0, 6.0])
        vec = optimizer._extract_vector(arr)
        np.testing.assert_array_equal(vec, arr)
        
    def test_initialize_params(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        latent = np.random.randn(64)
        params = optimizer._initialize_params(latent)
        
        self.assertGreater(len(params), 0)
        
    def test_check_convergence(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        converging_history = [1.0, 0.9, 0.85, 0.82, 0.81, 0.805, 0.802, 0.801, 0.8005, 0.8002]
        self.assertTrue(optimizer._check_convergence(converging_history, patience=5))
        
        improving_history = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
        self.assertFalse(optimizer._check_convergence(improving_history, patience=5))
        
        short_history = [1.0, 0.9]
        self.assertFalse(optimizer._check_convergence(short_history, patience=5))
        
    def test_get_optimization_stats(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        stats = optimizer.get_optimization_stats()
        self.assertEqual(stats["status"], "no_optimizations")
        
        latent = np.random.randn(64)
        optimizer.optimize(latent, epochs=3)
        
        stats = optimizer.get_optimization_stats()
        self.assertEqual(stats["num_optimizations"], 1)
        self.assertIn("vqc_info", stats)
        
    def test_reset(self):
        optimizer = QuantumOptimizer(self.config.quantum_optimizer)
        
        latent = np.random.randn(64)
        optimizer.optimize(latent, epochs=3)
        
        self.assertGreater(len(optimizer.optimization_history), 0)
        
        optimizer.reset()
        
        self.assertEqual(len(optimizer.optimization_history), 0)
        self.assertIsNone(optimizer.best_params)


if __name__ == "__main__":
    unittest.main()
