import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apeiron.code_generation.generator import (
    CodeGenerator,
    GeneratedCode,
    CodeSequence,
    CodeType,
    CodeTokenizer,
    LatentToCodeMapper,
    SemanticValidator
)
from apeiron.core.config import CodeGenerationConfig, Configuration


class TestCodeSequence(unittest.TestCase):
    
    def setUp(self):
        self.tokens = ["d", "e", "f", " ", "=", " ", "1", "2", "3"]
        self.log_probs = [-0.1, -0.2, -0.15, -0.05, -0.1, -0.05, -0.2, -0.1, -0.15]
        
        self.sequence = CodeSequence(
            tokens=self.tokens,
            log_probs=self.log_probs,
            metadata={"source": "test"}
        )
        
    def test_initialization(self):
        self.assertEqual(len(self.sequence), 9)
        self.assertEqual(self.sequence.metadata["source"], "test")
        
    def test_to_string(self):
        result = self.sequence.to_string()
        self.assertEqual(result, "def = 123")
        
    def test_get_mean_probability(self):
        mean_prob = self.sequence.get_mean_probability()
        
        expected = np.mean(np.exp(self.log_probs))
        self.assertAlmostEqual(mean_prob, expected, places=5)
        
    def test_get_mean_probability_empty(self):
        empty_sequence = CodeSequence(tokens=[], log_probs=[])
        self.assertEqual(empty_sequence.get_mean_probability(), 0.0)


class TestGeneratedCode(unittest.TestCase):
    
    def test_initialization(self):
        code = "def test():\n    return 1"
        
        generated = GeneratedCode(
            code=code,
            code_type="function",
            semantic_score=0.85,
            syntax_valid=True,
            sequence=None,
            metadata={"generated_by": "test"}
        )
        
        self.assertEqual(generated.code, code)
        self.assertEqual(generated.code_type, "function")
        self.assertEqual(generated.semantic_score, 0.85)
        self.assertTrue(generated.syntax_valid)
        
    def test_to_dict(self):
        code = "def test():\n    pass"
        sequence = CodeSequence(
            tokens=["d", "e", "f"],
            log_probs=[-0.1, -0.1, -0.1]
        )
        
        generated = GeneratedCode(
            code=code,
            code_type="function",
            semantic_score=0.9,
            syntax_valid=True,
            sequence=sequence
        )
        
        result_dict = generated.to_dict()
        
        self.assertEqual(result_dict["code"], code)
        self.assertEqual(result_dict["code_type"], "function")
        self.assertEqual(result_dict["semantic_score"], 0.9)
        self.assertTrue(result_dict["syntax_valid"])
        self.assertEqual(result_dict["sequence_length"], 3)
        self.assertAlmostEqual(result_dict["mean_probability"], np.exp(-0.1))


class TestCodeType(unittest.TestCase):
    
    def test_code_type_values(self):
        types = list(CodeType)
        
        self.assertEqual(len(types), 6)
        self.assertIn(CodeType.FUNCTION, types)
        self.assertIn(CodeType.NEURAL_NETWORK, types)
        
    def test_code_type_names(self):
        self.assertEqual(CodeType.FUNCTION.value, "function")
        self.assertEqual(CodeType.CLASS.value, "class")
        self.assertEqual(CodeType.SCRIPT.value, "script")
        self.assertEqual(CodeType.NEURAL_NETWORK.value, "neural_network")
        self.assertEqual(CodeType.OPTIMIZATION.value, "optimization")
        self.assertEqual(CodeType.DATA_PROCESSING.value, "data_processing")


class TestCodeTokenizer(unittest.TestCase):
    
    def setUp(self):
        self.tokenizer = CodeTokenizer()
        
    def test_initialization(self):
        self.assertGreater(len(self.tokenizer.keywords), 0)
        self.assertGreater(len(self.tokenizer.builtins), 0)
        self.assertGreater(len(self.tokenizer.operators), 0)
        
        self.assertIn("def", self.tokenizer.keywords)
        self.assertIn("print", self.tokenizer.builtins)
        self.assertIn("+", self.tokenizer.operators)
        
    def test_tokenize_simple(self):
        code = "def foo():"
        tokens = self.tokenizer.tokenize(code)
        
        self.assertGreater(len(tokens), 0)
        
    def test_tokenize_complex(self):
        code = '''
def calculate_sum(a, b):
    result = a + b
    return result
'''
        tokens = self.tokenizer.tokenize(code)
        
        self.assertGreater(len(tokens), 0)
        
    def test_detokenize(self):
        tokens = ["d", "e", "f", " ", "t", "e", "s", "t", "(", ")"]
        code = self.tokenizer.detokenize(tokens)
        
        self.assertEqual(code, "def test()")
        
    def test_encode_decode(self):
        tokens = ["d", "e", "f"]
        
        ids = self.tokenizer.encode(tokens)
        decoded = self.tokenizer.decode(ids)
        
        self.assertEqual(len(ids), len(tokens))
        self.assertEqual(len(decoded), len(tokens))
        
    def test_vocab_size(self):
        self.assertGreater(len(self.tokenizer.vocab), 0)
        self.assertEqual(len(self.tokenizer.token_to_id), len(self.tokenizer.id_to_token))


class TestLatentToCodeMapper(unittest.TestCase):
    
    def test_initialization(self):
        mapper = LatentToCodeMapper(
            latent_dim=128,
            vocab_size=200,
            hidden_dim=256
        )
        
        self.assertEqual(mapper.latent_dim, 128)
        self.assertEqual(mapper.vocab_size, 200)
        self.assertEqual(mapper.hidden_dim, 256)
        
    def test_activation(self):
        mapper = LatentToCodeMapper(64, 100, 128)
        
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        
        leaky = mapper._activation(x, "leaky_relu")
        self.assertGreaterEqual(leaky[0], -0.02)
        
        tanh = mapper._activation(x, "tanh")
        self.assertTrue(np.all(tanh >= -1.0) & np.all(tanh <= 1.0))
        
    def test_encode_latent(self):
        mapper = LatentToCodeMapper(64, 100, 128)
        
        latent = np.random.randn(64)
        encoded = mapper.encode_latent(latent)
        
        self.assertEqual(len(encoded), 128)
        
    def test_generate_next_token(self):
        mapper = LatentToCodeMapper(64, 50, 128)
        
        hidden = np.random.randn(128)
        prev_token = np.zeros(50)
        prev_token[10] = 1.0
        
        token_id, log_prob, new_hidden = mapper.generate_next_token(
            hidden,
            prev_token,
            temperature=1.0
        )
        
        self.assertIsInstance(token_id, (int, np.integer))
        self.assertIsInstance(log_prob, float)
        self.assertEqual(len(new_hidden), 128)
        
    def test_beam_search(self):
        mapper = LatentToCodeMapper(64, 50, 128)
        
        latent = np.random.randn(64)
        
        beams = mapper.beam_search(
            latent,
            beam_width=3,
            max_length=10,
            temperature=0.8
        )
        
        self.assertEqual(len(beams), 3)
        for tokens, log_prob in beams:
            self.assertLessEqual(len(tokens), 10)
            self.assertIsInstance(log_prob, float)


class TestSemanticValidator(unittest.TestCase):
    
    def setUp(self):
        self.validator = SemanticValidator()
        
    def test_check_syntax_valid(self):
        valid_code = '''
def test_function(a, b):
    result = a + b
    return result
'''
        is_valid, errors = self.validator.check_syntax(valid_code)
        
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        
    def test_check_syntax_invalid(self):
        invalid_code = "def test(:"
        
        is_valid, errors = self.validator.check_syntax(invalid_code)
        
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        
    def test_check_syntax_unmatched_paren(self):
        code = "print(hello"
        
        is_valid, errors = self.validator.check_syntax(code)
        
        self.assertFalse(is_valid)
        
    def test_calculate_semantic_score(self):
        code = '''
def process_data(data):
    result = []
    for item in data:
        if item > 0:
            result.append(item)
    return result
'''
        score = self.validator.calculate_semantic_score(code, "function")
        
        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)
        
    def test_calculate_semantic_score_with_type(self):
        code = '''
class DataProcessor:
    def __init__(self):
        self.data = []
    
    def process(self, item):
        self.data.append(item)
'''
        score_class = self.validator.calculate_semantic_score(code, "class")
        score_function = self.validator.calculate_semantic_score(code, "function")
        
        self.assertGreater(score_class, score_function)
        
    def test_structure_markers(self):
        self.assertIn("function", self.validator.structure_markers)
        self.assertIn("class", self.validator.structure_markers)
        self.assertIn("loop", self.validator.structure_markers)
        
        self.assertIn("def", self.validator.structure_markers["function"])
        self.assertIn("class", self.validator.structure_markers["class"])


class TestCodeGenerator(unittest.TestCase):
    
    def setUp(self):
        self.config = Configuration()
        
    def test_initialization(self):
        generator = CodeGenerator(self.config.code_generation)
        
        self.assertIsNotNone(generator.tokenizer)
        self.assertIsNotNone(generator.validator)
        self.assertIsNotNone(generator.mapper)
        self.assertEqual(len(generator.generation_history), 0)
        
    def test_extract_vector(self):
        generator = CodeGenerator(self.config.code_generation)
        
        class MockLatent:
            def __init__(self):
                self.vector = np.random.randn(200)
        
        mock = MockLatent()
        vec = generator._extract_vector(mock)
        
        self.assertEqual(len(vec), 128)
        
    def test_extract_vector_padding(self):
        generator = CodeGenerator(self.config.code_generation)
        
        short_vec = np.random.randn(64)
        result = generator._extract_vector(short_vec)
        self.assertEqual(len(result), 128)
        
        long_vec = np.random.randn(256)
        result = generator._extract_vector(long_vec)
        self.assertEqual(len(result), 128)
        
    def test_infer_code_type(self):
        generator = CodeGenerator(self.config.code_generation)
        
        latent = np.random.randn(128)
        
        self.assertEqual(generator._infer_code_type("code_generation", latent), "function")
        self.assertEqual(generator._infer_code_type("neural_network", latent), "neural_network")
        self.assertEqual(generator._infer_code_type("optimization", latent), "optimization")
        self.assertEqual(generator._infer_code_type("unknown_task", latent), "script")
        
    def test_generate_single(self):
        generator = CodeGenerator(self.config.code_generation)
        
        latent = np.random.randn(128)
        code = generator._generate_single(latent, "function")
        
        self.assertIsInstance(code, str)
        self.assertGreater(len(code), 0)
        
    def test_generate_candidates(self):
        generator = CodeGenerator(self.config.code_generation)
        
        latent = np.random.randn(128)
        candidates = generator._generate_candidates(
            latent,
            "function",
            num_candidates=2
        )
        
        self.assertEqual(len(candidates), 2)
        for candidate in candidates:
            self.assertIsInstance(candidate, GeneratedCode)
            
    def test_select_best_candidate(self):
        generator = CodeGenerator(self.config.code_generation)
        
        candidates = [
            GeneratedCode("code1", "function", 0.9, True),
            GeneratedCode("code2", "function", 0.8, True),
            GeneratedCode("code3", "function", 0.95, False)
        ]
        
        best = generator._select_best_candidate(candidates)
        
        self.assertEqual(best, "code1")
        
    def test_generate(self):
        generator = CodeGenerator(self.config.code_generation)
        
        latent = np.random.randn(128)
        code = generator.generate(
            latent,
            task_type="code_generation"
        )
        
        self.assertIsInstance(code, str)
        self.assertGreater(len(code), 0)
        self.assertEqual(len(generator.generation_history), 1)
        
    def test_generate_name(self):
        generator = CodeGenerator(self.config.code_generation)
        
        seed = np.random.randn(32)
        
        function_name = generator._generate_name(seed, "function")
        class_name = generator._generate_name(seed, "class")
        method_name = generator._generate_name(seed, "method")
        
        self.assertIsInstance(function_name, str)
        self.assertIsInstance(class_name, str)
        self.assertIsInstance(method_name, str)
        
        self.assertGreater(len(function_name), 0)
        self.assertTrue(class_name[0].isupper())
        
    def test_get_generation_stats(self):
        generator = CodeGenerator(self.config.code_generation)
        
        stats = generator.get_generation_stats()
        self.assertEqual(stats["status"], "no_generations")
        
        latent = np.random.randn(128)
        generator.generate(latent)
        
        stats = generator.get_generation_stats()
        self.assertEqual(stats["num_generations"], 1)
        self.assertIn("vocab_size"], stats)
        
    def test_reset(self):
        generator = CodeGenerator(self.config.code_generation)
        
        latent = np.random.randn(128)
        generator.generate(latent)
        
        self.assertGreater(len(generator.generation_history), 0)
        
        generator.reset()
        
        self.assertEqual(len(generator.generation_history), 0)


if __name__ == "__main__":
    unittest.main()
