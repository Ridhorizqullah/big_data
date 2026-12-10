import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from configuration import load_config, validate_config


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).resolve().parents[1] / 'config/settings.json')

    def test_defaults(self):
        self.assertEqual(self.config['seed'], 42)
        self.assertIn('dan', self.config['stopwords_list'])
        self.assertEqual(len(self.config['stopwords_list']), len(set(self.config['stopwords_list'])))

    def test_invalid_settings(self):
        for key, value in [('train_fraction', 1), ('inner_train_fraction', 0),
                           ('output', 'file:///tmp/output'), ('shuffle_partitions', 0),
                           ('max_labels', 0), ('seed', True), ('input', '')]:
            with self.subTest(key=key):
                config = copy.deepcopy(self.config)
                config[key] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_invalid_hyperparameters(self):
        for section, key, value in [('features', 'min_df', 0), ('features', 'vocab_size', 0),
                                    ('lr', 'regParam', -1), ('lr', 'elasticNetParam', 2),
                                    ('nb', 'smoothing', 0)]:
            config = copy.deepcopy(self.config)
            config[section][key] = value
            with self.assertRaises(ValueError):
                validate_config(config)


if __name__ == '__main__':
    unittest.main()
