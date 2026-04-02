import json
import unittest
from pathlib import Path


class Stage12ScriptsTests(unittest.TestCase):
    def test_stage12_setup_script_declares_editable_install(self):
        script_path = Path.cwd() / 'scripts' / 'setup_stage12_env.sh'
        content = script_path.read_text(encoding='utf-8')
        self.assertIn('python -m pip install -r "${REPO_ROOT}/requirements.txt"', content)
        self.assertIn('python -m pip install -e "${REPO_ROOT}"', content)
        self.assertIn('stage1/2 environment setup complete', content)

    def test_stage12_run_script_uses_standard_config_and_root_entry(self):
        script_path = Path.cwd() / 'scripts' / 'run_stage1_512.sh'
        content = script_path.read_text(encoding='utf-8')
        self.assertIn('configs/stage1_512.example.json', content)
        self.assertIn('run_stage1.py', content)
        self.assertIn('canonical handoff artifact per case: onh3d_case.json', content)

    def test_stage12_example_config_is_valid_json(self):
        config_path = Path.cwd() / 'configs' / 'stage1_512.example.json'
        payload = json.loads(config_path.read_text(encoding='utf-8'))
        self.assertEqual(payload['stage1_root_template'], 'runs/stage1/{case_id}')
        self.assertIn('group_root', payload)
        self.assertIn('nnunet_results_root', payload)


if __name__ == '__main__':
    unittest.main()
