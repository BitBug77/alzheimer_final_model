import pickle
import unittest
from pathlib import Path

from configs.ml_paths import MODEL_ARTIFACTS, NOTEBOOKS
from ml.voice import pipeline as voice_pipeline


class VoiceRegressionTests(unittest.TestCase):
    def test_model_artifact_paths_exist(self):
        self.assertTrue(MODEL_ARTIFACTS["voice_ensemble"].exists())
        self.assertTrue(MODEL_ARTIFACTS["lifestyle"].exists())
        self.assertTrue(MODEL_ARTIFACTS["mri"].exists())

    def test_notebook_paths_exist(self):
        self.assertTrue(NOTEBOOKS["voice_training"].exists())
        self.assertTrue(NOTEBOOKS["lifestyle_training"].exists())
        self.assertTrue(NOTEBOOKS["mri_training"].exists())

    def test_voice_bundle_contract(self):
        bundle_path = MODEL_ARTIFACTS["voice_ensemble"]
        with bundle_path.open("rb") as f:
            bundle = pickle.load(f)

        self.assertIn("provider_models", bundle)
        self.assertIn("xunfei", bundle["provider_models"])
        xunfei = bundle["provider_models"]["xunfei"]
        self.assertIn("feature_columns", xunfei)
        self.assertEqual(len(xunfei["feature_columns"]), 15)

        metadata = bundle.get("metadata", {})
        self.assertIn("decision_threshold", metadata)
        self.assertGreaterEqual(float(metadata["decision_threshold"]), 0.35)
        self.assertLessEqual(float(metadata["decision_threshold"]), 0.70)

    def test_legacy_wrapper_exports_predict_voice(self):
        self.assertTrue(hasattr(voice_pipeline, "predict_voice"))
        self.assertTrue(callable(voice_pipeline.predict_voice))


if __name__ == "__main__":
    unittest.main()
