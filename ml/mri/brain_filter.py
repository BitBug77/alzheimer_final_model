import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input


DATA_ROOT = Path("Data")
CACHE_PATH = Path("brain_mri_reference.npz")
INPUT_SIZE = (224, 224)
CLASS_DIRS = [
    "Non Demented",
    "Very mild Dementia",
    "Mild Dementia",
    "Moderate Dementia",
]
LOCAL_EFFICIENTNET_WEIGHTS = Path("efficientnetb0_notop.h5")


@dataclass
class DetectionResult:
    accepted: bool
    confidence: float
    summary: str
    feature_similarity: float
    feature_distance: float
    feature_threshold: float
    symmetry: float
    grayscale_score: float
    center_focus_score: float
    heuristic_distance: float
    heuristic_threshold: float
    final_score: float
    final_threshold: float
    backend: str
    reference_backend: str


class BrainMRIFilter:
    """
    One-class brain MRI gate built from positive brain MRI data only.

    Since there are no negative examples in the repo, this learns the
    distribution of brain MRI slices and rejects images that are too far away.
    """

    def __init__(self, sample_per_class=250, rebuild_cache=False, seed=42):
        self.sample_per_class = sample_per_class
        self.rebuild_cache = rebuild_cache
        self.seed = seed
        self.backend = "efficientnet-imagenet"
        self.feature_model = self._build_feature_model()
        self.reference = self._load_or_build_reference()

    def _build_feature_model(self):
        try:
            if LOCAL_EFFICIENTNET_WEIGHTS.exists():
                model = EfficientNetB0(
                    include_top=False,
                    pooling="avg",
                    weights=str(LOCAL_EFFICIENTNET_WEIGHTS),
                )
                self.backend = "efficientnet-local-weights"
                return model

            model = EfficientNetB0(include_top=False, pooling="avg", weights="imagenet")
            self.backend = "efficientnet-imagenet"
            return model
        except Exception:
            model = EfficientNetB0(include_top=False, pooling="avg", weights=None)
            self.backend = "efficientnet-untrained-fallback"
            return model

    def _sample_reference_paths(self):
        rng = random.Random(self.seed)
        selected = []
        for class_dir in CLASS_DIRS:
            class_path = DATA_ROOT / class_dir
            files = []
            for suffix in ("*.jpg", "*.jpeg", "*.png"):
                files.extend(class_path.rglob(suffix))
            if not files:
                continue
            if len(files) > self.sample_per_class:
                files = rng.sample(files, self.sample_per_class)
            selected.extend(files)
        return selected

    def _load_image(self, path):
        return Image.open(path).convert("RGB")

    def _prepare_image(self, image):
        # One shared preprocessing path keeps both EfficientNet features and
        # handcrafted heuristics aligned on the same 224x224 RGB image.
        resized = image.resize(INPUT_SIZE)
        arr = np.asarray(resized, dtype=np.float32)
        arr = np.clip(arr, 0.0, 255.0)
        normalized = preprocess_input(np.expand_dims(arr.copy(), axis=0))
        return arr, normalized

    def _extract_embedding(self, image):
        _, normalized = self._prepare_image(image)
        embedding = self.feature_model.predict(normalized, verbose=0)[0]
        norm = np.linalg.norm(embedding) + 1e-8
        return embedding / norm

    def _extract_heuristics(self, image):
        arr, _ = self._prepare_image(image)
        gray = arr.mean(axis=2) / 255.0
        h, w = gray.shape

        center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        corners = np.concatenate(
            [
                gray[: h // 8, : w // 8].ravel(),
                gray[: h // 8, -w // 8 :].ravel(),
                gray[-h // 8 :, : w // 8].ravel(),
                gray[-h // 8 :, -w // 8 :].ravel(),
            ]
        )
        edges = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])

        left = gray[:, : w // 2]
        right = np.fliplr(gray[:, w - w // 2 :])
        min_w = min(left.shape[1], right.shape[1])
        left = left[:, :min_w]
        right = right[:, :min_w]
        symmetry = float(
            np.corrcoef(left.ravel(), right.ravel())[0, 1]
            if np.std(left) > 1e-6 and np.std(right) > 1e-6
            else 0.0
        )

        channel_std = float(np.std(arr / 255.0, axis=2).mean())
        center_mean = float(center.mean())
        edge_mean = float(edges.mean())
        corner_mean = float(corners.mean())
        center_focus_score = float(center_mean - corner_mean)
        grayscale_score = float(max(0.0, 1.0 - channel_std / 0.08))

        heuristic_vector = np.array(
            [
                channel_std,
                center_mean,
                edge_mean,
                center_focus_score,
                symmetry,
            ],
            dtype=np.float32,
        )

        return heuristic_vector, grayscale_score, symmetry, center_focus_score

    def _build_reference(self):
        paths = self._sample_reference_paths()
        if not paths:
            raise FileNotFoundError("No MRI image files were found under Data/.")

        embeddings = []
        heuristics = []
        for path in paths:
            image = self._load_image(path)
            embeddings.append(self._extract_embedding(image))
            heuristic_vector, _, _, _ = self._extract_heuristics(image)
            heuristics.append(heuristic_vector)

        embeddings = np.asarray(embeddings, dtype=np.float32)
        heuristics = np.asarray(heuristics, dtype=np.float32)

        embedding_center = embeddings.mean(axis=0)
        embedding_center /= np.linalg.norm(embedding_center) + 1e-8
        embedding_distances = np.linalg.norm(embeddings - embedding_center, axis=1)

        heuristic_mean = heuristics.mean(axis=0)
        heuristic_std = heuristics.std(axis=0) + 1e-6
        heuristic_z = (heuristics - heuristic_mean) / heuristic_std
        heuristic_distances = np.linalg.norm(heuristic_z, axis=1)

        reference = {
            "embedding_center": embedding_center,
            "feature_threshold": float(np.quantile(embedding_distances, 0.95)),
            "heuristic_mean": heuristic_mean,
            "heuristic_std": heuristic_std,
            "heuristic_threshold": float(np.quantile(heuristic_distances, 0.97)),
            "final_threshold": 0.58,
            "backend": self.backend,
            "sample_count": len(paths),
        }
        np.savez(
            CACHE_PATH,
            embedding_center=reference["embedding_center"],
            feature_threshold=reference["feature_threshold"],
            heuristic_mean=reference["heuristic_mean"],
            heuristic_std=reference["heuristic_std"],
            heuristic_threshold=reference["heuristic_threshold"],
            final_threshold=reference["final_threshold"],
            sample_count=reference["sample_count"],
            backend=np.array(reference["backend"]),
        )
        return reference

    def _load_or_build_reference(self):
        if CACHE_PATH.exists() and not self.rebuild_cache:
            cached = np.load(CACHE_PATH, allow_pickle=True)
            feature_threshold = (
                float(cached["feature_threshold"])
                if "feature_threshold" in cached
                else float(cached["embedding_threshold"])
            )
            backend = (
                str(cached["backend"].item())
                if "backend" in cached
                else "unknown-cache-backend"
            )
            reference = {
                "embedding_center": cached["embedding_center"],
                "feature_threshold": feature_threshold,
                "heuristic_mean": cached["heuristic_mean"],
                "heuristic_std": cached["heuristic_std"],
                "heuristic_threshold": float(cached["heuristic_threshold"]),
                "final_threshold": float(cached["final_threshold"]) if "final_threshold" in cached else 0.58,
                "backend": backend,
                "sample_count": int(cached["sample_count"]),
            }
            # Avoid reusing tiny smoke-test caches that make the validator brittle.
            if reference["sample_count"] < min(32, self.sample_per_class):
                return self._build_reference()
            return reference
        return self._build_reference()

    def predict(self, image_path):
        image = self._load_image(image_path)
        embedding = self._extract_embedding(image)
        heuristic_vector, grayscale_score, symmetry, center_focus_score = self._extract_heuristics(image)

        feature_distance = float(np.linalg.norm(embedding - self.reference["embedding_center"]))
        feature_similarity = float(
            max(0.0, 1.0 - feature_distance / max(self.reference["feature_threshold"], 1e-6))
        )

        heuristic_z = (
            heuristic_vector - self.reference["heuristic_mean"]
        ) / self.reference["heuristic_std"]
        heuristic_distance = float(np.linalg.norm(heuristic_z))
        heuristic_score = float(
            max(0.0, 1.0 - heuristic_distance / max(self.reference["heuristic_threshold"], 1e-6))
        )
        uses_fallback = (
            self.backend == "efficientnet-untrained-fallback"
            or self.reference["backend"] == "efficientnet-untrained-fallback"
        )

        if uses_fallback:
            # In fallback mode the EfficientNet embedding is not meaningful enough
            # to act as a hard gate, so rely primarily on MRI-like heuristics.
            final_score = float(
                0.45 * heuristic_score
                + 0.25 * grayscale_score
                + 0.20 * max(0.0, symmetry)
                + 0.10 * max(0.0, min(1.0, center_focus_score * 2.5))
            )
            accepted = (
                heuristic_distance <= self.reference["heuristic_threshold"] * 1.1
                and grayscale_score >= 0.55
                and symmetry >= 0.12
                and center_focus_score >= 0.05
                and final_score >= 0.42
            )
        else:
            final_score = float(
                0.45 * feature_similarity
                + 0.25 * heuristic_score
                + 0.15 * grayscale_score
                + 0.10 * max(0.0, symmetry)
                + 0.05 * max(0.0, min(1.0, center_focus_score * 2.5))
            )
            accepted = (
                feature_distance <= self.reference["feature_threshold"]
                and heuristic_distance <= self.reference["heuristic_threshold"]
                and grayscale_score >= 0.35
                and final_score >= self.reference["final_threshold"]
            )

        confidence = float(np.clip(final_score, 0.0, 1.0))
        summary = (
            "Looks like an in-distribution brain MRI slice."
            if accepted
            else "Does not look close enough to the learned brain MRI reference set."
        )
        if self.backend == "efficientnet-untrained-fallback":
            summary += " EfficientNet pretrained weights were unavailable, so the result is less reliable."
        if self.reference["backend"] != self.backend:
            summary += (
                f" Reference cache was built with {self.reference['backend']}, "
                f"but the current detector is using {self.backend}; rebuild the cache for cleaner thresholds."
            )

        return DetectionResult(
            accepted=accepted,
            confidence=confidence,
            summary=summary,
            feature_similarity=feature_similarity,
            feature_distance=feature_distance,
            feature_threshold=self.reference["feature_threshold"],
            symmetry=symmetry,
            grayscale_score=grayscale_score,
            center_focus_score=center_focus_score,
            heuristic_distance=heuristic_distance,
            heuristic_threshold=self.reference["heuristic_threshold"],
            final_score=final_score,
            final_threshold=self.reference["final_threshold"],
            backend=self.backend,
            reference_backend=self.reference["backend"],
        )


def format_result(result, image_path, sample_count):
    payload = {
        "image": str(image_path),
        "accepted_as_brain_mri": result.accepted,
        "confidence": round(result.confidence, 4),
        "summary": result.summary,
        "feature_similarity": round(result.feature_similarity, 4),
        "feature_distance": round(result.feature_distance, 4),
        "feature_threshold": round(result.feature_threshold, 4),
        "symmetry": round(result.symmetry, 4),
        "grayscale_score": round(result.grayscale_score, 4),
        "center_focus_score": round(result.center_focus_score, 4),
        "heuristic_distance": round(result.heuristic_distance, 4),
        "heuristic_threshold": round(result.heuristic_threshold, 4),
        "final_score": round(result.final_score, 4),
        "final_threshold": round(result.final_threshold, 4),
        "backend": result.backend,
        "reference_backend": result.reference_backend,
        "reference_sample_count": sample_count,
    }
    return json.dumps(payload, indent=2)


def print_debug_scores(result):
    print(f"Feature similarity: {result.feature_similarity:.4f}")
    print(f"Symmetry: {result.symmetry:.4f}")
    print(f"Final score: {result.final_score:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="One-class brain MRI filter using EfficientNet features plus brain MRI heuristics."
    )
    parser.add_argument("image", help="Path to the image to inspect.")
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild the brain MRI reference cache from Data/.",
    )
    parser.add_argument(
        "--sample-per-class",
        type=int,
        default=250,
        help="How many brain MRI slices to sample from each class when building the reference cache.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print only the JSON payload without the debug score lines.",
    )
    args = parser.parse_args()

    detector = BrainMRIFilter(
        sample_per_class=args.sample_per_class,
        rebuild_cache=args.rebuild_cache,
    )
    result = detector.predict(Path(args.image))
    if not args.json_only:
        print_debug_scores(result)
    print(format_result(result, args.image, detector.reference["sample_count"]))


if __name__ == "__main__":
    main()
