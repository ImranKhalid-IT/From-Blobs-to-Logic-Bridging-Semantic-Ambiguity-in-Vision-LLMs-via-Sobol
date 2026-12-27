from __future__ import annotations
import time
import numpy as np
from .concepts import discover_concepts, constrain_concepts
from .masking import get_instance_mask
from .sobol import verify_concepts
from .visualization import weighted_heatmap, make_overlay, winning_crop
from .vlm import build_grounded_prompt
from .types import Explanation

class CausalDualModalPipeline:
    def __init__(self, detector, config: dict, segmenter=None, vlm=None):
        self.detector, self.config, self.segmenter, self.vlm = detector, config, segmenter, vlm
        self.method = config.get("method", {})

    def explain(self, image_rgb: np.ndarray, target, generate_text: bool = True) -> Explanation:
        # The target detection is assumed to be available before explanation;
        # its single-detection latency is reported separately from visual-XAI latency.
        if target.confidence is None:
            from .geometry import target_matches
            matched = [d.score for d in self.detector.detect(image_rgb) if target_matches(d, target, float(self.method.get("target_match_iou", 0.5)))]
            if matched:
                target.confidence = float(max(matched))
        t0 = time.perf_counter()
        features = self.detector.extract_features(image_rgb)
        raw_maps = discover_concepts(
            features, image_rgb.shape[:2], n_concepts=int(self.method.get("n_concepts", 6)),
            seed=int(self.config.get("project", {}).get("seed", 42)),
            n_init=int(self.method.get("kmeans_n_init", 10)),
            max_iter=int(self.method.get("kmeans_max_iter", 300)))
        t_feature = time.perf_counter()
        mask, mask_meta = get_instance_mask(
            image_rgb, target, self.segmenter,
            box_iou_threshold=float(self.method.get("segmentation_box_iou_threshold", 0.5)),
            empty_fallback=self.method.get("otsu_empty_fallback", "bbox"))
        concepts, valid, support = constrain_concepts(
            raw_maps, mask, delta=float(self.method.get("relative_support_threshold", 0.02)),
            eps=float(self.method.get("epsilon", 1e-8)))
        t_mask = time.perf_counter()
        sobol = verify_concepts(
            self.detector, image_rgb, target, concepts,
            n_base=int(self.method.get("sobol_base_n", 64)),
            seed=int(self.config.get("project", {}).get("seed", 42)),
            binary_threshold=float(self.method.get("sobol_binary_threshold", 0.5)),
            noise_threshold=float(self.method.get("sobol_threshold", 0.06)),
            blur_sigma=float(self.method.get("blur_sigma", 11.0)),
            batch_size=int(self.method.get("batch_size", 64)),
            match_iou=float(self.method.get("target_match_iou", 0.5)))
        t_sobol = time.perf_counter()
        scores = sobol["verified"]
        prompt = None
        if np.max(scores, initial=0.0) <= 0:
            heat = np.zeros(image_rgb.shape[:2], dtype=np.float32)
            overlay = image_rgb.copy()
            crop = image_rgb.copy()
            winner = None
            text = "No concept passed Sobol verification; a grounded textual explanation was not generated."
        else:
            winner = int(np.argmax(scores))
            heat = weighted_heatmap(concepts, scores, float(self.method.get("epsilon", 1e-8)))
            overlay = make_overlay(image_rgb, heat, float(self.method.get("heatmap_alpha", 0.4)), self.method.get("heatmap_colormap", "JET"))
            crop = winning_crop(image_rgb, concepts[winner])
            prompt = build_grounded_prompt(target, scores, float(self.method.get("sobol_threshold", 0.06)))
            t_visual_done = time.perf_counter()
            text = self.vlm.generate(prompt, overlay, crop) if (generate_text and self.vlm is not None) else None
        if np.max(scores, initial=0.0) <= 0:
            t_visual_done = time.perf_counter()
        t_end = time.perf_counter()
        metadata = {
            "mask": mask_meta, "valid_concepts": valid.astype(int).tolist(), "relative_support": support.tolist(),
            "sobol_variance": float(sobol["variance"]), "sampling": sobol["sampling"],
            "n_perturbations": int(len(sobol["responses"])), "timing_seconds": {
                "feature_and_discovery": t_feature - t0, "mask_and_normalize": t_mask - t_feature,
                "sobol_512_passes": t_sobol - t_mask, "visual_output_excluding_vlm": t_visual_done - t_sobol,
                "vlm_generation": t_end - t_visual_done, "total_including_vlm": t_end - t0,
                "total_visual_xai_excluding_vlm": t_visual_done - t0},
            "prompt": prompt,
            "active_detector": self.config.get("active_detector", "unspecified"),
            "configuration": {k: self.method.get(k) for k in ["n_concepts", "sobol_base_n", "sobol_threshold", "blur_sigma", "relative_support_threshold", "sobol_binary_threshold", "target_match_iou"]},
            "seed": int(self.config.get("project", {}).get("seed", 42))
        }
        return Explanation(target, raw_maps, concepts, mask, sobol["raw"], scores, sobol["design"], sobol["responses"], heat, overlay, crop, winner, text, metadata)
