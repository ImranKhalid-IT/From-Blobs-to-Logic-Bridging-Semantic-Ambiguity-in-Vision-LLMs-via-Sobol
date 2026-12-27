from __future__ import annotations
import numpy as np
import cv2
from scipy.stats import qmc


def saltelli_design(n_base: int, n_vars: int, seed: int = 42, scramble: bool = True,
                    use_salib: bool = True) -> tuple[np.ndarray, dict]:
    """Generate first-order Saltelli design (no second-order indices).

    Returns rows in SALib order: A_i, AB_{i,1..D}, B_i. Values are then
    binarized by the caller. For N_base=64,D=6 this gives 64*(6+2)=512 rows.
    """
    if n_base <= 0 or n_vars <= 0:
        raise ValueError("n_base and n_vars must be positive")
    base = None
    sampler_name = "scipy.stats.qmc.Sobol"
    if use_salib:
        try:
            from SALib.sample import sobol as salib_sobol
            problem = {"num_vars": n_vars, "names": [f"C{i+1}" for i in range(n_vars)], "bounds": [[0.0, 1.0]] * n_vars}
            design = salib_sobol.sample(problem, n_base, calc_second_order=False, scramble=scramble, seed=seed)
            return np.asarray(design, dtype=np.float64), {"sampler": "SALib.sample.sobol", "n_base": n_base, "n_vars": n_vars,
                                                         "n_evaluations": int(design.shape[0]), "calc_second_order": False}
        except ImportError:
            pass
    # Sobol sequence in 2D dimensions, split into independent A and B matrices.
    sampler = qmc.Sobol(d=2 * n_vars, scramble=scramble, seed=seed)
    m = int(np.log2(n_base))
    if 2 ** m != n_base:
        raise ValueError("SciPy fallback requires n_base to be a power of two (e.g. 64).")
    base = sampler.random_base2(m=m)
    a, b = base[:, :n_vars], base[:, n_vars:]
    rows = []
    for i in range(n_base):
        rows.append(a[i])
        for k in range(n_vars):
            hybrid = a[i].copy()
            hybrid[k] = b[i, k]
            rows.append(hybrid)
        rows.append(b[i])
    design = np.asarray(rows, dtype=np.float64)
    return design, {"sampler": sampler_name, "n_base": n_base, "n_vars": n_vars,
                    "n_evaluations": int(design.shape[0]), "calc_second_order": False,
                    "note": "SALib-compatible Saltelli row layout; SciPy fallback used"}


def binary_saltelli_design(n_base: int, n_vars: int, seed: int = 42, threshold: float = 0.5,
                           use_salib: bool = True):
    x, meta = saltelli_design(n_base, n_vars, seed=seed, use_salib=use_salib)
    return (x >= threshold).astype(np.float32), meta


def compose_perturbed_images(image_rgb: np.ndarray, concepts: np.ndarray, z_rows: np.ndarray,
                             blur_sigma: float = 11.0) -> list[np.ndarray]:
    """Preserve union of active concepts and replace remaining pixels by Gaussian blur."""
    image = image_rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(image_rgb, (0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma)).astype(np.float32)
    outputs = []
    for z in z_rows:
        if z.sum() == 0:
            composite = np.zeros(image.shape[:2], dtype=np.float32)
        else:
            composite = np.minimum(1.0, np.sum(concepts * z[:, None, None], axis=0)).astype(np.float32)
        out = composite[..., None] * image + (1.0 - composite[..., None]) * blurred
        outputs.append(np.clip(out, 0, 255).astype(np.uint8))
    return outputs


def jansen_total_order(y_rows: np.ndarray, n_base: int, n_vars: int) -> tuple[np.ndarray, float]:
    """Jansen total-order estimator from Saltelli A/AB_k/B row ordering."""
    y = np.asarray(y_rows, dtype=np.float64).reshape(-1)
    expected = n_base * (n_vars + 2)
    if len(y) != expected:
        raise ValueError(f"Expected {expected} model responses, received {len(y)}")
    y_a = np.empty(n_base, dtype=np.float64)
    y_b = np.empty(n_base, dtype=np.float64)
    y_ab = np.empty((n_base, n_vars), dtype=np.float64)
    for i in range(n_base):
        base = i * (n_vars + 2)
        y_a[i] = y[base]
        y_ab[i, :] = y[base + 1: base + 1 + n_vars]
        y_b[i] = y[base + n_vars + 1]
    variance = float(np.var(np.concatenate([y_a, y_b]), ddof=0))
    if variance <= 1e-15:
        return np.zeros(n_vars, dtype=np.float64), variance
    st = np.mean((y_a[:, None] - y_ab) ** 2, axis=0) / (2.0 * variance)
    return st, variance


def verify_concepts(detector, image_rgb: np.ndarray, target, concepts: np.ndarray, n_base: int = 64,
                    seed: int = 42, binary_threshold: float = 0.5, noise_threshold: float = 0.06,
                    blur_sigma: float = 11.0, batch_size: int = 64, match_iou: float = 0.5,
                    use_salib: bool = True):
    z, design_meta = binary_saltelli_design(n_base, concepts.shape[0], seed, binary_threshold, use_salib)
    perturbed = compose_perturbed_images(image_rgb, concepts, z, blur_sigma)
    responses = []
    for start in range(0, len(perturbed), batch_size):
        batch = perturbed[start:start + batch_size]
        responses.extend(detector.score_batch(batch, target, match_iou).tolist())
    raw, variance = jansen_total_order(np.asarray(responses), n_base, concepts.shape[0])
    verified = np.where(raw >= noise_threshold, raw, 0.0)
    return {"raw": raw, "verified": verified, "responses": np.asarray(responses), "design": z,
            "variance": variance, "sampling": design_meta}
