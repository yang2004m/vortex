"""A textbook Fourier phase-ambiguity counterexample, not an aurora experiment."""
from pathlib import Path
import json
import numpy as np

first = np.array([1., 1., 1., 6.])
second = np.array([3., 5., -1., 2.])
f_first = np.fft.fft(first)
f_second = np.fft.fft(second)
result = {
    'scope': 'Algebraic illustration on discrete signed-curvature samples; not real-image evidence or a new theorem.',
    'first_curvature_samples': first.tolist(),
    'second_curvature_samples': second.tolist(),
    'first_fourier_magnitude': np.abs(f_first).tolist(),
    'second_fourier_magnitude': np.abs(f_second).tolist(),
    'first_fourier_phase': np.angle(f_first).tolist(),
    'second_fourier_phase': np.angle(f_second).tolist(),
    'max_magnitude_difference': float(np.max(np.abs(np.abs(f_first) - np.abs(f_second)))),
    'same_total_signed_turn_for_unit_sample_spacing': bool(first.sum() == second.sum()),
    'first_all_positive': bool(np.all(first > 0)),
    'second_contains_both_signs': bool(np.any(second < 0) and np.any(second > 0)),
    'conclusion': 'Magnitude-only spectra cannot uniquely determine signed turning organization. Phase/order and spatial evidence may still be useful but require separate validation.',
    'training_updates': 0,
    'real_images_evaluated': 0,
}
assert result['max_magnitude_difference'] < 1e-12
path = Path(__file__).resolve().parent / 'phase_ambiguity_result.json'
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
