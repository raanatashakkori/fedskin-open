# Privacy-Preserving Component

## Purpose

FedSkin-Open includes a privacy-preserving component to study how privacy mechanisms may affect model performance in federated learning.

The initial implementation uses Gaussian noise applied to client updates before aggregation. This is intended as a simple privacy-utility experiment, not as a claim of production-ready privacy protection.

## Why Privacy Matters In Healthcare AI

Medical data are sensitive. In many healthcare settings, patient-level data cannot be freely shared across institutions because of privacy, legal, ethical, and governance constraints.

Federated learning can reduce the need to centralize raw data. However, federated learning does not automatically guarantee privacy. Model updates may still leak information under certain threat models. Additional privacy-preserving techniques may be needed.

## Initial Mechanism: Gaussian Update Noise

The initial privacy experiment adds Gaussian noise to client updates before server aggregation.

The configuration is defined in:

```text
configs/fedavg_dp_noise.yaml
```

Relevant fields:

```yaml
privacy:
  enabled: true
  mechanism: gaussian_update_noise
  clipping:
    enabled: true
    max_update_norm: 1.0
  gaussian_noise:
    noise_multiplier: 0.05
    apply_to: client_updates
```

The expected effect is a trade-off:

- higher noise may provide stronger privacy intuition;
- higher noise may also reduce model utility;
- lower noise may preserve performance better but provide weaker protection.

## Important Limitation

This project should not claim formal differential privacy unless all required components are implemented and reported.

A formal differential privacy implementation would require:

- a clearly defined threat model;
- per-client or per-example clipping;
- calibrated noise;
- privacy accounting across communication rounds;
- reporting of privacy parameters such as epsilon and delta;
- careful treatment of sampling and composition.

The current mechanism is best described as:

> a noise-based privacy experiment for studying privacy-utility behavior in simulated federated learning.

## Suggested Future Improvements

Future versions may add:

- formal differentially private stochastic gradient descent;
- client-level differential privacy;
- privacy accounting with epsilon and delta;
- secure aggregation simulation;
- membership inference risk evaluation;
- comparison of multiple noise levels.

## Reporting Privacy Results

Recommended reporting table:

| Noise multiplier | Accuracy | Macro F1 | AUC | Interpretation |
| ---: | ---: | ---: | ---: | --- |
| 0.00 | TBD | TBD | TBD | No added update noise |
| 0.01 | TBD | TBD | TBD | Low noise |
| 0.05 | TBD | TBD | TBD | Moderate noise |
| 0.10 | TBD | TBD | TBD | Higher noise |

Do not describe any result as clinically safe or privacy-guaranteed without the appropriate formal analysis.
