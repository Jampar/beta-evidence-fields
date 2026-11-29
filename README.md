# Beta Evidence Fields

[![Tests](https://github.com/Jampar/beta-evidence-fields/actions/workflows/tests.yml/badge.svg)](https://github.com/Jampar/beta-evidence-fields/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/Jampar/beta-evidence-fields/graph/badge.svg)](https://codecov.io/gh/Jampar/beta-evidence-fields)
![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)

A Python library for continuous probabilistic occupancy fields constructed directly from range-sensor evidence.

Beta Evidence Fields (BEFs) represent occupied and free-space evidence with continuous Gaussian kernels and accumulate that evidence as the parameters of a Beta distribution. The representation is dimension-agnostic, supports vectorised queries, and normalises locally redundant observations in acquisition-state space.

## Features

- Continuous, dimension-agnostic Beta occupancy fields
- Gaussian occupied evidence around returned surfaces
- Analytically integrated free-space evidence along finite rays
- Smooth free-space suppression at returned endpoints
- Sampling-density normalisation in observation-state space
- Finite-support sparse redundancy evaluation
- Vectorised occupancy, variance, concentration, and support queries
- Configurable spatial, state, and temporal support

## Installation

Python 3.10 or later is required.

### pip

Install directly from GitHub:

```bash
pip install git+https://github.com/Jampar/beta-evidence-fields.git
```

Or install a local clone:

```bash
git clone https://github.com/Jampar/beta-evidence-fields.git
cd beta-evidence-fields
pip install .
```

For an editable development installation:

```bash
pip install -e .
```

### Pixi

Pixi provides the reproducible development and testing environment used by the project:

```bash
git clone https://github.com/Jampar/beta-evidence-fields.git
cd beta-evidence-fields
pixi install
pixi run test
```

## Basic Usage

The repository includes an example configuration in `config/example_2d_config.yaml`:

```python
import numpy as np

from beta_evidence_field import OccupancyField, OccupancyObservation


field = OccupancyField.from_yaml("config/example_2d_config.yaml")

observation = OccupancyObservation(origin    = np.array([0.0, 0.0]),
                                   direction = np.array([1.0, 0.0]),
                                   range     = 2.0,
                                   returned  = True,
                                   time      = 0.0)

field.add([observation])

query = field.query(np.array([2.0, 0.0]))

print(query.mean)
print(query.variance)
print(query.concentration)
print(query.support)
```

Multiple positions can be queried simultaneously:

```python
points = np.array([[0.0, 0.0],
                   [1.0, 0.0],
                   [2.0, 0.0]])

query = field.query(points)
```

## Testing

Install the locked Pixi environment and run the unit tests with:

```bash
pixi install
pixi run test
```

The test suite covers Gaussian kernels, sparse and dense distance consistency, occupancy observations, priors, query statistics, redundancy normalisation, and occupancy-field behaviour.

## Development

The project uses Pixi for reproducible development environments and `pytest` for testing. Example notebooks under `examples/` demonstrate the representation, evidence behaviour, sampling-density normalisation, and computational scaling.
