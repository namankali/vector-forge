# vector-forge


# VectorForge

### A Kubernetes-Native Adaptive Vector Search Control Plane

VectorForge is an open-source infrastructure platform designed to
build, benchmark, optimise and deploy approximate nearest-neighbour
(ANN) indexes.

The project explores vector mathematics, graph-based search,
approximate nearest-neighbour algorithms, GPU acceleration and
distributed indexing infrastructure.

## Project Objectives

- Build and benchmark different ANN indexing algorithms.
- Measure recall, latency, throughput and memory consumption.
- Automatically select suitable index configurations.
- Support CPU-based and optional NVIDIA GPU indexing.
- Persist and manage index artifacts.
- Deploy searchable indexes through Kubernetes.
- Explore adaptive indexing and index migration.

## Technology Stack

- Python
- NumPy
- FastAPI
- FAISS
- NVIDIA CUDA (optional)
- NVIDIA cuVS (optional)
- React
- Docker
- Kubernetes / K3s

## Development Environment

The primary development environment is macOS with Python 3.12.

CPU-based development is the default. NVIDIA GPU acceleration
will be introduced as an optional capability in later phases.

## Project Structure

Application source code is maintained inside `src/vectorforge/`.

- `core/` — shared functionality and models
- `mathematics/` — vector mathematics
- `algorithms/` — search and indexing algorithms
- `indexing/` — index construction and management
- `benchmarking/` — performance evaluation
- `storage/` — dataset and index persistence

## Development

Create and activate the virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run tests:

```bash
pytest -v
```

Run linting:

```bash
ruff check .
```

Check formatting:

```bash
ruff format --check .
```

Run static type checking:

```bash
mypy
```

## Project Roadmap

1. Development Environment
2. Mathematical Foundations
3. Data Structures and Algorithms
4. KNN and Exact Search
5. KNN Graphs
6. ANN and HNSW
7. IVF and Product Quantization
8. FAISS and Benchmarking
9. GPU Computing and CUDA
10. NVIDIA cuVS and CAGRA
11. VectorForge Control Plane
12. Adaptive Index Planner
13. Kubernetes and Distributed Execution
14. Production Engineering
15. Advanced VectorForge

## License

Apache License 2.0





<!-- The -e flag means editable installation. It installs VectorForge as a development package, so changes to your source code are available without reinstalling the package each time. -->

python -m pip install -e ".[dev]"