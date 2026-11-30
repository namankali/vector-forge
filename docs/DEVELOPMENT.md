
# VectorForge Development Guidelines

## 1. Python Version

- Target Python version: 3.12.
- Use the project virtual environment.
- Avoid introducing dependencies without a clear requirement.

## 2. Naming Conventions

Follow PEP 8 naming conventions.

| Element | Convention |
|---|---|
| Variables | snake_case |
| Functions | snake_case |
| Classes | PascalCase |
| Constants | UPPER_SNAKE_CASE |
| Modules | snake_case |

## 3. Type Annotations

- Use type annotations for function arguments.
- Specify return types.
- Prefer explicit types over unnecessary use of Any.
- Keep public interfaces clearly typed.

## 4. Documentation

- Write meaningful docstrings for public classes and functions.
- Explain non-obvious algorithmic decisions.
- Document mathematical assumptions and complexity where relevant.

## 5. Error Handling

- Raise meaningful exceptions.
- Validate inputs at appropriate boundaries.
- Never silently ignore errors.
- Avoid unnecessary broad exception handling.

## 6. Testing

- Use Pytest.
- Write tests for important functionality.
- Cover normal inputs, edge cases and invalid inputs.
- Keep tests deterministic.
- Separate correctness tests from performance benchmarks.

## 7. Code Quality

Use the following tools:

- Ruff: linting and formatting.
- Mypy: static type checking.
- Pytest: automated testing.

All three checks should pass before merging completed work.

## 8. Architecture Principles

- Prefer modular architecture.
- Avoid premature microservices.
- Keep GPU dependencies optional.
- Prefer CPU-compatible implementations.
- Separate educational implementations from production backends.
- Benchmark before making performance claims.

## 9. Git Workflow

- Keep main stable.
- Use development for ongoing integration.
- Use feature branches for substantial isolated changes.
- Write descriptive commit messages.

## 10. Performance and Memory

- Avoid loading unnecessarily large datasets into RAM.
- Use batching and memory mapping where appropriate.
- Measure memory consumption during benchmarks.
- Keep generated datasets, indexes and benchmark artifacts outside Git.
