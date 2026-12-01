import math


def calculate_vector_magnitude(vector: list[int | float]) -> float:
    """Calculate Euclidean magnitude of a vector"""

    if (
        isinstance(vector, list)
        and not all(isinstance(component, (int, float)) for component in vector)
    ) or (
        isinstance(vector, list)
        and any(isinstance(component, bool) for component in vector)
    ):
        raise TypeError("vector component are not list of int or float")
    elif len(vector) == 0:
        raise ValueError("Vector is empty")

    square_sum = 0.0

    for component in vector:
        square_sum += component * component

    return float(square_sum**0.5)


def calculate_dot_product(a: list[int | float], b: list[int | float]) -> float:
    """Calculate the dot product of two vectors."""

    if not isinstance(a, list) or not isinstance(b, list):
        raise TypeError("Both inputs must be lists")

    if not a or not b:
        raise ValueError("One or both vectors are empty")

    if not all(type(component) in (int, float) for component in a) or not all(
        type(component) in (int, float) for component in b
    ):
        raise TypeError("Vector components must be integers or floats")

    if len(a) != len(b):
        raise ValueError("Vector dimensions do not match")

    dot_product = 0.0

    for component_a, component_b in zip(a, b, strict=True):
        dot_product += component_a * component_b

    return dot_product


def calculate_euclidean_distance(a: list[int | float], b: list[int | float]) -> float:
    if not isinstance(a, list) or not isinstance(b, list):
        raise TypeError("Both inputs must be list")
    elif not a or not b:
        raise ValueError("One or both vectors are empty")
    elif (
        not all(isinstance(comp, (int, float)) for comp in a)
        or not all(isinstance(comp, (int, float)) for comp in b)
        or any(isinstance(comp, bool) for comp in a)
        or any(isinstance(comp, bool) for comp in b)
    ):
        raise TypeError("Vector components must be integers or floats")
    elif len(a) != len(b):
        raise ValueError("Vector dimentions do not match")
    else:
        euclidean_distance_square = 0.0

        for comp_a, comp_b in zip(a, b, strict=True):
            diff = comp_a - comp_b
            euclidean_distance_square += diff * diff

        return math.sqrt(euclidean_distance_square)


def calculate_manhattan_distance(a: list[int | float], b: list[int | float]) -> float:
    if not isinstance(a, list) or not isinstance(b, list):
        raise TypeError("Both inputs must be list")
    elif not a or not b:
        raise ValueError("One or both vectors are empty")
    elif (
        not all(isinstance(comp, (int, float)) for comp in a)
        or not all(isinstance(comp, (int, float)) for comp in b)
        or any(isinstance(comp, bool) for comp in a)
        or any(isinstance(comp, bool) for comp in b)
    ):
        raise TypeError("Vector components must be integers or floats")
    elif len(a) != len(b):
        raise ValueError("Vector dimentions do not match")
    else:
        manhattan_distance = 0.0

        for comp_a, comp_b in zip(a, b, strict=True):
            absolute_diff = math.fabs(comp_a - comp_b)
            manhattan_distance += absolute_diff

        return manhattan_distance


def calculate_cosine_similarity(a: list[int | float], b: list[int | float]) -> float:
    if not isinstance(a, list) or not isinstance(b, list):
        raise TypeError("Both inputs must be list")
    elif not a or not b:
        raise ValueError("One or both vectors are empty")
    elif (
        not all(isinstance(comp, (int, float)) for comp in a)
        or not all(isinstance(comp, (int, float)) for comp in b)
        or any(isinstance(comp, bool) for comp in a)
        or any(isinstance(comp, bool) for comp in b)
    ):
        raise TypeError("Vector components must be integers or floats")
    elif len(a) != len(b):
        raise ValueError("Vector dimentions do not match")
    else:
        dot_product = calculate_dot_product(a, b)
        magnitude_a = calculate_vector_magnitude(a)
        magnitude_b = calculate_vector_magnitude(b)

        if magnitude_b == 0.0 or magnitude_a == 0.0:
            raise ValueError("Cosine similarity is undefined")

        cosine_similarity = dot_product / (magnitude_a * magnitude_b)

        return max(-1.0, min(1.0, cosine_similarity))


def calculate_cosine_distance(a: list[int | float], b: list[int | float]) -> float:
    cosine_similarity = calculate_cosine_similarity(a, b)

    return 1.0 - cosine_similarity


def normalize_vector(vector: list[int | float]) -> list[float]:
    if not isinstance(vector, list):
        raise TypeError("Input must be a list")

    magnitude = calculate_vector_magnitude(vector=vector)

    if magnitude == 0.0:
        raise ValueError("Cannot normalize zero vector")

    normalized_vector = []

    for component in vector:
        normalized_vector.append(component / magnitude)

    return normalized_vector
