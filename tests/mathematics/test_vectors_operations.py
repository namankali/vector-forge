import math

import pytest

from vectorforge.mathematics.vector_operations import (
    calculate_cosine_distance,
    calculate_cosine_similarity,
    calculate_dot_product,
    calculate_euclidean_distance,
    calculate_manhattan_distance,
    calculate_vector_magnitude,
    normalize_vector,
)


def test_calculate_magnitude_for_2d_vector() -> None:
    vector = [3, 4]

    magnitude = calculate_vector_magnitude(vector=vector)

    assert isinstance(magnitude, float)
    assert magnitude == 5.0


def test_calculate_magnitude_for_3d_vector() -> None:
    vector = [3, 4, 12]

    magnitude = calculate_vector_magnitude(vector=vector)

    assert isinstance(magnitude, float)
    assert magnitude == 13.0


def test_calculate_magnitude_for_negative_values() -> None:
    vector = [-3, -4]

    magnitude = calculate_vector_magnitude(vector=vector)

    assert isinstance(magnitude, float)
    assert magnitude == 5.0


def test_calculate_magnitude_for_zero_vector() -> None:
    vector = [0, 0, 0]

    magnitude = calculate_vector_magnitude(vector=vector)

    assert isinstance(magnitude, float)
    assert magnitude == 0.0


def test_calculate_magnitude_for_single_component() -> None:
    vector = [5]
    magnitude = calculate_vector_magnitude(vector=vector)

    assert isinstance(magnitude, float)
    assert magnitude == 5.0


def test_calculate_magnitude_for_empty_vector() -> None:
    vector = []

    with pytest.raises(ValueError, match="Vector is empty"):
        calculate_vector_magnitude(vector=vector)


def test_calculate_magnitude_for_invalid_component() -> None:
    vector = [1.0, "hello"]

    with pytest.raises(
        TypeError, match="vector component are not list of int or float"
    ):
        calculate_vector_magnitude(vector=vector)


def test_calculate_magnitude_for_boolean_component() -> None:
    vector = [1.0, True]

    with pytest.raises(
        TypeError, match="vector component are not list of int or float"
    ):
        calculate_vector_magnitude(vector=vector)


def test_calculate_dot_product_with_integer_vectors() -> None:
    a, b = [2, 3, 4], [5, 6, 7]

    dot_product = calculate_dot_product(a=a, b=b)

    assert isinstance(dot_product, float)
    assert dot_product == 56.0


def test_calculate_dot_product_with_float_vectors() -> None:
    a, b = [1.5, 2.5], [2, 4]

    dot_product = calculate_dot_product(a, b)

    assert isinstance(dot_product, float)
    assert dot_product == 13.0


def test_calculate_dot_product_with_mismatched_dimensions() -> None:
    a, b = [1, 2, 3], [4, 5]

    with pytest.raises(ValueError, match="Vector dimensions do not match"):
        calculate_dot_product(a, b)


def test_calculate_dot_product_with_empty_vectors() -> None:
    a, b = [], []

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_dot_product(a, b)


def test_calculate_dot_product_with_non_numeric_components() -> None:
    a, b = [1, "hello"], [2, 3]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_dot_product(a, b)


def test_calculate_dot_product_with_boolean_components() -> None:
    a, b = [True, 2], [3, 4]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_dot_product(a, b)


def test_calculate_dot_product_with_non_list_inputs() -> None:
    a, b = "hello", [1, 2]

    with pytest.raises(TypeError, match="Both inputs must be lists"):
        calculate_dot_product(a, b)


def test_calculate_dot_product_with_negative_components() -> None:
    a, b = [-1, 2], [3, 4]

    dot_product = calculate_dot_product(a, b)

    assert isinstance(dot_product, float)
    assert dot_product == 5.0


def test_calculate_euclidean_distance_with_2d_vectors() -> None:
    a, b = [1, 2], [6, 7]

    distance = calculate_euclidean_distance(a, b)

    assert isinstance(distance, float) is True
    assert math.isclose(distance, math.sqrt(50))


def test_calculate_euclidean_distance_with_3d_vectors() -> None:
    a, b = [3, 4, 12], [4, 5, 13]

    distance = calculate_euclidean_distance(a, b)

    assert isinstance(distance, float) is True
    assert math.isclose(distance, math.sqrt(3))


def test_calculate_euclidean_distance_with_identical_vectors() -> None:
    a, b = [3, 4, 12], [3, 4, 12]

    distance = calculate_euclidean_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 0


def test_calculate_euclidean_distance_with_negative_components() -> None:
    a, b = [-3, -4, -12], [-4, -5, -13]

    distance = calculate_euclidean_distance(a, b)

    assert isinstance(distance, float) is True
    assert math.isclose(distance, math.sqrt(3))


def test_calculate_euclidean_distance_with_float_vectors() -> None:
    a, b = [1.1, 2.0, 3.0], [2.1, 3.0, 4.0]

    distance = calculate_euclidean_distance(a, b)

    assert isinstance(distance, float) is True
    assert math.isclose(distance, math.sqrt(3))


def test_calculate_euclidean_distance_with_mismatched_dimensions() -> None:
    a, b = [1, 2, 3], [6, 7]

    with pytest.raises(ValueError, match="Vector dimentions do not match"):
        calculate_euclidean_distance(a, b)


def test_calculate_euclidean_distance_with_empty_vectors() -> None:
    a, b = [], [1, 2]

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_euclidean_distance(a, b)


def test_calculate_euclidean_distance_with_non_numeric_components() -> None:
    a, b = ["hello", 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_euclidean_distance(a, b)


def test_calculate_euclidean_distance_with_boolean_components() -> None:
    a, b = [True, 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_euclidean_distance(a, b)


def test_calculate_euclidean_distance_with_non_list_inputs() -> None:
    a, b = True, "hello"

    with pytest.raises(TypeError, match="Both inputs must be list"):
        calculate_euclidean_distance(a, b)


def test_calculate_manhattan_distance_with_2d_vectors() -> None:
    a, b = [1, 2], [6, 7]

    distance = calculate_manhattan_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 10


def test_calculate_manhattan_distance_with_3d_vectors() -> None:
    a, b = [3, 4, 12], [4, 5, 13]

    distance = calculate_manhattan_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 3


def test_calculate_manhattan_distance_with_identical_vectors() -> None:
    a, b = [3, 4, 12], [3, 4, 12]

    distance = calculate_manhattan_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 0


def test_calculate_manhattan_distance_with_negative_components() -> None:
    a, b = [-3, -4, -12], [-4, -5, -13]

    distance = calculate_manhattan_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 3


def test_calculate_manhattan_distance_with_float_vectors() -> None:
    a, b = [1.1, 2.0, 3.0], [2.1, 3.0, 4.0]

    distance = calculate_manhattan_distance(a, b)

    assert isinstance(distance, float) is True
    assert distance == 3


def test_calculate_manhattan_distance_with_mismatched_dimensions() -> None:
    a, b = [1, 2, 3], [6, 7]

    with pytest.raises(ValueError, match="Vector dimentions do not match"):
        calculate_manhattan_distance(a, b)


def test_calculate_manhattan_distance_with_empty_vectors() -> None:
    a, b = [], [1, 2]

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_manhattan_distance(a, b)


def test_calculate_manhattan_distance_with_non_numeric_components() -> None:
    a, b = ["hello", 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_manhattan_distance(a, b)


def test_calculate_manhattan_distance_with_boolean_components() -> None:
    a, b = [True, 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_manhattan_distance(a, b)


def test_calculate_manhattan_distance_with_non_list_inputs() -> None:
    a, b = True, "hello"

    with pytest.raises(TypeError, match="Both inputs must be list"):
        calculate_manhattan_distance(a, b)


def test_calculate_cosine_similarity_with_different_magnitudes() -> None:
    a, b = [1, 2], [2, 4]

    cos_similarity = calculate_cosine_similarity(a, b)

    assert isinstance(cos_similarity, float)
    assert math.isclose(cos_similarity, 1.0, abs_tol=1e-9)


def test_calculate_cosine_similarity_with_perpendicular_vectors() -> None:
    a, b = [5, 0], [0, 5]

    cos_similarity = calculate_cosine_similarity(a, b)

    assert isinstance(cos_similarity, float)
    assert math.isclose(cos_similarity, 0.0, abs_tol=1e-9)


def test_calculate_cosine_similarity_with_opposite_vectors() -> None:
    a, b = [2, 3], [-2, -3]

    cos_similarity = calculate_cosine_similarity(a, b)

    assert isinstance(cos_similarity, float)
    assert math.isclose(cos_similarity, -1.0, abs_tol=1e-9)


def test_calculate_cosine_similarity_with_float_vectors() -> None:
    a, b = [1.1, 1.2], [2.1, 2.2]

    cos_similarity = calculate_cosine_similarity(a, b)

    assert isinstance(cos_similarity, float)
    assert math.isclose(cos_similarity, 0.9997960016298646, abs_tol=1e-9)


def test_calculate_cosine_similarity_with_negative_components() -> None:
    a, b = [-1, -1], [-2, -2]

    cos_similarity = calculate_cosine_similarity(a, b)

    assert isinstance(cos_similarity, float)
    assert math.isclose(cos_similarity, 1.0, abs_tol=1e-9)


def test_calculate_cosine_similarity_with_zero_vector() -> None:
    a, b = [0, 0], [0, 0]

    with pytest.raises(ValueError, match="Cosine similarity is undefined"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_similarity_with_mismatched_dimensions() -> None:
    a, b = [0, 0], [0, 0, 1]

    with pytest.raises(ValueError, match="Vector dimentions do not match"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_similarity_with_empty_vectors() -> None:
    a, b = [], []

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_similarity_with_non_numeric_components() -> None:
    a, b = ["hello", 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_similarity_with_boolean_components() -> None:
    a, b = [True, 1], [1, 2]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_similarity_with_non_list_inputs() -> None:
    a, b = True, [1, 2]

    with pytest.raises(TypeError, match="Both inputs must be list"):
        calculate_cosine_similarity(a, b)


def test_calculate_cosine_distance_for_identical_vectors() -> None:
    a, b = [1, 2], [1, 2]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 0.0, abs_tol=1e-9)


def test_calculate_cosine_distance_same_dir_diff_magnitude() -> None:
    a, b = [1, 3], [2, 6]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 0.0, abs_tol=1e-9)


def test_cosine_distance_perpendicular_vectors() -> None:
    a, b = [2, 0], [0, 3]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 1.0, abs_tol=1e-9)


def test_cosine_distance_opposite_vectors() -> None:
    a, b = [1, 2], [-1, -2]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 2.0, abs_tol=1e-9)


def test_cosine_distance_intermediate_similarity():
    a, b = [1, 3], [4, 5]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert 0.0 < distance <= 1.0


def test_cosine_distance_float_values() -> None:
    a, b = [1.1, 2.1], [2.2, 4.2]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 0.0, abs_tol=1e-9)


def test_cosine_distance_negative_values() -> None:
    a, b = [-1.1, -2.1], [-2.2, -4.2]

    distance = calculate_cosine_distance(a, b)

    assert isinstance(distance, float)
    assert math.isclose(distance, 0.0, abs_tol=1e-9)


def test_cosine_distance_zero_vector_first_argument() -> None:
    a, b = [0, 0], [1, 3]

    with pytest.raises(ValueError, match="Cosine similarity is undefined"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_zero_vector_second_argument() -> None:
    a, b = [9, 1], [0, 0]

    with pytest.raises(ValueError, match="Cosine similarity is undefined"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_mismatched_dimensions() -> None:
    a, b = [9, 1], [0]

    with pytest.raises(ValueError, match="Vector dimentions do not match"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_empty_first_vector() -> None:
    a, b = [], [0]

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_empty_second_vector() -> None:
    a, b = [1, 1], []

    with pytest.raises(ValueError, match="One or both vectors are empty"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_non_numeric_components() -> None:
    a, b = [1, 1], ["hello"]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_boolean_components() -> None:
    a, b = [1, True], [1, 1]

    with pytest.raises(TypeError, match="Vector components must be integers or floats"):
        calculate_cosine_distance(a, b)


def test_cosine_distance_non_list_inputs() -> None:
    a, b = [1, 100], "hello"

    with pytest.raises(TypeError, match="Both inputs must be list"):
        calculate_cosine_distance(a, b)


def test_normalize_2d_vector() -> None:
    vector = [3, 4]

    result = normalize_vector(vector)

    expected = [0.6, 0.8]

    assert all(
        math.isclose(actual, expected_value)
        for actual, expected_value in zip(result, expected, strict=True)
    )


# 2. Normalize a 3D vector [2, 3, 6].
def test_normalize_3d_vector() -> None:
    vector = [2, 3, 6]

    result = normalize_vector(vector)

    magnitude = math.sqrt(49)
    expected = [2 / magnitude, 3 / magnitude, 6 / magnitude]

    assert all(
        math.isclose(actual, expected_value)
        for actual, expected_value in zip(result, expected, strict=True)
    )


# 3. Normalize a vector containing negative values.
def test_normalize_vector_with_negative_values() -> None:
    vector = [-3, 4]

    result = normalize_vector(vector)

    expected = [-0.6, 0.8]

    assert all(
        math.isclose(actual, expected_value)
        for actual, expected_value in zip(result, expected, strict=True)
    )


# 4. Normalize a vector containing floats.
def test_normalize_vector_with_float_values() -> None:
    vector = [1.5, 2.5]

    result = normalize_vector(vector)

    magnitude = math.sqrt(1.5**2 + 2.5**2)
    expected = [1.5 / magnitude, 2.5 / magnitude]

    assert all(
        math.isclose(actual, expected_value)
        for actual, expected_value in zip(result, expected, strict=True)
    )


# 5. Normalize a single-component vector.
def test_normalize_single_component_vector() -> None:
    vector = [5]

    result = normalize_vector(vector)

    assert len(result) == 1
    assert math.isclose(result[0], 1.0)


# 6. Reject a zero vector.
def test_normalize_zero_vector() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        normalize_vector([0, 0, 0])


# 7. Reject an empty vector.
def test_normalize_empty_vector() -> None:
    with pytest.raises(ValueError, match="empty"):
        normalize_vector([])


# 8. Reject non-numeric components.
def test_normalize_vector_with_non_numeric_components() -> None:
    with pytest.raises(TypeError):
        normalize_vector([1, "hello", 3])


# 9. Reject boolean components.
def test_normalize_vector_with_boolean_components() -> None:
    with pytest.raises(TypeError):
        normalize_vector([1, True, 3])


# 10. Reject non-list inputs.
@pytest.mark.parametrize(
    "vector",
    [
        (1, 2, 3),
        "123",
        123,
        None,
        {1, 2, 3},
    ],
)
def test_normalize_non_list_input(vector: object) -> None:
    with pytest.raises(TypeError):
        normalize_vector(vector)


# 11. Verify original vector remains unchanged.
def test_normalize_vector_does_not_modify_original() -> None:
    vector = [3, 4]
    original_vector = vector.copy()

    normalize_vector(vector)

    assert vector == original_vector


# 12. Verify normalized vector has magnitude approximately 1.
@pytest.mark.parametrize(
    "vector",
    [
        [3, 4],
        [2, 3, 6],
        [-3, 4],
        [1.5, 2.5],
        [5],
    ],
)
def test_normalized_vector_has_unit_magnitude(
    vector: list[int | float],
) -> None:
    result = normalize_vector(vector)

    magnitude = math.sqrt(sum(component**2 for component in result))

    assert math.isclose(magnitude, 1.0, abs_tol=1e-9)
