import pytest

from vectorforge.mathematics.vectors import get_vector_dimension


def test_get_vector_dimensions() -> None:
    vector = [0.1, 0.8, 1.2]

    dimensions = get_vector_dimension(vector=vector)

    assert isinstance(dimensions, int)
    assert dimensions == 3

    vector = []
    for i in range(1, 769):
        vector.append(i)

    dimensions = get_vector_dimension(vector=vector)

    assert isinstance(dimensions, int)
    assert dimensions == 768

    vector = [1.0, "hello"]

    with pytest.raises(TypeError, match="vectors are not int or float"):
        get_vector_dimension(vector=vector)

    vector = "hello"

    with pytest.raises(TypeError, match="vectors are not int or float"):
        get_vector_dimension(vector=vector)
