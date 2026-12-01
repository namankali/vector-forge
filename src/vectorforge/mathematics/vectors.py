def get_vector_dimension(vector: list[int | float]) -> int:
    """Return no. of components in vector"""
    if (
        isinstance(vector, list)
        and all(isinstance(component, (int, float)) for component in vector)
        and not isinstance(vector, bool)
    ):
        return len(vector)
    else:
        raise TypeError("vectors are not int or float")
