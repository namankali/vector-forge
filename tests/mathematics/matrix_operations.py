def get_matrix_dimensions(matrix: list[list[int | float]]) -> tuple[int, int]:
    if not isinstance(matrix, list):
        raise TypeError("matrix should be list")
    elif not matrix:
        raise ValueError("matrix should not be empty")
    elif not all(isinstance(row, list) for row in matrix):
        raise TypeError("Matrix row should be list")
    elif not all(
        isinstance(component, (int, float)) for row in matrix for component in row
    ) or any(isinstance(comp, bool) for row in matrix for comp in row):
        raise (TypeError, "component should be int or float")
    elif not all(len(matrix[0]) == len(row) for row in matrix):
        raise ValueError("vector dimension donot match")
    else:
        return (len(matrix), len(matrix[0]))


def multiply_matrices(
    a: list[list[int | float]],
    b: list[list[int | float]],
) -> list[list[float]]:
    ...