def test_vactorforge_package_is_importable() -> None:
    """Verify that vectorforge pakage can be imported"""
    import vectorforge

    assert vectorforge.__name__ == "vectorforge"
