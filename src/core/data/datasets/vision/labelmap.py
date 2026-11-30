from pathlib import Path


def find_label_file(root: str | Path) -> Path:
    """Return the class file of a custom segmentation folder.

    ``labels.txt`` is used when it is present. A CVAT export named
    ``labelmap.txt`` is accepted otherwise.

    Args:
        root: Dataset folder that contains the images and the masks.

    Returns:
        Path: The label file.

    Raises:
        FileNotFoundError: If neither file is in ``root``.
    """
    folder = Path(root)
    for name in ("labels.txt", "labelmap.txt"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No labels.txt or labelmap.txt in {folder}."
    )


def read_label_colors(path: str | Path) -> dict[str, tuple[int, int, int]]:
    """Read a ``name:r,g,b`` label file.

    Blank lines and lines starting with ``#`` are ignored. The expected
    CVAT form is ``name:r,g,b:parts:actions``.

    Args:
        path: Path of ``labels.txt`` or ``labelmap.txt``.

    Returns:
        dict: Label name mapped to its RGB color.

    Raises:
        ValueError: If a line, a name, or a color cannot be read.
    """
    colors: dict[str, tuple[int, int, int]] = {}
    for line_number, raw_line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, color = _parse_label_line(line, path, line_number)
        if name in colors:
            raise ValueError(f"Duplicate label {name!r} in {path}, line {line_number}.")
        if color in colors.values():
            raise ValueError(f"Duplicate color {color} in {path}, line {line_number}.")
        colors[name] = color
    if not colors:
        raise ValueError(f"No labels found in {path}.")
    return colors


def _parse_label_line(line: str, path: str | Path, line_number: int) -> tuple[str, tuple[int, int, int]]:
    fields = line.split(":")
    if len(fields) < 2 or not fields[0].strip():
        raise ValueError(
            f"Invalid label line {line_number} in {path}. "
            "Expected 'name:r,g,b'."
        )
    components = [part.strip() for part in fields[1].split(",")]
    if len(components) != 3 or not all(part.isdigit() for part in components):
        raise ValueError(
            f"Invalid RGB color {fields[1]!r} in {path}, line {line_number}."
        )
    color = tuple(int(part) for part in components)
    if any(channel > 255 for channel in color):
        raise ValueError(
            f"Invalid RGB color {color} in {path}, line {line_number}."
        )
    return fields[0].strip(), color
