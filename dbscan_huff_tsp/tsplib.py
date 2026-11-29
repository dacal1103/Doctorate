"""Lectura de instancias TSPLIB (solo EUC_2D)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_tsplib(path):
    """Devuelve ``(nombre, coords)`` de un archivo ``.tsp`` con EDGE_WEIGHT_TYPE EUC_2D."""
    name, etype, coords, reading = Path(path).stem, None, [], False
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line == "EOF":
            continue
        if reading:
            parts = line.split()
            if len(parts) < 3:
                break
            coords.append((float(parts[1]), float(parts[2])))
        elif line.startswith("NODE_COORD_SECTION"):
            reading = True
        elif ":" in line:
            key, val = (p.strip() for p in line.split(":", 1))
            if key == "NAME":
                name = val
            elif key == "EDGE_WEIGHT_TYPE":
                etype = val
    if etype != "EUC_2D":
        raise ValueError(f"{path}: solo se admite EUC_2D (es {etype})")
    return name, np.asarray(coords, dtype=float)
