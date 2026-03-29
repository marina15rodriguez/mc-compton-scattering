"""Detector geometry: pixel image and scattered photon tracking."""

import numpy as np


class Image:
    """2D pixel detector image centred at the beam axis.

    Pixels are square with side `pixelsize` [cm]. The detector spans
    [-xs/2, xs/2] × [-ys/2, ys/2].

    Args:
        xs_detector: detector width  [cm]
        ys_detector: detector height [cm]
        pixelsize:   pixel side length [cm]
    """

    def __init__(self, xs_detector, ys_detector, pixelsize):
        self.xs_detector = xs_detector
        self.ys_detector = ys_detector
        self.pixelsize = pixelsize
        nx = int(xs_detector / pixelsize)
        ny = int(ys_detector / pixelsize)
        self.image = np.zeros((ny, nx), dtype=float)

    def add_count(self, co_e):
        """Increment the pixel at detector position co_e.

        Args:
            co_e: (x, y) position on the detector [cm]
        """
        x, y = co_e
        nx = self.image.shape[1]
        ny = self.image.shape[0]

        # Map from physical coordinates to pixel indices
        col = int((x + self.xs_detector / 2.0) / self.pixelsize)
        row = int((y + self.ys_detector / 2.0) / self.pixelsize)

        if 0 <= col < nx and 0 <= row < ny:
            self.image[row, col] += 1


def get_detector_position_co(co_i, d, z_detector, xs_detector, ys_detector):
    """Find where a scattered photon hits the detector plane.

    Propagates the ray  r(t) = co_i + t·d  to z = z_detector and checks
    whether the intersection lies within the detector active area.

    Args:
        co_i:        interaction point [x, y, z] in [cm]
        d:           unit direction vector of the scattered photon
        z_detector:  z coordinate of the detector plane [cm]
        xs_detector: detector width  [cm] (centred at x = 0)
        ys_detector: detector height [cm] (centred at y = 0)

    Returns:
        (x, y) on the detector [cm], or None if outside the active area
        or if the photon travels away from the detector.
    """
    if d[2] == 0.0:
        return None   # photon travels parallel to detector plane

    t = (z_detector - co_i[2]) / d[2]
    if t < 0:
        return None   # photon scattered back toward the source

    x = co_i[0] + t * d[0]
    y = co_i[1] + t * d[1]

    if abs(x) <= xs_detector / 2.0 and abs(y) <= ys_detector / 2.0:
        return (x, y)
    return None
