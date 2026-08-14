'''
Pupil functions of various shapes for optical propagation simulations.
'''

import numpy as np

def circular_pupil(size, rad=1):
    """
    Generate a circular pupil.
    """
    x = np.arange(-size//2, size//2)
    y = np.arange(-size//2, size//2)

    X, Y = np.meshgrid(x, y)

    radius = (size // 2) * rad

    pupil = np.zeros((size, size), dtype=np.complex128)
    pupil[X**2 + Y**2 <= radius**2] = 1

    return pupil

def chamfered_square_pupil(size, fill=0.9, corner_frac=0.1):
    """
    Generate a square pupil with square corner cut-outs. Replicates a DM surface with chamfered corners.

    Parameters
     - size : int
        - Output image size.

     - fill : float
        - Fraction of the array occupied by the aperture.
            1.0 fills the array, 0.9 leaves a border.

     - corner_frac : float
         - Size of each square corner cut as a fraction of the aperture width.

    Returns
     - pupil : complex ndarray
         - Complex valued square aperture.

     - mask : bool ndarray
         - mask the size of the aperture.
    """

    pupil = np.zeros((size, size), dtype=np.complex128)
    mask = np.zeros((size, size), dtype=bool)

    width = int(round(fill * size))

    x0 = (size - width) // 2
    x1 = x0 + width

    mask[x0:x1, x0:x1] = True

    cut = int(round(corner_frac * width))

    mask[x0:x0+cut, x0:x0+cut] = False          
    mask[x0:x0+cut, x1-cut:x1] = False       
    mask[x1-cut:x1, x0:x0+cut] = False  
    mask[x1-cut:x1, x1-cut:x1] = False

    pupil[mask] = 1.0

    return pupil, mask

def segmented_hex_pupil(size,
                                       segment_index=18,
                                       phase=0.0):
    """
    Generate a 37-segment hexagonal pupil with a phase offset
    applied to a single segment.

    Parameters
    ----------
    size : int
        Array size.

    segment_index : int
        Segment to receive phase offset (0-36).

    phase : float
        Phase offset (radians) applied to selected segment.

    Returns
    -------
    pupil : complex ndarray
        Complex pupil field.

    pupil_mask : bool ndarray
        Mask of the entire segmented pupil.

    segment_mask : bool ndarray
        Mask of the selected segment.
    """

    pupil = np.zeros((size, size), dtype=np.complex128)
    pupil_mask = np.zeros((size, size), dtype=bool)
    segment_mask = np.zeros((size, size), dtype=bool)

    rows = [4, 5, 6, 7, 6, 5, 4]

    seg_diam = size / 8.0
    a = seg_diam / np.sqrt(3)

    dx = np.sqrt(3) * a
    dy = 1.5 * a

    center = (size - 1) / 2
    y0 = -(len(rows) - 1) / 2 * dy

    hex_index = 0

    for r, nhex in enumerate(rows):

        y_c = y0 + r * dy
        x0 = -(nhex - 1) / 2 * dx

        for c in range(nhex):

            x_c = x0 + c * dx

            xmin = max(0, int(np.floor(center + x_c - a - 2)))
            xmax = min(size, int(np.ceil(center + x_c + a + 2)))
            ymin = max(0, int(np.floor(center + y_c - a - 2)))
            ymax = min(size, int(np.ceil(center + y_c + a + 2)))

            yy, xx = np.mgrid[ymin:ymax, xmin:xmax]

            x = xx - center - x_c
            y = yy - center - y_c

            mask_local = (
                (np.abs(x) <= np.sqrt(3) * a / 2) &
                (np.abs(y) <= a - np.abs(x) / np.sqrt(3))
            )

            segmask = np.zeros((size, size), dtype=bool)
            segmask[ymin:ymax, xmin:xmax] = mask_local

            pupil_mask |= segmask

            if hex_index == segment_index:
                pupil[segmask] = np.exp(1j * phase)
                segment_mask = segmask.copy()
            else:
                pupil[segmask] = 1.0

            hex_index += 1

    return pupil, pupil_mask, segment_mask