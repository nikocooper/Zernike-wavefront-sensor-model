'''
Fourier transforms for optical propagation.
'''

import numpy as np

def mft_forward(array, N_b, m):
    """
    forward propagating MFT

    Parameters
    ----------
    array : (N_a, N_a) complex ndarray
        input pupil/focal field.
    N_b : int
        pixels in the output pupil/focal plane.
    m : float
        Diameter of focal plane in lambda/D.

    Returns
    -------
    prop : (N_b, N_b) complex ndarray
    """

    N_a = array.shape[0]

    # input plane coordinates
    x = (np.arange(N_a) - N_a/2) / N_a
    y = x

    # output plane coordinates
    u = (np.arange(N_b) - N_b/2) * m / N_b
    v = u

    # Fourier matrices
    A = np.exp(-2j * np.pi * np.outer(u, x))
    B = np.exp(-2j * np.pi * np.outer(y, v))

    prop = (m / (N_a * N_b)) * A @ array @ B

    return prop

def mft_inverse(array, N_a, m):
    """
    inverse mft propagator
    """

    N_b = array.shape[0]

    x = (np.arange(N_a) - N_a/2) / N_a
    y = x

    u = (np.arange(N_b) - N_b/2) * m / N_b
    v = u

    A = np.exp(+2j * np.pi * np.outer(x, u))
    B = np.exp(+2j * np.pi * np.outer(v, y))

    prop = (m / (N_a * N_b)) * A @ array @ B

    return prop

def fft2d(array):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(array)))

def ifft2d(array):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(array)))