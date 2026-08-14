'''
modeled entrance pupil phase reconstruction for a vector Zernike wavefront sensor
'''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as color
from fourier_transform_helpers.fourier_transforms import mft_forward
from fourier_transform_helpers.pupil_masks import segmented_hex_pupil, circular_pupil


pupil_size = 128
gamma = 16 # pixels per lambda/D in focal plane
fpm_lamD = 1.25 # lambda/D radius of focal plane mask
m = 2 * fpm_lamD # number of lambda/D across focal plane diameter
N_b = pupil_size * gamma
phase = np.pi/2

pupil, pupil_mask, _ = segmented_hex_pupil(pupil_size, phase=phase) # entrance pupil

small_focal_plane = mft_forward(pupil, N_b * (m/pupil_size), m) # focal plane inside dimple

small_focal_plane *= circular_pupil(small_focal_plane.shape[0]) # mask small focal plane to avoid edge effects


low_freq_pup = np.flip(mft_forward(small_focal_plane, pupil_size, m)) # reimaged pupil for low spatial freq
high_freq_pup = pupil - low_freq_pup # high spatial freq from Parseval's

# make a pupil for a positive and a negative phase shift in focal plane
pupil1_pos = high_freq_pup + low_freq_pup * np.exp(-1j * np.pi/2) 
pupil1_neg = high_freq_pup + low_freq_pup * np.exp(1j * np.pi/2)

# collect intensity and phase terms
intens_pos = np.abs(pupil1_pos)**2
intens_neg = np.abs(pupil1_neg)**2
I_b = np.abs(low_freq_pup)**2
I_p = np.abs(pupil)**2
beta = np.angle(low_freq_pup)

# reconstruct entrance pupil phase
phi = beta - np.atan2((intens_pos - intens_neg), (4*I_b + 2*I_p - intens_pos - intens_neg))
phi = np.angle(np.exp(1j * phi))
diff = np.angle(pupil) - phi

# plot results
plt.figure(figsize=(12, 5))
plt.imshow(phi, cmap='gray')
plt.colorbar()
plt.title('Reconstructed Pupil Phase')

plt.figure(figsize=(12, 5))
plt.imshow(intens_pos, cmap='magma')
plt.colorbar()
plt.title('Positive Phase Shift Reimaged Pupil Intensity')

plt.figure(figsize=(12, 5))
plt.imshow(intens_neg, cmap='magma')
plt.colorbar()
plt.title('Negative Phase Shift Reimaged Pupil Intensity')
plt.show()
