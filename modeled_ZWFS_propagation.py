'''
modeled entrance pupil phase reconstruction for a Zernike wavefront sensor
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

small_focal_plane = mft_forward(pupil, N_b * (m/pupil_size), m) # focal plane inside the dimple

small_focal_plane *= circular_pupil(small_focal_plane.shape[0]) # mask small focal plane to avoid edge effects


low_freq_pup = np.flip(mft_forward(small_focal_plane, pupil_size, m)) # pupil plane for low spatial freq
high_freq_pup = pupil - low_freq_pup # high spatial freq from Parseval's
pupil1 = high_freq_pup + low_freq_pup * np.exp(1j * np.pi/2) # phasr shift low spatial freq (same as adding phase shift inside dimple in focal plane)
# collect intensity and phase terms
I_z = np.abs(pupil1)**2
I_b = np.abs(low_freq_pup)**2
I_p = np.abs(pupil)**2
beta = np.angle(low_freq_pup)

phi = np.pi/4 + beta + np.arcsin((I_z - (I_p + 2*I_b))/ (2*np.sqrt(2*I_b*I_p))) # reconstruct entrance pupil phase
diff = np.angle(pupil) - phi


# plot results
plt.figure(figsize=(12, 5))
plt.imshow(phi, cmap='gray')
plt.colorbar(label='Phase (radians)')
plt.title('Reconstructed Pupil Phase')

plt.figure(figsize=(12, 5))
plt.imshow(I_z, cmap='magma')
plt.colorbar(label='Intensity')
plt.title('Reimaged Pupil Intensity')
plt.show()
