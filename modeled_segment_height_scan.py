'''
intensity response of a vector Zernike wavefront sensor to phase in the entrance pupil

the standard (non-vector) case is similar, just select one pupil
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

wvl = 532
opds = np.linspace(-500, 500, 200) # opds in entrance pupil to scan over

ints_pos = []
ints_neg = []
for opd in opds:
    phase = 2 * np.pi * opd / wvl
    pupil, pupil_mask, segment_mask = segmented_hex_pupil(pupil_size, segment_index=16, phase=phase) # entrance pupil



    small_focal_plane = mft_forward(pupil, N_b * (m/pupil_size), m) # focal plane inside dimple

    small_focal_plane *= circular_pupil(small_focal_plane.shape[0]) # mask small focal plane to avoid edge effects




    low_freq_pup = np.flip(mft_forward(small_focal_plane, pupil_size, m)) # reimaged pupil for low spatial freq
    high_freq_pup = pupil - low_freq_pup # high spatial freq from Parseval's

    # make a pupil for both a positive and negative phase shift in focal plane
    pupil1_pos = high_freq_pup + low_freq_pup * np.exp(-1j * np.pi/2) 
    pupil1_neg = high_freq_pup + low_freq_pup * np.exp(1j * np.pi/2)

    # collect intensity of reimaged pupil inside pistoned segment
    intens_pos = np.mean(np.abs(pupil1_pos[segment_mask])**2)
    intens_neg = np.mean(np.abs(pupil1_neg[segment_mask])**2)
    ints_pos.append(intens_pos)
    ints_neg.append(intens_neg)



seg_height = opds/2 # convert opd to segment height

# plot results
plt.figure(figsize=(8, 5))
plt.plot(seg_height, ints_pos, label=r'$\pi/2$ rad in Focal Plane')
plt.plot(seg_height, ints_neg, label=r'$-\pi/2$ rad in Focal Plane')

plt.xlabel('Segment Height (nm)', fontsize=16)
plt.ylabel('Intensity', fontsize=16)
plt.title('Intensity vs. DM Segment Height', fontsize=18)
plt.legend(loc='upper center')
plt.show()
