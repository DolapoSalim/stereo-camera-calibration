Outputs several different-shaped arrays bundled together: two 3×3 camera matrices, two distortion coefficient arrays, a 3×3 rotation matrix, a 3×1 translation vector,
plus scalars like baseline and reprojection error.
```.npz``` lets you save all of them as one file with one call (```np.savez(...)```) and load them back with one call, each array still labeled by name:

python <br>
```calib = np.load("stereo_calib.npz")``` <br>
```mtx_l = calib["camera_matrix_left"]``` <br>
```R = calib["R"]``` <br>
```T = calib["T"]``` <br>
<br>
No manual parsing, no risk of mixing up which number means what.
