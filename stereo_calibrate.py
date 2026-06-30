"""
Stereo Camera Calibration — Two-GoPro Fish Length Rig

USAGE
-----
From videos (frames auto-extracted):
    python stereo_calibrate.py --left_video left.mp4 --right_video right.mp4

From existing image folders (filenames must match between folders):
    python stereo_calibrate.py --left_dir frames_left --right_dir frames_right

Optional overrides:
    --checkerboard 9x6      (inner corners, cols x rows)
    --square_size 30        (mm)
    --output my_calib.npz
"""

import cv2
import numpy as np
import glob
import os
import sys
import argparse

# ─────────────────────────────────────────────────────────────────
# CONFIG — edit to match your physical checkerboard
# ─────────────────────────────────────────────────────────────────
CHECKERBOARD = (9, 6)          # number of INNER corners (cols, rows) — not squares
SQUARE_SIZE_MM = 30.0          # physical size of one square, in mm
FRAME_EXTRACT_INTERVAL = 1.0   # seconds between extracted frames (video mode)
MIN_PAIRS_REQUIRED = 15        # hard floor; 20-40 good pairs is the real target


def extract_frames(video_path, out_dir, interval_sec=1.0):
    """Extract frames from a video at a fixed time interval."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(int(fps * interval_sec), 1)

    count, saved = 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            cv2.imwrite(os.path.join(out_dir, f"frame_{saved:04d}.png"), frame)
            saved += 1
        count += 1
    cap.release()
    print(f"  Extracted {saved} frames from {os.path.basename(video_path)} -> {out_dir}")
    return saved


def find_image_pairs(left_dir, right_dir):
    """Pair up left/right images by matching filename."""
    left = {os.path.basename(p): p for p in
            glob.glob(os.path.join(left_dir, "*.png")) + glob.glob(os.path.join(left_dir, "*.jpg"))}
    right = {os.path.basename(p): p for p in
             glob.glob(os.path.join(right_dir, "*.png")) + glob.glob(os.path.join(right_dir, "*.jpg"))}
    common = sorted(set(left) & set(right))
    return [(left[n], right[n]) for n in common]


def detect_corners(pairs, checkerboard, square_size):
    """Detect checkerboard corners; keep only pairs found in BOTH images."""
    objp = np.zeros((checkerboard[0] * checkerboard[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:checkerboard[0], 0:checkerboard[1]].T.reshape(-1, 2)
    objp *= square_size

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK

    objpoints, imgpoints_l, imgpoints_r = [], [], []
    image_size, used_pairs = None, []

    for left_path, right_path in pairs:
        img_l = cv2.imread(left_path)
        img_r = cv2.imread(right_path)
        if img_l is None or img_r is None:
            continue

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        image_size = gray_l.shape[::-1]  # (width, height)

        ret_l, corners_l = cv2.findChessboardCorners(gray_l, checkerboard, flags)
        ret_r, corners_r = cv2.findChessboardCorners(gray_r, checkerboard, flags)

        if ret_l and ret_r:
            corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints_l.append(corners_l)
            imgpoints_r.append(corners_r)
            used_pairs.append((left_path, right_path))
            print(f"  OK   {os.path.basename(left_path)}")
        else:
            print(f"  skip {os.path.basename(left_path)} (corners not found)")

    return objpoints, imgpoints_l, imgpoints_r, image_size, used_pairs


def calibrate_single(objpoints, imgpoints, image_size, label=""):
    """Calibrate one camera -> camera matrix + distortion coefficients."""
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, image_size, None, None)
    print(f"  {label} reprojection error: {ret:.4f} px")
    return mtx, dist, ret


def stereo_calibrate(objpoints, imgpoints_l, imgpoints_r, mtx_l, dist_l, mtx_r, dist_r, image_size):
    """Solve for R, T between the two cameras (intrinsics held fixed)."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    flags = cv2.CALIB_FIX_INTRINSIC

    ret, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        mtx_l, dist_l, mtx_r, dist_r,
        image_size, criteria=criteria, flags=flags
    )

    baseline_mm = float(np.linalg.norm(T))
    print(f"\n  Stereo reprojection error: {ret:.4f} px")
    print(f"  Measured baseline: {baseline_mm:.2f} mm")
    return mtx_l, dist_l, mtx_r, dist_r, R, T, E, F, ret, baseline_mm


def main():
    p = argparse.ArgumentParser(description="Stereo GoPro calibration for fish length measurement")
    p.add_argument("--left_video", type=str, help="Left camera calibration video")
    p.add_argument("--right_video", type=str, help="Right camera calibration video")
    p.add_argument("--left_dir", type=str, default="frames_left", help="Left image folder")
    p.add_argument("--right_dir", type=str, default="frames_right", help="Right image folder")
    p.add_argument("--output", type=str, default="stereo_calib.npz", help="Output calibration file")
    p.add_argument("--checkerboard", type=str, default=None, help="Inner corners, e.g. '9x6'")
    p.add_argument("--square_size", type=float, default=None, help="Square size in mm")
    args = p.parse_args()

    checkerboard = CHECKERBOARD
    if args.checkerboard:
        c, r = args.checkerboard.lower().split("x")
        checkerboard = (int(c), int(r))
    square_size = args.square_size if args.square_size else SQUARE_SIZE_MM

    print(f"Checkerboard: {checkerboard[0]}x{checkerboard[1]} inner corners, {square_size} mm squares\n")

    if args.left_video and args.right_video:
        print("Extracting frames from video...")
        extract_frames(args.left_video, args.left_dir, FRAME_EXTRACT_INTERVAL)
        extract_frames(args.right_video, args.right_dir, FRAME_EXTRACT_INTERVAL)

    pairs = find_image_pairs(args.left_dir, args.right_dir)
    print(f"\nFound {len(pairs)} candidate image pairs")
    if not pairs:
        sys.exit("No matching left/right image pairs found. Check folder paths and filenames.")

    print("\nDetecting checkerboard corners...")
    objpoints, imgpoints_l, imgpoints_r, image_size, used_pairs = detect_corners(
        pairs, checkerboard, square_size
    )

    print(f"\n{len(used_pairs)} / {len(pairs)} pairs had corners detected in BOTH images")
    if len(used_pairs) < MIN_PAIRS_REQUIRED:
        sys.exit(f"Only {len(used_pairs)} good pairs (need >= {MIN_PAIRS_REQUIRED}). "
                  f"Reshoot with more coverage of distances/angles/frame positions.")

    print("\nCalibrating left camera...")
    mtx_l, dist_l, err_l = calibrate_single(objpoints, imgpoints_l, image_size, "Left")

    print("Calibrating right camera...")
    mtx_r, dist_r, err_r = calibrate_single(objpoints, imgpoints_r, image_size, "Right")

    print("\nRunning stereo calibration...")
    mtx_l, dist_l, mtx_r, dist_r, R, T, E, F, stereo_err, baseline_mm = stereo_calibrate(
        objpoints, imgpoints_l, imgpoints_r, mtx_l, dist_l, mtx_r, dist_r, image_size
    )

    np.savez(
        args.output,
        camera_matrix_left=mtx_l, dist_coeffs_left=dist_l,
        camera_matrix_right=mtx_r, dist_coeffs_right=dist_r,
        R=R, T=T, E=E, F=F,
        image_size=image_size,
        baseline_mm=baseline_mm,
        reprojection_error=stereo_err,
        checkerboard=checkerboard,
        square_size_mm=square_size,
    )

    quality = "GOOD" if stereo_err < 1.0 else "HIGH — consider reshooting"
    print(f"\n{'=' * 50}")
    print(f"Calibration complete -> saved to: {args.output}")
    print(f"{'=' * 50}")
    print(f"  Stereo reprojection error : {stereo_err:.4f} px  ({quality})")
    print(f"  Measured baseline         : {baseline_mm:.2f} mm")
    print(f"  Image size                : {image_size[0]} x {image_size[1]}")
    print(f"  Pairs used                : {len(used_pairs)}")


if __name__ == "__main__":
    main()
