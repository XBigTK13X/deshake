import sys
import cv2
import numpy as np
from stabilizer.ffmpeg_io import open_raw_decoder


def compute_histogram_correlation(prev_gray, curr_gray):
    prev_hist = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    curr_hist = cv2.calcHist([curr_gray], [0], None, [64], [0, 256])
    cv2.normalize(prev_hist, prev_hist)
    cv2.normalize(curr_hist, curr_hist)
    return float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))


def prepare_gradient_cache(gray_frame, margin=32, stride=2, min_grad=2.0):
    gray_flt = gray_frame.astype(np.float32)
    grad_x = cv2.Sobel(gray_flt, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    grad_y = cv2.Sobel(gray_flt, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    sub_y = slice(margin, -margin, stride)
    sub_x = slice(margin, -margin, stride)
    gx_sub = grad_x[sub_y, sub_x]
    gy_sub = grad_y[sub_y, sub_x]
    val_sub = gray_flt[sub_y, sub_x]
    edge_mask = np.hypot(gx_sub, gy_sub) > min_grad
    edge_count = int(np.sum(edge_mask))
    if edge_count < 300:
        return None
    return {
        "sub_y": sub_y,
        "sub_x": sub_x,
        "edge_mask": edge_mask,
        "gx_vec": gx_sub[edge_mask],
        "gy_vec": gy_sub[edge_mask],
        "val_vec": val_sub[edge_mask],
        "width": gray_frame.shape[1],
        "height": gray_frame.shape[0],
    }


def refine_translation_irls(grad_cache, curr_gray, init_dx, init_dy, max_iters=3):
    if grad_cache is None:
        return init_dx, init_dy

    dx = float(init_dx)
    dy = float(init_dy)
    curr_flt = curr_gray.astype(np.float32)
    sub_y = grad_cache["sub_y"]
    sub_x = grad_cache["sub_x"]
    edge_mask = grad_cache["edge_mask"]
    gx_vec = grad_cache["gx_vec"]
    gy_vec = grad_cache["gy_vec"]
    val_vec = grad_cache["val_vec"]
    width = grad_cache["width"]
    height = grad_cache["height"]

    for _ in range(max_iters):
        warp_mat = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        warped = cv2.warpAffine(
            curr_flt,
            warp_mat,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        diff = warped[sub_y, sub_x][edge_mask] - val_vec
        abs_diff = np.abs(diff)
        mad = float(np.median(abs_diff)) + 1e-3
        weights = 1.0 / (1.0 + (abs_diff / (2.5 * mad)) ** 2)

        h11 = float(np.sum(weights * gx_vec * gx_vec))
        h12 = float(np.sum(weights * gx_vec * gy_vec))
        h22 = float(np.sum(weights * gy_vec * gy_vec))
        b1 = float(np.sum(weights * gx_vec * diff))
        b2 = float(np.sum(weights * gy_vec * diff))
        det = h11 * h22 - h12 * h12
        if abs(det) < 1e-6:
            break

        step_x = (h22 * b1 - h12 * b2) / det
        step_y = (-h12 * b1 + h11 * b2) / det
        if np.hypot(step_x, step_y) > 1.5:
            break
        dx -= step_x
        dy -= step_y
        if np.hypot(step_x, step_y) < 1e-4:
            break

    if np.hypot(dx - init_dx, dy - init_dy) > 1.5:
        return init_dx, init_dy
    return dx, dy


def estimate_tiled_similarity(
    prev_gray,
    curr_gray,
    hann_window,
    grid_rows=4,
    grid_cols=4,
    min_tile_std=3.5,
    min_tile_response=0.12,
    ransac_threshold=0.75,
    grad_cache=None,
):
    height, width = prev_gray.shape
    tile_h = height // grid_rows
    tile_w = width // grid_cols

    pts_prev = []
    pts_curr = []
    responses = []
    raw_dx = []
    raw_dy = []

    for rr in range(grid_rows):
        y_start = rr * tile_h
        y_end = y_start + tile_h
        for cc in range(grid_cols):
            x_start = cc * tile_w
            x_end = x_start + tile_w
            tile_prev = prev_gray[y_start:y_end, x_start:x_end].astype(np.float32)
            tile_curr = curr_gray[y_start:y_end, x_start:x_end].astype(np.float32)
            if float(np.std(tile_prev)) < min_tile_std or float(np.std(tile_curr)) < min_tile_std:
                continue

            (shift_x, shift_y), response = cv2.phaseCorrelate(
                tile_prev, tile_curr, hann_window
            )
            if response >= min_tile_response:
                center_x = x_start + tile_w * 0.5
                center_y = y_start + tile_h * 0.5
                pts_prev.append([center_x, center_y])
                pts_curr.append([center_x + shift_x, center_y + shift_y])
                responses.append(float(response))
                raw_dx.append(float(shift_x))
                raw_dy.append(float(shift_y))

    valid_tiles = len(pts_prev)
    if valid_tiles < 3:
        return {
            "dx": 0.0,
            "dy": 0.0,
            "dtheta": 0.0,
            "scale": 1.0,
            "confidence": 0.0,
            "response": 0.0,
            "inliers": 0,
            "valid_tiles": valid_tiles,
        }

    arr_prev = np.array(pts_prev, dtype=np.float32)
    arr_curr = np.array(pts_curr, dtype=np.float32)
    arr_resp = np.array(responses, dtype=np.float64)

    if valid_tiles >= 4:
        affine_mat, inlier_flags = cv2.estimateAffinePartial2D(
            arr_prev,
            arr_curr,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_threshold,
            maxIters=1000,
            confidence=0.995,
        )
    else:
        affine_mat = None
        inlier_flags = None

    if affine_mat is not None and inlier_flags is not None:
        inlier_mask = inlier_flags.flatten() == 1
        inlier_count = int(np.sum(inlier_mask))
        if inlier_count >= 3:
            scale = float(np.hypot(affine_mat[0, 0], affine_mat[1, 0]))
            angle_deg = float(np.degrees(np.arctan2(affine_mat[1, 0], affine_mat[0, 0])))
            if 0.90 <= scale <= 1.10 and abs(angle_deg) <= 5.0:
                mid_x = width * 0.5
                mid_y = height * 0.5
                center_dx = float(
                    (affine_mat[0, 0] * mid_x + affine_mat[0, 1] * mid_y + affine_mat[0, 2])
                    - mid_x
                )
                center_dy = float(
                    (affine_mat[1, 0] * mid_x + affine_mat[1, 1] * mid_y + affine_mat[1, 2])
                    - mid_y
                )
                if (
                    grad_cache is not None
                    and inlier_count >= 6
                    and abs(scale - 1.0) < 0.0015
                    and abs(angle_deg) < 0.05
                    and np.hypot(center_dx, center_dy) <= 15.0
                ):
                    center_dx, center_dy = refine_translation_irls(
                        grad_cache, curr_gray, center_dx, center_dy
                    )
                med_response = float(np.median(arr_resp[inlier_mask]))
                inlier_ratio = float(inlier_count) / float(grid_rows * grid_cols)
                confidence = min(1.0, med_response * (0.4 + 0.6 * min(1.0, inlier_ratio * 2.0)))
                return {
                    "dx": center_dx,
                    "dy": center_dy,
                    "dtheta": angle_deg,
                    "scale": scale,
                    "confidence": confidence,
                    "response": med_response,
                    "inliers": inlier_count,
                    "valid_tiles": valid_tiles,
                }

    arr_dx = np.array(raw_dx, dtype=np.float64)
    arr_dy = np.array(raw_dy, dtype=np.float64)
    med_dx = float(np.median(arr_dx))
    med_dy = float(np.median(arr_dy))
    dists = np.hypot(arr_dx - med_dx, arr_dy - med_dy)
    close_mask = dists <= 1.2
    close_count = int(np.sum(close_mask))
    if close_count >= 3:
        final_dx = float(np.median(arr_dx[close_mask]))
        final_dy = float(np.median(arr_dy[close_mask]))
        med_response = float(np.median(arr_resp[close_mask]))
        confidence = min(1.0, med_response * (float(close_count) / float(grid_rows * grid_cols)))
        return {
            "dx": final_dx,
            "dy": final_dy,
            "dtheta": 0.0,
            "scale": 1.0,
            "confidence": confidence,
            "response": med_response,
            "inliers": close_count,
            "valid_tiles": valid_tiles,
        }

    return {
        "dx": 0.0,
        "dy": 0.0,
        "dtheta": 0.0,
        "scale": 1.0,
        "confidence": 0.0,
        "response": 0.0,
        "inliers": 0,
        "valid_tiles": valid_tiles,
    }


def detect_cut_transition(hist_corr, motion_info, prev_gray, curr_gray):
    step_mag = float(np.hypot(motion_info["dx"], motion_info["dy"]))
    inliers = motion_info["inliers"]
    response = motion_info["response"]

    if inliers >= 6 and response >= 0.40 and step_mag <= 60.0:
        return False

    if hist_corr < 0.70 and response < 0.35:
        return True

    if inliers < 4 and hist_corr < 0.88:
        return True

    if step_mag > 65.0 and response < 0.30:
        return True

    if hist_corr < 0.50:
        mad_val = float(
            np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)))
        )
        if mad_val > 22.0:
            return True

    return False


def build_motion_table(
    input_path,
    width,
    height,
    total_frames,
    sample_seconds=None,
    sample_offset="00:02:00",
    grid_rows=4,
    grid_cols=4,
    anchor_max_disp=12.0,
    anchor_max_scale_dev=0.015,
):
    frame_bytes = width * height
    tile_h = height // grid_rows
    tile_w = width // grid_cols
    hann_window = cv2.createHanningWindow((tile_w, tile_h), cv2.CV_32F)

    decoder = open_raw_decoder(
        input_path,
        pix_fmt="gray",
        sample_seconds=sample_seconds,
        sample_offset=sample_offset,
    )

    prev_gray = None
    prev_grad_cache = None
    anchor_gray = None
    anchor_grad_cache = None
    anchor_active = False
    shot_id = 0
    cum_x = 0.0
    cum_y = 0.0
    cum_scale = 1.0
    motion_table = []
    frame_index = 0

    try:
        while True:
            raw_frame = decoder.stdout.read(frame_bytes)
            if len(raw_frame) < frame_bytes:
                break

            curr_gray = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width))
            curr_grad_cache = prepare_gradient_cache(curr_gray)

            if prev_gray is None:
                anchor_gray = curr_gray.copy()
                anchor_grad_cache = curr_grad_cache
                anchor_active = True
                motion_table.append(
                    {
                        "frame": frame_index,
                        "shot_id": shot_id,
                        "is_cut": True,
                        "dx": 0.0,
                        "dy": 0.0,
                        "dtheta": 0.0,
                        "scale": 1.0,
                        "confidence": 1.0,
                        "response": 1.0,
                        "inliers": grid_rows * grid_cols,
                        "hist_corr": 1.0,
                        "anchor_x": 0.0,
                        "anchor_y": 0.0,
                        "anchor_conf": 1.0,
                    }
                )
            else:
                hist_corr = compute_histogram_correlation(prev_gray, curr_gray)
                step_info = estimate_tiled_similarity(
                    prev_gray,
                    curr_gray,
                    hann_window,
                    grid_rows=grid_rows,
                    grid_cols=grid_cols,
                    grad_cache=prev_grad_cache,
                )
                is_cut = detect_cut_transition(hist_corr, step_info, prev_gray, curr_gray)

                if is_cut:
                    shot_id += 1
                    anchor_gray = curr_gray.copy()
                    anchor_grad_cache = curr_grad_cache
                    anchor_active = True
                    cum_x = 0.0
                    cum_y = 0.0
                    cum_scale = 1.0
                    motion_table.append(
                        {
                            "frame": frame_index,
                            "shot_id": shot_id,
                            "is_cut": True,
                            "dx": 0.0,
                            "dy": 0.0,
                            "dtheta": 0.0,
                            "scale": 1.0,
                            "confidence": 1.0,
                            "response": 1.0,
                            "inliers": grid_rows * grid_cols,
                            "hist_corr": hist_corr,
                            "anchor_x": 0.0,
                            "anchor_y": 0.0,
                            "anchor_conf": 1.0,
                        }
                    )
                else:
                    cum_x += step_info["dx"]
                    cum_y += step_info["dy"]
                    cum_scale *= step_info["scale"]

                    anchor_x = None
                    anchor_y = None
                    anchor_conf = 0.0
                    if anchor_active:
                        if (
                            abs(cum_x) > anchor_max_disp
                            or abs(cum_y) > anchor_max_disp
                            or abs(cum_scale - 1.0) > anchor_max_scale_dev
                        ):
                            anchor_active = False
                        else:
                            anchor_info = estimate_tiled_similarity(
                                anchor_gray,
                                curr_gray,
                                hann_window,
                                grid_rows=grid_rows,
                                grid_cols=grid_cols,
                                grad_cache=anchor_grad_cache,
                            )
                            if anchor_info["inliers"] >= 6 and anchor_info["response"] >= 0.35:
                                anchor_x = anchor_info["dx"]
                                anchor_y = anchor_info["dy"]
                                anchor_conf = anchor_info["confidence"]
                            elif anchor_info["inliers"] < 4:
                                anchor_active = False

                    motion_table.append(
                        {
                            "frame": frame_index,
                            "shot_id": shot_id,
                            "is_cut": False,
                            "dx": step_info["dx"],
                            "dy": step_info["dy"],
                            "dtheta": step_info["dtheta"],
                            "scale": step_info["scale"],
                            "confidence": step_info["confidence"],
                            "response": step_info["response"],
                            "inliers": step_info["inliers"],
                            "hist_corr": hist_corr,
                            "anchor_x": anchor_x,
                            "anchor_y": anchor_y,
                            "anchor_conf": anchor_conf,
                        }
                    )

            prev_gray = curr_gray
            prev_grad_cache = curr_grad_cache
            frame_index += 1

            if frame_index % 48 == 0 or frame_index == total_frames:
                if total_frames > 0:
                    percent = min(100.0, (frame_index / total_frames) * 100.0)
                    sys.stdout.write(
                        f"\r  Pass 1 (Analyzing): {frame_index}/{total_frames} ({percent:.1f}%)"
                    )
                else:
                    sys.stdout.write(f"\r  Pass 1 (Analyzing): {frame_index}")
                sys.stdout.flush()
    finally:
        decoder.stdout.close()
        decoder_err = decoder.stderr.read().decode(errors="replace")
        decoder.wait()
        print()

    if decoder.returncode != 0:
        raise RuntimeError(f"Analysis decoder error: {decoder_err.strip()}")

    return motion_table
