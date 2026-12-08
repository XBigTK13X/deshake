import numpy as np


def whittaker_smooth(coords, weights, lam=2500.0):
    count = len(coords)
    if count <= 3:
        return coords.copy()

    diag0 = weights.astype(np.float64).copy()
    diag1 = np.zeros(count - 1, dtype=np.float64)
    diag2 = np.zeros(count - 2, dtype=np.float64)

    for ii in range(count - 2):
        diag0[ii] += lam
        diag0[ii + 1] += 4.0 * lam
        diag0[ii + 2] += lam
        diag1[ii] -= 2.0 * lam
        diag1[ii + 1] -= 2.0 * lam
        diag2[ii] += lam

    chol0 = np.zeros(count, dtype=np.float64)
    chol1 = np.zeros(count - 1, dtype=np.float64)
    chol2 = np.zeros(count - 2, dtype=np.float64)

    for ii in range(count):
        val = diag0[ii]
        if ii >= 1:
            val -= chol1[ii - 1] * chol1[ii - 1]
        if ii >= 2:
            val -= chol2[ii - 2] * chol2[ii - 2]
        chol0[ii] = np.sqrt(max(val, 1e-12))

        if ii + 1 < count:
            val1 = diag1[ii]
            if ii >= 1:
                val1 -= chol2[ii - 1] * chol1[ii - 1]
            chol1[ii] = val1 / chol0[ii]

        if ii + 2 < count:
            chol2[ii] = diag2[ii] / chol0[ii]

    rhs = weights * coords
    forward = np.zeros(count, dtype=np.float64)
    for ii in range(count):
        val = rhs[ii]
        if ii >= 1:
            val -= chol1[ii - 1] * forward[ii - 1]
        if ii >= 2:
            val -= chol2[ii - 2] * forward[ii - 2]
        forward[ii] = val / chol0[ii]

    result = np.zeros(count, dtype=np.float64)
    for ii in range(count - 1, -1, -1):
        val = forward[ii]
        if ii + 1 < count:
            val -= chol1[ii] * result[ii + 1]
        if ii + 2 < count:
            val -= chol2[ii] * result[ii + 2]
        result[ii] = val / chol0[ii]

    return result


def group_shots(motion_table):
    shots = []
    if not motion_table:
        return shots

    current_shot_id = motion_table[0].get("shot_id", 0)
    current_indices = [0]

    for idx in range(1, len(motion_table)):
        entry = motion_table[idx]
        entry_shot_id = entry.get("shot_id", current_shot_id)
        if entry_shot_id != current_shot_id or entry.get("is_cut", False):
            shots.append(current_indices)
            current_shot_id = entry_shot_id
            current_indices = [idx]
        else:
            current_indices.append(idx)

    shots.append(current_indices)
    return shots


def build_shot_trajectory(motion_table, shot_indices, min_confidence=0.20):
    shot_len = len(shot_indices)
    step_x = np.zeros(shot_len, dtype=np.float64)
    step_y = np.zeros(shot_len, dtype=np.float64)
    conf = np.ones(shot_len, dtype=np.float64)
    cum_scale = 1.0

    for local_idx in range(1, shot_len):
        entry = motion_table[shot_indices[local_idx]]
        entry_conf = float(entry.get("confidence", 0.0))
        conf[local_idx] = entry_conf
        if entry_conf >= min_confidence:
            step_x[local_idx] = step_x[local_idx - 1] + float(entry["dx"])
            step_y[local_idx] = step_y[local_idx - 1] + float(entry["dy"])
            cum_scale *= float(entry.get("scale", 1.0))
        else:
            step_x[local_idx] = step_x[local_idx - 1]
            step_y[local_idx] = step_y[local_idx - 1]

    anchor_valid = np.zeros(shot_len, dtype=bool)
    anchor_x = np.zeros(shot_len, dtype=np.float64)
    anchor_y = np.zeros(shot_len, dtype=np.float64)
    for local_idx in range(shot_len):
        entry = motion_table[shot_indices[local_idx]]
        ax_val = entry.get("anchor_x")
        ay_val = entry.get("anchor_y")
        aconf = float(entry.get("anchor_conf", 0.0))
        if ax_val is not None and ay_val is not None and aconf >= 0.35:
            anchor_valid[local_idx] = True
            anchor_x[local_idx] = float(ax_val)
            anchor_y[local_idx] = float(ay_val)

    anchor_ratio = float(np.mean(anchor_valid))
    use_anchor = False
    if anchor_ratio >= 0.75 and abs(cum_scale - 1.0) < 0.012:
        valid_ax = anchor_x[anchor_valid]
        valid_ay = anchor_y[anchor_valid]
        if float(np.ptp(valid_ax)) <= 10.0 and float(np.ptp(valid_ay)) <= 10.0:
            use_anchor = True

    if use_anchor:
        traj_x = anchor_x.copy()
        traj_y = anchor_y.copy()
        for local_idx in range(1, shot_len):
            if not anchor_valid[local_idx]:
                entry = motion_table[shot_indices[local_idx]]
                if float(entry.get("confidence", 0.0)) >= min_confidence:
                    traj_x[local_idx] = traj_x[local_idx - 1] + float(entry["dx"])
                    traj_y[local_idx] = traj_y[local_idx - 1] + float(entry["dy"])
                else:
                    traj_x[local_idx] = traj_x[local_idx - 1]
                    traj_y[local_idx] = traj_y[local_idx - 1]
        return traj_x, traj_y, conf, cum_scale, True

    return step_x, step_y, conf, cum_scale, False


def classify_static_shot(traj_x, traj_y, cum_scale):
    shot_len = len(traj_x)
    if shot_len < 4:
        return False

    span_x = float(np.ptp(traj_x))
    span_y = float(np.ptp(traj_y))
    net_travel = float(np.hypot(traj_x[-1] - traj_x[0], traj_y[-1] - traj_y[0]))
    avg_speed = net_travel / float(max(1, shot_len - 1))

    if abs(cum_scale - 1.0) > 0.012:
        return False

    if span_x <= 7.5 and span_y <= 7.5 and net_travel <= 5.5 and avg_speed <= 0.14:
        return True

    return False


def compute_corrections_from_table(
    motion_table,
    min_confidence=0.20,
    min_shot_frames=4,
    max_shake_clamp=5.5,
    pan_smooth_lambda=3500.0,
):
    total_entries = len(motion_table)
    if total_entries == 0:
        return []

    shots = group_shots(motion_table)
    corrections = [
        {
            "frame": idx,
            "shot_id": motion_table[idx].get("shot_id", 0),
            "shift_x": 0.0,
            "shift_y": 0.0,
            "is_still": False,
            "used_anchor": False,
        }
        for idx in range(total_entries)
    ]

    for shot_indices in shots:
        shot_len = len(shot_indices)
        if shot_len < min_shot_frames:
            continue

        traj_x, traj_y, conf, cum_scale, used_anchor = build_shot_trajectory(
            motion_table, shot_indices, min_confidence=min_confidence
        )
        is_static = classify_static_shot(traj_x, traj_y, cum_scale)

        if is_static:
            target_x = np.full(shot_len, float(np.median(traj_x)), dtype=np.float64)
            target_y = np.full(shot_len, float(np.median(traj_y)), dtype=np.float64)
        else:
            weights = np.clip(conf, 0.05, 1.0)
            t_arr = np.arange(shot_len, dtype=np.float64)
            detrend_x = traj_x - np.polyval(np.polyfit(t_arr, traj_x, 1), t_arr)
            detrend_y = traj_y - np.polyval(np.polyfit(t_arr, traj_y, 1), t_arr)
            detrend_rms = float(np.sqrt(np.mean(detrend_x ** 2 + detrend_y ** 2)))

            if detrend_rms > 6.0:
                effective_lambda = 350.0
            elif detrend_rms > 3.0:
                effective_lambda = 1200.0
            else:
                effective_lambda = pan_smooth_lambda

            target_x = whittaker_smooth(traj_x, weights, lam=effective_lambda)
            target_y = whittaker_smooth(traj_y, weights, lam=effective_lambda)

        raw_corr_x = target_x - traj_x
        raw_corr_y = target_y - traj_y

        for local_idx, frame_idx in enumerate(shot_indices):
            frame_conf = float(conf[local_idx])
            if not is_static and frame_conf < min_confidence:
                damp = frame_conf / min_confidence
            else:
                damp = 1.0

            corr_x = float(np.clip(raw_corr_x[local_idx] * damp, -max_shake_clamp, max_shake_clamp))
            corr_y = float(np.clip(raw_corr_y[local_idx] * damp, -max_shake_clamp, max_shake_clamp))

            corrections[frame_idx] = {
                "frame": frame_idx,
                "shot_id": motion_table[frame_idx].get("shot_id", 0),
                "shift_x": corr_x,
                "shift_y": corr_y,
                "is_still": is_static,
                "used_anchor": used_anchor,
            }

    return corrections


def compute_safe_crop_scale(corrections, width, height, min_scale=1.004, max_scale=1.016):
    if not corrections:
        return min_scale

    max_shift_x = max(abs(item["shift_x"]) for item in corrections)
    max_shift_y = max(abs(item["shift_y"]) for item in corrections)
    req_scale_x = 1.0 + (2.0 * (max_shift_x + 1.0)) / float(width)
    req_scale_y = 1.0 + (2.0 * (max_shift_y + 1.0)) / float(height)
    req_scale = max(req_scale_x, req_scale_y, min_scale)
    return float(min(req_scale, max_scale))
