"""Ordinary takeover: valid replay followed by a current-main instantaneous gate."""

import math
from inference.system.replay_cache import apply_replay_reset as replay_to_current


def takeover_decision(mean_decision, confidence, frame, *, threshold=0.75):
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("instant threshold must be finite and in (0, 1]")
    # Never use an old window or a candidate score as main reliability.
    current = mean_decision.get("end_frame") == frame
    mean = mean_decision.get("mean_confidence")
    ready = (
        current
        and mean_decision.get("ready", False)
        and mean_decision.get("window_frames") == 50
    )
    mean_low = bool(ready and mean is not None and math.isfinite(mean) and mean < 0.75)
    instant_low = math.isfinite(confidence) and confidence < threshold
    return dict(
        policy="post_replay_main_instant_only",
        threshold=threshold,
        diagnostic_mean_threshold=0.75,
        window_frames=50,
        frame=frame,
        mean_ready=bool(ready),
        main_mean=mean if ready else None,
        main_instant=confidence,
        mean_low=mean_low,
        instant_low=instant_low,
        mean_gate_enabled=False,
        allowed=instant_low,
    )


def apply_replay_reset(
    fast,
    historical_image,
    slow_box,
    current_image,
    frame,
    main,
    *,
    mean_decision,
    grid_selection="window_mean",
    threshold=0.75,
    **kwargs,
):
    decision = {}

    def qualify(*_):
        # Invoked by replay_to_current only AFTER tracking the candidate to this frame.
        decision.update(
            takeover_decision(
                mean_decision, float(main.confidence), frame, threshold=threshold
            )
        )
        return decision["allowed"]

    # Replace both the pre-replay mean gate and old overlap deferral. Finite
    # candidate scores, valid geometry and cache coverage remain mandatory.
    kwargs.pop("redundant_fn", None)
    prediction, accepted, details = replay_to_current(
        fast,
        historical_image,
        slow_box,
        current_image,
        frame,
        main,
        grid_selection="max",
        acceptable_fn=qualify,
        redundant_fn=lambda *_: False,
        **kwargs,
    )
    details.update(
        version="instant-confidence",
        policy_revision="instant-only",
        pre_replay_gate_bypassed=True,
        takeover_gate=decision or None,
        grid_selection="main_instant_only",
        candidate_absolute_min=None,
        candidate_score_margin=None,
        main_instant_confidence_max=threshold,
    )
    if decision and not accepted:
        details["rejection_reason"] = "main_instant_not_below_threshold"
    return prediction, accepted, details
