from __future__ import annotations

from dataclasses import dataclass
import html

import numpy as np


@dataclass(frozen=True)
class RankedGraspRow:
    entry_order_index: int
    candidate_id: int
    before_success_rate: float | None
    after_success_rate: float | None
    status_reason: str
    position_error: float
    rotation_error: float


@dataclass(frozen=True)
class BeforeAfterPlanningReport:
    before_rows: list[RankedGraspRow]
    after_rows: list[RankedGraspRow]
    text: str
    html: str
    before_html: str
    after_html: str


def _as_float32_array(name: str, values: np.ndarray, *, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape {array.shape}")
    return array


def compute_pose_errors(
    actual_T_world: np.ndarray,
    target_T_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    actual_T_world = _as_float32_array("actual_T_world", actual_T_world, ndim=3)
    target_T_world = _as_float32_array("target_T_world", target_T_world, ndim=3)
    if actual_T_world.shape != target_T_world.shape:
        raise ValueError(
            f"Pose error input mismatch: actual shape {actual_T_world.shape} != target shape {target_T_world.shape}"
        )
    if actual_T_world.shape[-2:] != (4, 4):
        raise ValueError(f"Pose error inputs must be batches of 4x4 transforms, got {actual_T_world.shape}")

    position_error = np.linalg.norm(actual_T_world[:, :3, 3] - target_T_world[:, :3, 3], axis=1).astype(np.float32)
    relative_rotation = np.matmul(
        np.transpose(actual_T_world[:, :3, :3], (0, 2, 1)),
        target_T_world[:, :3, :3],
    )
    trace = relative_rotation[:, 0, 0] + relative_rotation[:, 1, 1] + relative_rotation[:, 2, 2]
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    rotation_error = np.arccos(cos_theta).astype(np.float32)
    return position_error, rotation_error


def _build_ranked_rows(
    *,
    entries: list[dict[str, object]],
    rank_success_rates: np.ndarray,
    position_errors: np.ndarray,
    rotation_errors: np.ndarray,
    before_success_lookup: dict[int, float],
    after_success_lookup: dict[int, float],
    status_lookup: dict[int, str],
    top_n: int,
) -> list[RankedGraspRow]:
    if not entries:
        return []

    rank_success_rates = _as_float32_array("rank_success_rates", rank_success_rates, ndim=1)
    position_errors = _as_float32_array("position_errors", position_errors, ndim=1)
    rotation_errors = _as_float32_array("rotation_errors", rotation_errors, ndim=1)
    entry_count = len(entries)
    if rank_success_rates.shape[0] != entry_count:
        raise ValueError(f"Expected {entry_count} success rates, got {rank_success_rates.shape[0]}")
    if position_errors.shape[0] != entry_count:
        raise ValueError(f"Expected {entry_count} position errors, got {position_errors.shape[0]}")
    if rotation_errors.shape[0] != entry_count:
        raise ValueError(f"Expected {entry_count} rotation errors, got {rotation_errors.shape[0]}")

    order = np.argsort(rank_success_rates)[::-1][: min(top_n, entry_count)]
    return [
        RankedGraspRow(
            entry_order_index=int(idx),
            candidate_id=int(entries[idx]["idx"]),
            before_success_rate=before_success_lookup.get(int(entries[idx]["idx"])),
            after_success_rate=after_success_lookup.get(int(entries[idx]["idx"])),
            status_reason=status_lookup[int(entries[idx]["idx"])],
            position_error=float(position_errors[idx]),
            rotation_error=float(rotation_errors[idx]),
        )
        for idx in order.tolist()
    ]


def _format_success_rate(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.5f} ({value * 100.0:.2f}%)"


def _format_ranked_rows(
    *,
    header: str,
    rows: list[RankedGraspRow],
) -> list[str]:
    lines = [header]
    if not rows:
        lines.append("  no grasps available")
        return lines

    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"  {rank}. candidate_id={row.candidate_id} "
            f"before_success_rate={_format_success_rate(row.before_success_rate)} "
            f"after_success_rate={_format_success_rate(row.after_success_rate)} "
            f"status={row.status_reason} "
            f"position_error={row.position_error:.5f}m "
            f"rotation_error={row.rotation_error:.5f}rad"
        )
    return lines


_PASS_FAIL_EXPECTED_TRUE_KEYS = {
    "planner_success",
    "planner_raw_success",
    "planner_raw_feasible",
    "planner_raw_interpolated_feasible",
    "planner_raw_converged",
    "joint_limit_ok",
}
_PASS_FAIL_EXPECTED_FALSE_KEYS = {
    "planning_failed",
    "self_collision",
    "world_collision",
}


def _status_token_style(key: str, value: str) -> str | None:
    value_lower = value.lower()
    if value_lower not in {"true", "false"}:
        return None
    is_true = value_lower == "true"
    if key in _PASS_FAIL_EXPECTED_TRUE_KEYS:
        passed = is_true
    elif key in _PASS_FAIL_EXPECTED_FALSE_KEYS:
        passed = not is_true
    else:
        return None
    return "color:#15803d; font-weight:600;" if passed else "color:#dc2626; font-weight:600;"


def _format_status_reason_html(status_reason: str) -> str:
    parts: list[str] = []
    for token in status_reason.split():
        if "=" not in token:
            parts.append(html.escape(token))
            continue
        key, value = token.split("=", 1)
        style = _status_token_style(key, value)
        escaped_key = html.escape(key)
        escaped_value = html.escape(value)
        if style is None:
            parts.append(f"{escaped_key}=<span style='{style or ''}'>{escaped_value}</span>" if style else f"{escaped_key}={escaped_value}")
        else:
            parts.append(f"{escaped_key}=<span style='{style}'>{escaped_value}</span>")
    return " ".join(parts)


def _build_html_table(
    *,
    title: str,
    subtitle: str,
    rows: list[RankedGraspRow],
) -> str:
    escaped_title = html.escape(title)
    escaped_subtitle = html.escape(subtitle)
    if not rows:
        body = (
            "<div style='padding:8px 10px; border:1px solid #e5e7eb; border-radius:8px; "
            "background:#f8fafc; color:#64748b;'>No grasps available.</div>"
        )
    else:
        row_html = []
        for rank, row in enumerate(rows, start=1):
            row_html.append(
                "<tr>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{rank}</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{row.candidate_id}</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{html.escape(_format_success_rate(row.before_success_rate))}</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{html.escape(_format_success_rate(row.after_success_rate))}</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{_format_status_reason_html(row.status_reason)}</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{row.position_error:.5f} m</td>"
                f"<td style='padding:6px 8px; border-bottom:1px solid #e5e7eb;'>{row.rotation_error:.5f} rad</td>"
                "</tr>"
            )
        body = (
            "<table style='width:100%; border-collapse:collapse; font-size:12px;'>"
            "<thead><tr style='text-align:left; background:#f8fafc;'>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Rank</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Candidate</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Est. Success Before Planning</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Est. Success After Planning</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Post-Planning Summary</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Pos Error</th>"
            "<th style='padding:6px 8px; border-bottom:1px solid #cbd5e1;'>Rot Error</th>"
            "</tr></thead>"
            f"<tbody>{''.join(row_html)}</tbody>"
            "</table>"
        )
    return (
        "<div style='margin:0 0 10px 0;'>"
        f"<div style='font-weight:700; color:#0f172a; margin-bottom:2px;'>{escaped_title}</div>"
        f"<div style='font-size:12px; color:#64748b; margin-bottom:6px;'>{escaped_subtitle}</div>"
        f"{body}"
        "</div>"
    )


def build_before_after_planning_report(
    *,
    before_entries: list[dict[str, object]],
    before_success_rates: np.ndarray,
    before_position_errors: np.ndarray,
    before_rotation_errors: np.ndarray,
    after_entries: list[dict[str, object]],
    after_success_rates: np.ndarray,
    after_palm_T_world: np.ndarray,
    before_status_lookup: dict[int, str] | None = None,
    after_status_lookup: dict[int, str] | None = None,
    top_n: int,
) -> BeforeAfterPlanningReport:
    before_success_rates = _as_float32_array("before_success_rates", before_success_rates, ndim=1)
    after_success_rates = _as_float32_array("after_success_rates", after_success_rates, ndim=1)
    after_target_palm_T_world = (
        np.stack([entry["palm_T_world"] for entry in after_entries], axis=0).astype(np.float32)
        if after_entries
        else np.zeros((0, 4, 4), dtype=np.float32)
    )
    after_position_errors, after_rotation_errors = compute_pose_errors(after_palm_T_world, after_target_palm_T_world)
    before_success_lookup = {
        int(entry["idx"]): float(before_success_rates[idx])
        for idx, entry in enumerate(before_entries)
    }
    after_success_lookup = {
        int(entry["idx"]): float(after_success_rates[idx])
        for idx, entry in enumerate(after_entries)
    }
    after_status_lookup = dict(after_status_lookup or {})
    before_status_lookup = dict(before_status_lookup or {})
    merged_before_status_lookup = {
        int(entry["idx"]): (
            before_status_lookup.get(int(entry["idx"]))
            or ("planned" if int(entry["idx"]) in after_success_lookup else "not_planned")
        )
        for entry in before_entries
    }
    merged_after_status_lookup = {
        int(entry["idx"]): after_status_lookup.get(int(entry["idx"]), "planned")
        for entry in after_entries
    }

    before_rows = _build_ranked_rows(
        entries=before_entries,
        rank_success_rates=before_success_rates,
        position_errors=before_position_errors,
        rotation_errors=before_rotation_errors,
        before_success_lookup=before_success_lookup,
        after_success_lookup=after_success_lookup,
        status_lookup=merged_before_status_lookup,
        top_n=top_n,
    )
    after_rows = _build_ranked_rows(
        entries=after_entries,
        rank_success_rates=after_success_rates,
        position_errors=after_position_errors,
        rotation_errors=after_rotation_errors,
        before_success_lookup=before_success_lookup,
        after_success_lookup=after_success_lookup,
        status_lookup=merged_after_status_lookup,
        top_n=top_n,
    )

    lines: list[str] = []
    before_title = f"Pre-Planning Top {min(top_n, len(before_entries))}/{len(before_entries)}"
    before_subtitle = "Ranked by estimated success rate; errors from planner diagnostics"
    lines.extend(
        _format_ranked_rows(
            header=f"[ranking] {before_title.lower()} ({before_subtitle.lower()})",
            rows=before_rows,
        )
    )
    after_title = f"Post-Planning Top {min(top_n, len(after_entries))}/{len(after_entries)}"
    after_subtitle = "Ranked by estimated success rate; errors vs original targets"
    lines.extend(
        _format_ranked_rows(
            header=f"[ranking] {after_title.lower()} ({after_subtitle.lower()})",
            rows=after_rows,
        )
    )
    before_html = (
        "<div style='margin:0; padding:0 0 0 10px;'>"
        f"{_build_html_table(title=before_title, subtitle=before_subtitle, rows=before_rows)}"
        "</div>"
    )
    after_html = (
        "<div style='margin:0; padding:0 0 0 10px;'>"
        f"{_build_html_table(title=after_title, subtitle=after_subtitle, rows=after_rows)}"
        "</div>"
    )
    html_content = f"{before_html}{after_html}"
    return BeforeAfterPlanningReport(
        before_rows=before_rows,
        after_rows=after_rows,
        text="\n".join(lines),
        html=html_content,
        before_html=before_html,
        after_html=after_html,
    )


def format_before_after_planning_report(
    *,
    before_entries: list[dict[str, object]],
    before_success_rates: np.ndarray,
    before_position_errors: np.ndarray,
    before_rotation_errors: np.ndarray,
    after_entries: list[dict[str, object]],
    after_success_rates: np.ndarray,
    after_palm_T_world: np.ndarray,
    before_status_lookup: dict[int, str] | None = None,
    after_status_lookup: dict[int, str] | None = None,
    top_n: int,
) -> str:
    return build_before_after_planning_report(
        before_entries=before_entries,
        before_success_rates=before_success_rates,
        before_position_errors=before_position_errors,
        before_rotation_errors=before_rotation_errors,
        after_entries=after_entries,
        after_success_rates=after_success_rates,
        after_palm_T_world=after_palm_T_world,
        before_status_lookup=before_status_lookup,
        after_status_lookup=after_status_lookup,
        top_n=top_n,
    ).text
