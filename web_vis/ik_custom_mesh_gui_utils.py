from __future__ import annotations

from collections.abc import Callable, Mapping


def get_cached_candidate_preview_index(
    preview_state: Mapping[str, object],
    *,
    show_preview: bool,
) -> int | None:
    if not show_preview:
        return None

    entries = preview_state.get("candidate_preview_entries")
    if not entries:
        return None

    if preview_state.get("object_T_world_np") is None:
        return None

    entry_count = len(entries)
    if entry_count == 0:
        return None

    current_index = int(preview_state.get("candidate_preview_index", -1))
    if current_index < 0:
        return 0
    return min(current_index, entry_count - 1)


def restore_cached_candidate_preview(
    preview_state: Mapping[str, object],
    *,
    show_preview: bool,
    show_candidate_preview: Callable[[int], None],
) -> bool:
    preview_index = get_cached_candidate_preview_index(preview_state, show_preview=show_preview)
    if preview_index is None:
        return False

    show_candidate_preview(preview_index)
    return True
