# input_clips/

Drop screen recordings (`.mp4`) into `input_clips/<airtable_record_id>/` before running `generate-reel`.

Files are used in filename-sorted order — name them `01.mp4`, `02.mp4`, ... to control scene order.

If a scene has no matching clip, the generator falls back to Pexels B-roll (or a solid color if no Pexels key).

## Lane priority

1. **Screen recording** — if `input_clips/<record_id>/` exists and has at least one `.mp4`, those clips are used for scenes 1..N in filename-sorted order.
2. **Pexels** — used for any remaining scenes when a Pexels API key is configured and `video.visual_lane` is not `"fallback"`.
3. **Fallback solid** — a 1080x1920 brand-color PNG for any scene still uncovered.

## Config

Set `video.visual_lane: screen_recording` in `config.yaml` to signal intent — but the folder-driven detection above works regardless. If `visual_lane: screen_recording` is set but the folder is empty or missing, the generator logs a warning and falls back to Pexels.

## Example

```
input_clips/
  recb3wYX3HcvwCDzp/
    01.mp4
    02.mp4
    03.mp4
```
