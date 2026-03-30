# Rectangular Cubemap to 360 Video Converter

Converts 6 face videos from a non-square (rectangular) room into a single equirectangular 360 video with physically correct perspective projection.

Standard cubemap tools assume square faces at equal distances from the viewer. In a rectangular room the faces are at different distances, so each subtends a different angular extent. This tool performs custom ray-box intersection to produce an accurate result.

## Requirements

- Python 3.10+
- numpy
- opencv-python
- FFmpeg (on PATH)

```bash
pip install numpy opencv-python
```

## Room Geometry

Default dimensions match the Digital Echoes installation:

| Face | Resolution | Room Axis |
|------|-----------|-----------|
| Floor | 3126 x 2960 | width x depth |
| Ceiling | 3126 x 2960 | width x depth |
| Front wall | 3126 x 1080 | width x height |
| Back wall | 3126 x 1080 | width x height |
| Left wall | 2960 x 1080 | depth x height |
| Right wall | 2960 x 1080 | depth x height |

The room is short and wide -- walls span ~40 degrees of vertical FOV, with the floor and ceiling dominating the sphere.

## Usage

### Preview (recommended first step)

Generate a single equirectangular frame to verify face orientations before committing to a full render:

```bash
python room_to_360.py \
  --floor floor.mp4 \
  --ceiling ceiling.mp4 \
  --front front.mp4 \
  --back back.mp4 \
  --left left.mp4 \
  --right right.mp4 \
  --preview
```

Output: `preview_360.jpg`

### Full conversion

```bash
python room_to_360.py \
  --floor floor.mp4 \
  --ceiling ceiling.mp4 \
  --front front.mp4 \
  --back back.mp4 \
  --left left.mp4 \
  --right right.mp4 \
  --output output_360.mp4
```

### With audio

```bash
python room_to_360.py \
  --floor floor.mp4 --ceiling ceiling.mp4 \
  --front front.mp4 --back back.mp4 \
  --left left.mp4 --right right.mp4 \
  --audio music.mp3 \
  --output output_360.mp4
```

### NVENC hardware encoding

```bash
python room_to_360.py \
  --floor floor.mp4 --ceiling ceiling.mp4 \
  --front front.mp4 --back back.mp4 \
  --left left.mp4 --right right.mp4 \
  --codec h264_nvenc \
  --output output_360.mp4
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--resolution` | `3840x1920` | Output equirectangular resolution |
| `--codec` | `libx264` | `libx264`, `libx265`, `h264_nvenc`, `hevc_nvenc` |
| `--crf` | `18` | Quality (0-51, lower = better) |
| `--preset` | `medium` | Encoder preset |
| `--room-dims W D H` | `3126 2960 1080` | Room dimensions in pixels |
| `--audio` | none | Audio file to mux into output |
| `--preview` | off | Generate single frame instead of full video |
| `--preview-output` | `preview_360.jpg` | Preview image path |

### Per-face orientation fixes

If a face appears mirrored or rotated in the preview, correct it with:

```
--flip-u-{face}       Flip horizontally
--flip-v-{face}       Flip vertically
--rotate-cw90-{face}  Rotate 90 degrees clockwise
--rotate-ccw90-{face} Rotate 90 degrees counter-clockwise
```

Where `{face}` is one of: `floor`, `ceiling`, `front`, `back`, `left`, `right`.

## How It Works

1. **Precompute remap table** -- For each pixel in the equirectangular output, trace a ray from the room center through the sphere and find which rectangular face it intersects first (ray-box intersection). Store the mapping as atlas coordinates.

2. **Frame loop** -- Read one frame from each of the 6 input videos, composite into an atlas image, apply `cv2.remap()` with the precomputed table.

3. **Encode** -- Pipe raw frames to FFmpeg for H.264/H.265 encoding with `+faststart`.

4. **Metadata** -- Inject Spherical Video V1 UUID box so 360 players (YouTube, VLC, Quest browser) recognize the output.
