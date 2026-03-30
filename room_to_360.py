#!/usr/bin/env python3
"""
Non-square cubemap → equirectangular 360 video converter.

Converts 6 face videos from a rectangular room into a single
equirectangular 360 video with correct perspective projection.

Room geometry (pixel-proportional):
  Width (x): 3126  |  Depth (z): 2960  |  Height (y): 1080

Standard cubemap tools assume square faces at equal distances and
will NOT produce correct results for a rectangular room.
"""

import argparse
import struct
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# Face indices
FLOOR = 0
CEILING = 1
FRONT = 2
BACK = 3
LEFT = 4
RIGHT = 5

FACE_NAMES = ["floor", "ceiling", "front", "back", "left", "right"]


@dataclass
class RoomConfig:
    half_width: float = 1563.0   # x-axis (3126 / 2)
    half_depth: float = 1480.0   # z-axis (2960 / 2)
    half_height: float = 540.0   # y-axis (1080 / 2)


def compute_remap_table(out_w: int, out_h: int, room: RoomConfig,
                        face_dims: dict[int, tuple[int, int]],
                        atlas_offsets: dict[int, int]
                        ) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute (map_x, map_y) arrays for cv2.remap.

    For each output equirectangular pixel, traces a ray from the room center
    to find which face it hits and where, then maps that to atlas coordinates.

    Returns float32 arrays of shape (out_h, out_w).
    """
    hW, hD, hH = room.half_width, room.half_depth, room.half_height

    # Pixel grid → spherical coordinates
    u_idx = np.arange(out_w, dtype=np.float64)
    v_idx = np.arange(out_h, dtype=np.float64)
    uu, vv = np.meshgrid(u_idx, v_idx)

    theta = (uu + 0.5) / out_w * 2.0 * np.pi - np.pi   # longitude [-π, π]
    phi = np.pi / 2.0 - (vv + 0.5) / out_h * np.pi      # latitude [π/2, -π/2]

    # Direction vectors
    cos_phi = np.cos(phi)
    dx = cos_phi * np.sin(theta)
    dy = np.sin(phi)
    dz = cos_phi * np.cos(theta)

    # Ray-box intersection: compute t for each face
    INF = np.float64(1e30)
    eps = 1e-12
    t = np.full((6, out_h, out_w), INF, dtype=np.float64)

    # Floor: y = -hH, dy < 0
    mask = dy < -eps
    t[FLOOR][mask] = -hH / dy[mask]

    # Ceiling: y = +hH, dy > 0
    mask = dy > eps
    t[CEILING][mask] = hH / dy[mask]

    # Front: z = +hD, dz > 0
    mask = dz > eps
    t[FRONT][mask] = hD / dz[mask]

    # Back: z = -hD, dz < 0
    mask = dz < -eps
    t[BACK][mask] = -hD / dz[mask]

    # Left: x = -hW, dx < 0
    mask = dx < -eps
    t[LEFT][mask] = -hW / dx[mask]

    # Right: x = +hW, dx > 0
    mask = dx > eps
    t[RIGHT][mask] = hW / dx[mask]

    # Validate intersection points — discard hits outside the face bounds
    for face_id in range(6):
        t_face = t[face_id]
        valid = t_face < INF
        if not np.any(valid):
            continue

        hx = dx * t_face
        hy = dy * t_face
        hz = dz * t_face

        if face_id in (FLOOR, CEILING):
            # Must be within |x| <= hW and |z| <= hD
            out_of_bounds = valid & ((np.abs(hx) > hW + eps) | (np.abs(hz) > hD + eps))
        elif face_id in (FRONT, BACK):
            # Must be within |x| <= hW and |y| <= hH
            out_of_bounds = valid & ((np.abs(hx) > hW + eps) | (np.abs(hy) > hH + eps))
        else:  # LEFT, RIGHT
            # Must be within |z| <= hD and |y| <= hH
            out_of_bounds = valid & ((np.abs(hz) > hD + eps) | (np.abs(hy) > hH + eps))

        t[face_id][out_of_bounds] = INF

    # Find closest face
    face_id = np.argmin(t, axis=0).astype(np.int32)
    t_min = np.take_along_axis(t, face_id[np.newaxis], axis=0)[0]

    # Intersection points
    hit_x = t_min * dx
    hit_y = t_min * dy
    hit_z = t_min * dz

    # Compute UV per face → atlas coordinates
    map_x = np.zeros((out_h, out_w), dtype=np.float32)
    map_y = np.zeros((out_h, out_w), dtype=np.float32)

    for fid in range(6):
        mask = face_id == fid
        if not np.any(mask):
            continue

        fw, fh = face_dims[fid]
        y_off = atlas_offsets[fid]

        hx = hit_x[mask]
        hy = hit_y[mask]
        hz = hit_z[mask]

        if fid == FLOOR:
            # Looking down at floor. x → u, z → v (front=+z at top of image)
            u = (hx + hW) / (2.0 * hW) * fw
            v = (hD - hz) / (2.0 * hD) * fh
        elif fid == CEILING:
            # Looking up at ceiling.
            u = (hx + hW) / (2.0 * hW) * fw
            v = (hz + hD) / (2.0 * hD) * fh
        elif fid == FRONT:
            # Front wall at z=+hD, viewed from inside
            u = (hx + hW) / (2.0 * hW) * fw
            v = (hH - hy) / (2.0 * hH) * fh
        elif fid == BACK:
            # Back wall at z=-hD, viewed from inside (mirrored x)
            u = (hW - hx) / (2.0 * hW) * fw
            v = (hH - hy) / (2.0 * hH) * fh
        elif fid == LEFT:
            # Left wall at x=-hW, viewed from inside
            u = (hz + hD) / (2.0 * hD) * fw
            v = (hH - hy) / (2.0 * hH) * fh
        elif fid == RIGHT:
            # Right wall at x=+hW, viewed from inside
            u = (hD - hz) / (2.0 * hD) * fw
            v = (hH - hy) / (2.0 * hH) * fh

        # Clamp to safe bilinear range
        u = np.clip(u, 0.5, fw - 1.5).astype(np.float32)
        v = np.clip(v, 0.5, fh - 1.5).astype(np.float32)

        map_x[mask] = u
        map_y[mask] = v + y_off

    return map_x, map_y


def build_atlas_layout(face_dims: dict[int, tuple[int, int]]
                       ) -> tuple[int, int, dict[int, int]]:
    """
    Compute atlas dimensions and per-face Y offsets.
    Returns (atlas_width, atlas_height, offsets_dict).
    """
    atlas_w = max(fw for fw, fh in face_dims.values())
    y = 0
    offsets = {}
    for fid in range(6):
        offsets[fid] = y
        _, fh = face_dims[fid]
        y += fh
    atlas_h = y
    return atlas_w, atlas_h, offsets


def get_video_info(path: str) -> tuple[int, int, int, float]:
    """Returns (width, height, frame_count, fps) from a video file."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return w, h, n, fps


def inject_spherical_metadata(mp4_path: str) -> None:
    """
    Inject Spherical Video V1 metadata (Google/XMP UUID box)
    into the MP4 file's moov/udta. This makes players recognize
    the video as 360° equirectangular content.

    Uses ffmpeg to remux with spherical metadata.
    """
    tmp_path = mp4_path + ".tmp.mp4"
    cmd = [
        "ffmpeg", "-y", "-i", mp4_path,
        "-c", "copy",
        "-map_metadata", "0",
        "-metadata:s:v:0", "spherical=true",
        "-metadata:s:v:0", "stitching_software=room_to_360",
        "-metadata:s:v:0", "projection_type=equirectangular",
        tmp_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    # Also try the side_data approach for broader player support
    out_path = mp4_path
    cmd2 = [
        "ffmpeg", "-y", "-i", tmp_path,
        "-c", "copy",
        "-bsf:v", "h264_metadata=sei_user_data="
                   "4575756970686f6e2053706865726963616c"  # marker
                   ":delete_filler=0",
        out_path
    ]
    # If the bsf approach fails, just use the metadata version
    result = subprocess.run(cmd2, capture_output=True)
    if result.returncode != 0:
        Path(tmp_path).replace(out_path)
    else:
        Path(tmp_path).unlink(missing_ok=True)


def inject_metadata_spatial_media(mp4_path: str) -> None:
    """
    Use Google's spatialmedia tool to inject proper V1 metadata.
    Falls back to ffmpeg metadata if spatialmedia is not installed.
    """
    try:
        # Try spatialmedia package first
        result = subprocess.run(
            [sys.executable, "-m", "spatialmedia", "-i",
             "--stereo=none", mp4_path, mp4_path + ".360.mp4"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            Path(mp4_path + ".360.mp4").replace(mp4_path)
            print("360 metadata injected via spatialmedia")
            return
    except Exception:
        pass

    # Fallback: write a minimal Spherical Video V1 UUID box manually
    _inject_sv1_uuid_box(mp4_path)


def _inject_sv1_uuid_box(mp4_path: str) -> None:
    """
    Manually inject Spherical Video V1 UUID box into MP4.
    This places an XMP metadata UUID box in the moov/udta atom.
    """
    SPHERICAL_UUID = b'\xff\xcc\x82\x63\xf8\x55\x4a\x93\x88\x14\x58\x7a\x02\x52\x1f\xdd'

    spherical_xml = (
        '<?xml version="1.0"?>'
        '<rdf:SphericalVideo xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">'
        '<GSpherical:Spherical>true</GSpherical:Spherical>'
        '<GSpherical:Stitched>true</GSpherical:Stitched>'
        '<GSpherical:StitchingSoftware>room_to_360</GSpherical:StitchingSoftware>'
        '<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>'
        '</rdf:SphericalVideo>'
    ).encode('utf-8')

    uuid_box_data = SPHERICAL_UUID + spherical_xml
    uuid_box_size = 8 + len(uuid_box_data)
    uuid_box = struct.pack('>I', uuid_box_size) + b'uuid' + uuid_box_data

    data = Path(mp4_path).read_bytes()

    # Find moov box
    moov_pos = data.find(b'moov')
    if moov_pos == -1:
        print("Warning: Could not find moov box, skipping metadata injection")
        return
    moov_start = moov_pos - 4  # box size is 4 bytes before type

    # Find or create udta box inside moov
    moov_size = struct.unpack('>I', data[moov_start:moov_start + 4])[0]
    moov_end = moov_start + moov_size

    udta_pos = data.find(b'udta', moov_start, moov_end)
    if udta_pos != -1:
        # Insert uuid box at end of udta
        udta_start = udta_pos - 4
        udta_size = struct.unpack('>I', data[udta_start:udta_start + 4])[0]
        insert_pos = udta_start + udta_size

        # Update udta size
        new_udta_size = udta_size + uuid_box_size
        new_data = (data[:udta_start]
                    + struct.pack('>I', new_udta_size)
                    + data[udta_start + 4:insert_pos]
                    + uuid_box
                    + data[insert_pos:])
    else:
        # Create udta box with uuid inside, insert at end of moov
        udta_box_size = 8 + uuid_box_size
        udta_box = struct.pack('>I', udta_box_size) + b'udta' + uuid_box
        insert_pos = moov_end

        new_data = (data[:insert_pos]
                    + udta_box
                    + data[insert_pos:])
        uuid_box_size = udta_box_size  # total added

    # Update moov size
    new_moov_size = moov_size + uuid_box_size
    new_data = (new_data[:moov_start]
                + struct.pack('>I', new_moov_size)
                + new_data[moov_start + 4:])

    Path(mp4_path).write_bytes(new_data)
    print("360 metadata injected (Spherical Video V1 UUID box)")


def preview_frame(face_paths: dict[int, str], room: RoomConfig,
                  out_w: int, out_h: int, output_path: str,
                  flip_config: dict[int, dict] | None = None) -> None:
    """Generate a single equirectangular frame for orientation check."""
    print("Reading face images/first frames...")
    frames = {}
    face_dims = {}
    for fid, path in face_paths.items():
        cap = cv2.VideoCapture(path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Cannot read frame from {path}")

        if flip_config and fid in flip_config:
            frame = apply_flip(frame, flip_config[fid])

        frames[fid] = frame
        face_dims[fid] = (frame.shape[1], frame.shape[0])
        print(f"  {FACE_NAMES[fid]}: {frame.shape[1]}x{frame.shape[0]}")

    atlas_w, atlas_h, offsets = build_atlas_layout(face_dims)
    print(f"Atlas: {atlas_w}x{atlas_h}")

    print(f"Computing remap table ({out_w}x{out_h})...")
    map_x, map_y = compute_remap_table(out_w, out_h, room, face_dims, offsets)

    # Build atlas
    atlas = np.zeros((atlas_h, atlas_w, 3), dtype=np.uint8)
    for fid, frame in frames.items():
        y_off = offsets[fid]
        fh, fw = frame.shape[:2]
        atlas[y_off:y_off + fh, :fw] = frame

    # Remap
    print("Remapping...")
    equirect = cv2.remap(atlas, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    cv2.imwrite(output_path, equirect)
    print(f"Preview saved to {output_path}")


def apply_flip(frame: np.ndarray, config: dict) -> np.ndarray:
    """Apply flip/rotation transforms to a face frame."""
    if config.get("flip_u"):
        frame = cv2.flip(frame, 1)  # horizontal flip
    if config.get("flip_v"):
        frame = cv2.flip(frame, 0)  # vertical flip
    if config.get("rotate_cw90"):
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if config.get("rotate_ccw90"):
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def process_video(face_paths: dict[int, str], room: RoomConfig,
                  out_w: int, out_h: int, output_path: str,
                  codec: str = "libx264", crf: int = 18,
                  preset: str = "medium",
                  flip_config: dict[int, dict] | None = None,
                  audio_path: str | None = None) -> None:
    """Main video processing pipeline."""

    # Open all captures and detect dimensions
    caps = {}
    face_dims = {}
    frame_counts = []
    fps_values = []

    for fid, path in face_paths.items():
        w, h, n, fps = get_video_info(path)
        face_dims[fid] = (w, h)
        frame_counts.append(n)
        fps_values.append(fps)
        print(f"  {FACE_NAMES[fid]}: {w}x{h}, {n} frames, {fps:.2f} fps — {path}")
        caps[fid] = cv2.VideoCapture(path)

    # Verify consistency
    total_frames = min(frame_counts)
    fps = fps_values[0]
    if max(frame_counts) != min(frame_counts):
        print(f"Warning: frame count mismatch ({min(frame_counts)}-{max(frame_counts)}), "
              f"using minimum: {total_frames}")
    if max(fps_values) - min(fps_values) > 0.5:
        print(f"Warning: FPS mismatch ({min(fps_values):.2f}-{max(fps_values):.2f}), "
              f"using first: {fps:.2f}")

    # Build atlas layout
    atlas_w, atlas_h, offsets = build_atlas_layout(face_dims)
    print(f"Atlas: {atlas_w}x{atlas_h}")

    # Compute remap table
    print(f"Computing remap table ({out_w}x{out_h})...")
    map_x, map_y = compute_remap_table(out_w, out_h, room, face_dims, offsets)
    # Convert to fixed-point for faster remap
    map_x_fp, map_y_fp = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2, nninterpolation=False)
    print("Remap table ready.")

    # Pre-allocate atlas buffer
    atlas = np.zeros((atlas_h, atlas_w, 3), dtype=np.uint8)

    # Build FFmpeg encode command
    tmp_output = output_path + ".encoding.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
    ]

    if codec.startswith("h264_nvenc") or codec.startswith("hevc_nvenc"):
        ffmpeg_cmd += ["-c:v", codec, "-preset", "p4", "-rc", "vbr",
                       "-cq", str(crf), "-b:v", "0"]
    else:
        ffmpeg_cmd += ["-c:v", codec, "-preset", preset, "-crf", str(crf)]

    ffmpeg_cmd += [
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        tmp_output
    ]

    print(f"Encoding: {' '.join(ffmpeg_cmd)}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Frame loop
    for frame_idx in range(total_frames):
        # Read from all captures
        atlas[:] = 0
        all_ok = True
        for fid in range(6):
            if fid not in caps:
                continue
            ret, frame = caps[fid].read()
            if not ret:
                all_ok = False
                break

            if flip_config and fid in flip_config:
                frame = apply_flip(frame, flip_config[fid])

            y_off = offsets[fid]
            fh, fw = frame.shape[:2]
            atlas[y_off:y_off + fh, :fw] = frame

        if not all_ok:
            print(f"\nEarly stop at frame {frame_idx} (read failure)")
            break

        # Remap
        equirect = cv2.remap(atlas, map_x_fp, map_y_fp, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

        # Write to ffmpeg
        proc.stdin.write(equirect.tobytes())

        # Progress
        if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
            pct = (frame_idx + 1) / total_frames * 100
            print(f"\r  Frame {frame_idx + 1}/{total_frames} ({pct:.1f}%)", end="", flush=True)

    print()

    # Close
    proc.stdin.close()
    _, stderr = proc.communicate()
    for cap in caps.values():
        cap.release()

    if proc.returncode != 0:
        print(f"FFmpeg error:\n{stderr.decode()}")
        sys.exit(1)

    # Mux audio if provided
    if audio_path:
        print(f"Muxing audio from {audio_path}...")
        final_output = output_path
        cmd = [
            "ffmpeg", "-y",
            "-i", tmp_output,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            final_output
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        Path(tmp_output).unlink()
    else:
        Path(tmp_output).replace(output_path)

    print(f"Video saved to {output_path}")

    # Inject 360 metadata
    print("Injecting 360 metadata...")
    inject_metadata_spatial_media(output_path)

    print("Done!")


def parse_resolution(s: str) -> tuple[int, int]:
    parts = s.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid resolution: {s} (expected WxH)")
    return int(parts[0]), int(parts[1])


def parse_flip_args(args) -> dict[int, dict] | None:
    """Parse per-face flip/rotate flags from CLI args."""
    config = {}
    for fid, name in enumerate(FACE_NAMES):
        opts = {}
        if getattr(args, f"flip_u_{name}", False):
            opts["flip_u"] = True
        if getattr(args, f"flip_v_{name}", False):
            opts["flip_v"] = True
        if getattr(args, f"rotate_cw90_{name}", False):
            opts["rotate_cw90"] = True
        if getattr(args, f"rotate_ccw90_{name}", False):
            opts["rotate_ccw90"] = True
        if opts:
            config[fid] = opts

    return config if config else None


def main():
    parser = argparse.ArgumentParser(
        description="Convert non-square cubemap (rectangular room) to equirectangular 360 video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Preview single frame
  python room_to_360.py --floor f.mp4 --ceiling c.mp4 --front fr.mp4 \\
    --back ba.mp4 --left le.mp4 --right ri.mp4 --preview

  # Full conversion with NVENC
  python room_to_360.py --floor f.mp4 --ceiling c.mp4 --front fr.mp4 \\
    --back ba.mp4 --left le.mp4 --right ri.mp4 \\
    --codec h264_nvenc --output output_360.mp4

  # With audio
  python room_to_360.py --floor f.mp4 --ceiling c.mp4 --front fr.mp4 \\
    --back ba.mp4 --left le.mp4 --right ri.mp4 --audio music.mp3
        """
    )

    # Required face inputs
    parser.add_argument("--floor", required=True, help="Floor video path")
    parser.add_argument("--ceiling", required=True, help="Ceiling video path")
    parser.add_argument("--front", required=True, help="Front wall video path")
    parser.add_argument("--back", required=True, help="Back wall video path")
    parser.add_argument("--left", required=True, help="Left wall video path")
    parser.add_argument("--right", required=True, help="Right wall video path")

    # Room dimensions
    parser.add_argument("--room-dims", nargs=3, type=int, default=[3126, 2960, 1080],
                        metavar=("W", "D", "H"),
                        help="Room dimensions in pixels: width depth height (default: 3126 2960 1080)")

    # Output
    parser.add_argument("--output", "-o", default="output_360.mp4",
                        help="Output file path (default: output_360.mp4)")
    parser.add_argument("--resolution", type=str, default="3840x1920",
                        help="Output resolution WxH (default: 3840x1920)")

    # Encoding
    parser.add_argument("--codec", default="libx264",
                        choices=["libx264", "libx265", "h264_nvenc", "hevc_nvenc"],
                        help="Video codec (default: libx264)")
    parser.add_argument("--crf", type=int, default=18,
                        help="Quality (0-51, lower=better, default: 18)")
    parser.add_argument("--preset", default="medium",
                        help="Encoder preset (default: medium)")

    # Audio
    parser.add_argument("--audio", default=None,
                        help="Audio file to mux into output")

    # Preview
    parser.add_argument("--preview", action="store_true",
                        help="Generate single equirectangular frame for orientation check")
    parser.add_argument("--preview-output", default="preview_360.jpg",
                        help="Preview image output path (default: preview_360.jpg)")

    # Per-face orientation fixes
    for name in FACE_NAMES:
        parser.add_argument(f"--flip-u-{name}", action="store_true",
                            help=f"Flip {name} face horizontally")
        parser.add_argument(f"--flip-v-{name}", action="store_true",
                            help=f"Flip {name} face vertically")
        parser.add_argument(f"--rotate-cw90-{name}", action="store_true",
                            help=f"Rotate {name} face 90° clockwise")
        parser.add_argument(f"--rotate-ccw90-{name}", action="store_true",
                            help=f"Rotate {name} face 90° counter-clockwise")

    args = parser.parse_args()

    # Parse resolution
    out_w, out_h = parse_resolution(args.resolution)

    # Room config
    w, d, h = args.room_dims
    room = RoomConfig(half_width=w / 2.0, half_depth=d / 2.0, half_height=h / 2.0)

    # Face paths
    face_paths = {
        FLOOR: args.floor,
        CEILING: args.ceiling,
        FRONT: args.front,
        BACK: args.back,
        LEFT: args.left,
        RIGHT: args.right,
    }

    # Validate files exist
    for fid, path in face_paths.items():
        if not Path(path).exists():
            print(f"Error: {FACE_NAMES[fid]} file not found: {path}")
            sys.exit(1)

    # Parse flip config (convert hyphens to underscores for attr access)
    for name in FACE_NAMES:
        for prefix in ["flip_u", "flip_v", "rotate_cw90", "rotate_ccw90"]:
            hyphen_key = f"{prefix}_{name}".replace("_", "-")
            # argparse converts hyphens to underscores automatically
            pass

    flip_config = parse_flip_args(args)

    if args.preview:
        preview_frame(face_paths, room, out_w, out_h,
                      args.preview_output, flip_config)
    else:
        process_video(face_paths, room, out_w, out_h,
                      args.output, args.codec, args.crf, args.preset,
                      flip_config, args.audio)


if __name__ == "__main__":
    main()
