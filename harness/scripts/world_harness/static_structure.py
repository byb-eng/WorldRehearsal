"""Observed architectural detail on SAM masks and VGGT surfaces.

No RGB texture, invented back faces, or camera/scaffold edits.
The optional asset extension is ignored by old, unmodified renderers.
"""
import numpy as np

POLICY = 'observed_major_structure_v2'
STYLE = 'four_tone_structure_lines_no_plain_ground_v1'


def plain_ground(label):
    """Exclude generic filled floor/road surfaces, not actual terrain landmarks."""
    import re
    words=re.findall(r'[a-z]+',label.lower())
    if any(w in words for w in ('curb','kerb','step','steps','stair','stairs','ramp','ridge','bank','bend','rail','rails','crosswalk')):
        return False
    ground={'ground','floor','pavement','sidewalk','road','roadway','asphalt'}
    modifiers={'the','a','an','flat','plain','paved','wet','dry','surface','surfaces','area','plane',
        'concrete','stone','tiled','tile','tiles','wooden','dirt','central','foreground','background',
        'left','right','visible','near','far','broad','continuous','receding'}
    return bool(set(words)&ground) and set(words)<=ground|modifiers


def structural_lines(label):
    """Style is renderer policy, independent of the agent's detail preference."""
    import re
    return not bool(re.search(r'\b(tree|trees|foliage|canopy|vegetation|bush|bushes|grass|mountain|mountains|terrain|water)\b',label,re.I))


def surface_detail(image, mask, depth, intrinsic, faces, include_lines=True):
    """Quantized world-fixed normal shading and long observed image lines.

    Lines are lifted onto the same depth mesh as the surface, so they have its
    parallax and occlusion, rather than being overlaid in screen coordinates.
    """
    import cv2
    h, w = depth.shape
    rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), .6)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(smooth)[0] if include_lines else None
    interior = cv2.erode(mask.astype('uint8'), np.ones((3, 3), 'uint8')) > 0
    ink = np.zeros((h, w), 'uint8'); accepted = []
    if lines is not None:
        ordered = sorted(lines.reshape(-1, 4), key=lambda p: -np.hypot(p[2]-p[0], p[3]-p[1]))
        for line in ordered:
            x0, y0, x1, y1 = line
            length = float(np.hypot(x1-x0, y1-y0))
            if length < max(10., .025*w):
                continue
            t = np.linspace(0, 1, max(2, int(length)))
            x = np.clip(np.rint(x0+(x1-x0)*t).astype(int), 0, w-1)
            y = np.clip(np.rint(y0+(y1-y0)*t).astype(int), 0, h-1)
            if interior[y, x].mean() < .9:
                continue
            cv2.line(ink, tuple(np.rint(line[:2]).astype(int)),
                     tuple(np.rint(line[2:]).astype(int)), 1, 1)
            accepted.append(line.tolist())
            if len(accepted) >= 160:
                break
    ink = (ink > 0) & interior
    y, x = np.nonzero(mask)
    structural_faces = faces[np.any(ink[y, x][faces], axis=1)]
    # Smooth depth only for shading. Actual geometry/depth is never altered.
    z = cv2.GaussianBlur(depth.astype('float32'), (7, 7), 1.5)
    yy, xx = np.mgrid[:h, :w]
    xyz = (np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(intrinsic).T)*z[..., None]
    dy, dx = np.gradient(xyz, axis=(0, 1))
    normal = np.cross(dx, dy)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
    light = np.array([.65, -.25, .72]); light /= np.linalg.norm(light)
    shade = np.clip(np.abs(normal @ light), 0, 1)
    levels = np.array([146, 170, 194, 218], 'uint8')
    values = shade[y, x][faces].mean(axis=1)
    face_gray = levels[np.minimum((values*4).astype(int), 3)]
    return dict(face_gray=face_gray, structure_faces=structural_faces), dict(
        policy=POLICY, style=STYLE, include_lines=include_lines, line_count=len(accepted), observed_lines=accepted,
        shading='four-level shading from smoothed VGGT normals; fixed to world',
        semantics='observed surface features, not measured architecture or completed unseen faces')


def surface_layers(xyz, data, fallback=176):
    """Backwards-compatible layers for both ordinary and spatial render paths."""
    faces = data['faces']; result = []
    if 'face_gray' in data:
        values = data['face_gray']
        if values.shape != (len(faces),):
            raise ValueError('Surface shading does not match faces')
        for gray in np.unique(values):
            result.append((xyz, faces[values == gray], int(gray)))
    else:
        result.append((xyz, faces, fallback))
    if 'edge_faces' in data:
        result.append((xyz, data['edge_faces'], 96))
    if 'structure_faces' in data:
        result.append((xyz, data['structure_faces'], 84))
    return result
