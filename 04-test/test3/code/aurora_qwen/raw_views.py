"""原始帧采样和裁图形状描述。

保留已发布图文数据集的采样与形状规则，供没有中间数据文件的运行使用。
"""

from hashlib import sha256
import heapq
import math

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from skimage.morphology import skeletonize


CONNECTIVITY = np.ones((3, 3), dtype=bool)
NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def integral(image):
    return np.pad(image.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))


def rectangle_mean(table, x, y, w, h):
    return (table[y + h, x + w] - table[y + h, x] - table[y, x + w] + table[y, x]) / (w * h)


def blurred(image, valid, coverage, radius):
    signal = np.asarray(Image.fromarray(image * valid).filter(ImageFilter.BoxBlur(radius)),
                        dtype=np.float32)
    weight = np.asarray(coverage.filter(ImageFilter.BoxBlur(radius)), dtype=np.float32) / 255
    return np.divide(signal, weight, out=np.zeros_like(signal), where=weight >= 0.25)


def ranked_windows(gray, size, rng):
    height, width = gray.shape
    valid = gray >= 5
    coverage = Image.fromarray(valid.astype(np.uint8) * 255)
    near = blurred(gray, valid, coverage, 2)
    far = blurred(gray, valid, coverage, 11)
    bright_structure = integral(np.maximum(near - far, 0) * valid)
    foreground = integral(valid)
    w, h = size
    for scale in (1, 0.75, 0.5):
        cw = min(width, max(24, round(w * scale)))
        ch = min(height, max(24, round(h * scale)))
        x_start, y_start = rng.integers(0, 5, size=2)
        gx = np.unique(np.r_[0, np.arange(x_start, width - cw + 1, 5), width - cw])
        gy = np.unique(np.r_[0, np.arange(y_start, height - ch + 1, 5), height - ch])
        x, y = [axis.ravel() for axis in np.meshgrid(gx, gy)]
        fraction = rectangle_mean(foreground, x, y, cw, ch)
        ix, iy = cw // 5, ch // 5
        full = rectangle_mean(bright_structure, x, y, cw, ch)
        centre = rectangle_mean(bright_structure, x + ix, y + iy, cw - 2 * ix, ch - 2 * iy)
        score = 0.5 * (full + centre)
        eligible = np.flatnonzero(fraction >= 0.98)
        if len(eligible):
            best = eligible[np.argsort(score[eligible], kind="stable")[-16:]]
            chosen = int(rng.choice(best))
            break
    else:
        chosen = int(np.lexsort((score, fraction))[-1])
    box = [int(x[chosen]), int(y[chosen]), int(x[chosen] + cw), int(y[chosen] + ch)]
    return box, float(score[chosen]), float(fraction[chosen])


def sample_crop(image, frame_id, dimensions, seed):
    seed_bytes = sha256(f"{seed}:{frame_id}".encode("ascii")).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    size = dimensions[rng.integers(len(dimensions))].tolist()
    gray = np.asarray(image.convert("L"))
    box, structure, coverage = ranked_windows(gray, size, rng)
    x0, y0, x1, y1 = box
    patch = gray[y0:y1, x0:x1]
    p10, p90 = np.percentile(patch, [10, 90])
    saturation = float(np.mean(patch >= 250))
    flags = []
    if coverage < 0.98:
        flags.append("limited_sky_area")
    if (p90 - p10 < 20 and structure < 3) or p90 < 18:
        flags.append("weak_structure")
    if saturation >= 0.25:
        flags.append("strong_saturation")
    return box, {
        "coverage": round(coverage, 4), "structure_score": round(structure, 3),
        "luminance_p10": round(float(p10), 1), "luminance_p90": round(float(p90), 1),
        "saturated_fraction": round(saturation, 4),
    }, flags


def donor_dimensions(regions):
    sizes = np.asarray([(x1 - x0, y1 - y0) for region in regions
                        for x0, y0, x1, y1 in [region["box"]]])
    lower, upper = np.percentile(sizes, [5, 95], axis=0)
    return sizes[np.all((sizes >= lower) & (sizes <= upper), axis=1)]


def unit(vector):
    return vector / max(1e-6, float(np.linalg.norm(vector)))


def axis_words(axis):
    angle = math.degrees(math.atan2(abs(axis[1]), abs(axis[0])))
    if angle <= 24:
        return "近横向"
    if angle >= 66:
        return "近竖向"
    return "左上至右下斜向" if axis[0] * axis[1] > 0 else "左下至右上斜向"


def orientation_words(vector):
    x, y = vector
    if abs(x) > 1.8 * abs(y):
        return "右侧" if x > 0 else "左侧"
    if abs(y) > 1.8 * abs(x):
        return "下侧" if y > 0 else "上侧"
    return ("右" if x > 0 else "左") + ("下侧" if y > 0 else "上侧")


def parts(mask, min_pixels, limit=4):
    labels, _ = ndimage.label(mask, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return [labels == i for i in np.argsort(sizes)[::-1][:limit] if sizes[i] >= min_pixels]


def component(mask):
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y)).astype(float)
    center = points.mean(axis=0)
    offset = points - center
    eigen, vectors = np.linalg.eigh(offset.T @ offset / len(points))
    axis = vectors[:, 1]
    if axis[0] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    along = offset @ axis
    across = offset @ normal
    a, b = np.percentile(along, [5, 95])
    lo, hi = np.percentile(across, [5, 95])
    return {
        "mask": mask, "center": center, "count": len(points), "axis": axis, "normal": normal,
        "span": b - a, "low": a, "high": b, "width": hi - lo, "along": along, "across": across,
        "ratio": float(np.sqrt((eigen[1] + 0.25) / (eigen[0] + 0.25))),
    }


def stable_axis(axes, angle_cosine=0.93):
    return all(abs(axes[0] @ axis) >= angle_cosine and axis_words(axes[0]) == axis_words(axis)
               for axis in axes[1:])


def best_pair(layer, dimension):
    if len(layer) < 2:
        return None
    a, b = layer[:2]
    if b["count"] < 0.24 * a["count"]:
        return None
    vector = b["center"] - a["center"]
    distance = np.linalg.norm(vector)
    if distance < max(5, 0.12 * dimension):
        return None
    parallel = (
        min(a["ratio"], b["ratio"]) >= 1.70
        and min(a["span"], b["span"]) >= 0.34 * dimension
        and abs(a["axis"] @ b["axis"]) >= 0.92
        and abs(vector @ a["axis"]) <= 0.70 * min(a["span"], b["span"])
        and abs(vector @ a["normal"]) >= max(4, (a["width"] + b["width"]) * 0.44)
    )
    side = "上下" if abs(vector[1]) >= abs(vector[0]) else "左右"
    return (a["center"] + b["center"]) / 2, a["axis"], parallel, side


def hole_center(group, valid, dimension):
    base = group["mask"]
    holes = ndimage.binary_fill_holes(base) & ~base & valid
    for hole in parts(holes, max(12, round(dimension**2 * 0.009)), limit=1):
        if int(hole.sum()) > 0.32 * group["count"]:
            continue
        if ndimage.distance_transform_edt(hole).max() < 2.0:
            continue
        y, x = np.nonzero(hole)
        return np.array([x.mean(), y.mean()])
    return None


def skeleton_graph(mask):
    pixels = {tuple(p) for p in np.argwhere(skeletonize(mask))}
    graph = {}
    for y, x in pixels:
        links = {}
        for dy, dx in NEIGHBORS:
            to = y + dy, x + dx
            if to not in pixels:
                continue
            if dx and dy and ((y + dy, x) in pixels or (y, x + dx) in pixels):
                continue
            links[to] = math.sqrt(2) if dx and dy else 1.0
        graph[(y, x)] = links
    return graph


def prune_tips(graph, max_length):
    for _ in range(3):
        changed = False
        for tip in [node for node, edges in graph.items() if len(edges) == 1]:
            if tip not in graph or len(graph[tip]) != 1:
                continue
            previous = tip
            node, length = next(iter(graph[tip].items()))
            route = [tip]
            while length < max_length and len(graph[node]) == 2:
                route.append(node)
                following, step = next((p, d) for p, d in graph[node].items() if p != previous)
                previous, node = node, following
                length += step
            if len(graph[node]) >= 3 and length < max_length:
                for removed in route:
                    for neighbor in tuple(graph[removed]):
                        graph[neighbor].pop(removed, None)
                    del graph[removed]
                changed = True
        if not changed:
            break


def distances(graph, start):
    distance, previous = {start: 0.0}, {}
    queue = [(0.0, start)]
    while queue:
        cost, origin = heapq.heappop(queue)
        if cost > distance[origin]:
            continue
        for end, length in graph[origin].items():
            total = cost + length
            if total < distance.get(end, math.inf):
                distance[end], previous[end] = total, origin
                heapq.heappush(queue, (total, end))
    return distance, previous


def backbone(group, dimension):
    graph = skeleton_graph(group["mask"])
    prune_tips(graph, max(4.5, 0.12 * dimension))
    tips = sorted(node for node, adjacent in graph.items() if len(adjacent) == 1)
    if not 2 <= len(tips) <= 5:
        return None
    initial, _ = distances(graph, tips[0])
    far = max((t for t in tips if t in initial), key=initial.get)
    distance, previous = distances(graph, far)
    end = max((t for t in tips if t in distance), key=distance.get)
    length = distance[end]
    if length < max(15, 0.48 * dimension):
        return None
    path = [end]
    while path[-1] != far:
        path.append(previous[path[-1]])
    if len(path) < 0.73 * len(graph):
        return None
    xy = np.asarray(path, dtype=float)[:, ::-1]
    if (xy[-1] - xy[0]) @ group["axis"] < 0:
        xy = xy[::-1]
    segments = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(segments)]
    uniform = np.linspace(0, s[-1], 29)
    samples = np.column_stack([np.interp(uniform, s, xy[:, i]) for i in range(2)])
    return ndimage.gaussian_filter1d(samples, 1.45, axis=0, mode="nearest"), s[-1]


def has_open_channel(mask, path, opening, dimension):
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y))
    normal = np.array([-opening[1], opening[0]])
    path_projection = path @ opening
    inside = float(path_projection.min())
    outside = float(min(path_projection[0], path_projection[-1]))
    if outside - inside < 0.15 * dimension:
        return False
    along = points @ opening
    across = points @ normal
    separated = 0
    for depth in np.linspace(0.48, 0.83, 4):
        width_positions = sorted(set(np.rint(across[np.abs(along - (inside + depth * (outside - inside))) <= 0.95])))
        for i, (a, b) in enumerate(zip(width_positions, width_positions[1:]), 1):
            if b - a >= max(3.5, 0.055 * dimension) and i >= 3 and len(width_positions) - i >= 3:
                separated += 1
                break
    return separated >= 2


def path_shape(group, dimension):
    spine = backbone(group, dimension)
    if spine is None:
        return None
    points, length = spine
    p = points[2:-2]
    tangent = p[3:] - p[:-3]
    headings = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    delta = np.diff(headings)
    positive, negative = float(delta[delta > 0].sum()), float(-delta[delta < 0].sum())
    chord = p[-1] - p[0]
    separation = float(np.linalg.norm(chord))
    if separation < 4:
        return None
    if max(positive, negative) >= 2.12 and min(positive, negative) <= 0.28 * max(positive, negative):
        turn_axis = unit(p[0] - p[len(p)//2]) + unit(p[-1] - p[len(p)//2])
        if (length / separation >= 1.72 and np.linalg.norm(turn_axis) >= 1.18
                and unit(tangent[1]) @ unit(tangent[-2]) <= -0.48
                and has_open_channel(group["mask"], p, unit(turn_axis), dimension)):
            return "return", orientation_words(turn_axis)
    if min(positive, negative) >= 0.77 and max(positive, negative) <= 2.6 * min(positive, negative):
        mid = len(delta) // 2
        first, second = float(delta[:mid].sum()), float(delta[mid:].sum())
        if first * second < 0 and min(abs(first), abs(second)) >= 0.57:
            return "opposite", axis_words(group["axis"])
    tangent0 = unit(chord)
    normal = np.array([-tangent0[1], tangent0[0]])
    deviations = (p - p[0]) @ normal
    middle = deviations[5:-5]
    bow = float(np.median(middle))
    if abs(bow) >= max(2.9, 0.07 * separation) and np.mean(middle * bow > 0) >= 0.90:
        return "bend", orientation_words(normal * bow)
    if max(positive, negative) <= 0.42 and np.max(np.abs(deviations)) < max(2.0, 0.055 * separation):
        return "straight", axis_words(group["axis"])
    return None


def agreed(groups, check, dimension):
    for first, second in zip(groups, groups[1:]):
        if not first or not second:
            continue
        if np.linalg.norm(first[0]["center"] - second[0]["center"]) > 0.23 * dimension:
            continue
        a, b = check(first[0]), check(second[0])
        if a is not None and a == b:
            return a
    return None


def agreed_path(groups, dimension):
    shapes = [path_shape(group[0], dimension) if group else None for group in groups]
    for i, a in enumerate(shapes[:-1]):
        if a is None or a != shapes[i + 1]:
            continue
        if np.linalg.norm(groups[i][0]["center"] - groups[i + 1][0]["center"]) > 0.20 * dimension:
            continue
        if a[0] in ("return", "opposite") and shapes.count(a) < 3:
            continue
        return a
    return None


def fine_bright_trace(smooth, valid, dimension):
    levels = np.percentile(smooth[valid], [94, 96, 98])
    samples = []
    for level in levels:
        pieces = [component(m) for m in parts(valid & (smooth >= level), 10)]
        traces = [p for p in pieces if p["ratio"] >= 6.2 and p["span"] >= 0.65 * dimension
                  and p["width"] <= 0.09 * dimension]
        samples.append(traces[0]["axis"] if traces else None)
    for a, b in zip(samples, samples[1:]):
        if a is not None and b is not None and stable_axis([a, b]):
            return axis_words(a)
    return None


def shape_caption(gray):
    valid = gray > 4
    if valid.sum() < max(25, 0.22 * gray.size):
        return "unclear", "框内看不出可连续追踪的亮带，端头和转折处都难辨。"
    weight = ndimage.gaussian_filter(valid.astype(np.float32), 1.05)
    signal = ndimage.gaussian_filter(gray.astype(np.float32) * valid, 1.05)
    smooth = np.divide(signal, weight, out=np.zeros_like(signal), where=weight >= 0.34)
    values = smooth[valid]
    p10, p90, p98 = np.percentile(values, [10, 90, 98])
    if p98 - p10 < 8:
        return "unclear", "框内亮痕的外缘很模糊，分不出清楚的亮带或端头，无法沿着它判断走向。"
    dimension = min(gray.shape)
    if p98 - p90 >= 24:
        trace = fine_bright_trace(smooth, valid, dimension)
        if trace:
            return "thin", f"框里一条细亮线沿{trace}伸展，可跟踪的这一段基本笔直。"
    sparse = p90 - p10 < 12
    ranking = (88, 92, 95, 97) if sparse else (55, 64, 73, 81)
    groups = []
    for cutoff in np.percentile(values, ranking):
        mask = valid & (smooth >= cutoff)
        groups.append([component(m) for m in parts(mask, max(12, round(0.018 * valid.sum())))])

    if sparse:
        line = agreed(groups, lambda c: axis_words(c["axis"])
                      if c["ratio"] >= 4.1 and c["span"] >= 0.50 * dimension else None, dimension)
        if line:
            return "thin", f"框内有一条细亮线沿{line}延出去，周围很难再辨出别的连续亮带。"
        return "unclear", "只能看出局部模糊的亮痕，找不到能沿着追踪的清楚端头，弯折走向难辨。"

    holes = [hole_center(g[0], valid, dimension) if g else None for g in groups]
    if any(a is not None and b is not None and np.linalg.norm(a - b) < 0.12 * dimension
           for a, b in zip(holes, holes[1:])):
        return "enclosing", "亮区沿着一小块暗隙的外侧分布，能看出近似包围的轮廓；两端的亮带是否接上还看不清。"

    pairs = [best_pair(group, dimension) for group in groups]
    pairs = [(a, b) for a, b in zip(pairs, pairs[1:]) if a and b
             and np.linalg.norm(a[0] - b[0]) < 0.16 * dimension]
    for a, b in pairs:
        if a[2] and b[2] and stable_axis([a[1], b[1]], 0.91):
            return "parallel", f"框里能分出两段{axis_words(a[1])}伸展的亮带，中间夹着暗隙；两段大致同向。"
    dominant = []
    for group in groups:
        if group and (len(group) == 1 or group[1]["count"] < 0.48 * group[0]["count"]):
            dominant.append(group)
        else:
            dominant.append([])
    bend = agreed_path(dominant, dimension)
    if bend:
        name, detail = bend
        if name == "return":
            return name, f"轮廓在一端收拢，两段亮边朝{detail}分开，中间留有开口；细亮带是否在收拢处折回仍难看清。"
        if name == "opposite":
            return name, f"顺着{detail}的亮区外缘看，前后各有一处朝不同方向的转折，中间的细亮带能否连起来还不清楚。"
        if name == "bend":
            return name, f"顺着主亮带的边缘看，靠中间的一段向{detail}弯出，走向呈弧形。"
        return name, f"主亮带大致沿{detail}穿过框内，可追踪的一段接近直线。"

    for a, b in pairs:
        if a[3] == b[3]:
            return "separated", f"框内{a[3]}能看到两段分开的亮区，之间有一段暗间隔，延到两端时是否接在一起看不清。"

    elongation = agreed(groups, lambda part: axis_words(part["axis"])
                        if part["ratio"] >= 1.52 and part["span"] >= .44 * dimension else None, dimension)
    if elongation:
        return "stretched", f"主体拉成长条，整体沿{elongation}延伸；边缘能辨，两端在框内怎样接续还看不清。"

    main = [g[0] for g in groups if g]
    if len(main) >= 3 and all(part["ratio"] < 1.52 for part in main) and min(
            part["span"] for part in main) >= .23 * dimension:
        return "compact", "主体呈一片较紧凑的亮斑，能辨出外轮廓，内部的细亮带和端头难分清。"
    return "ambiguous", "框内只辨得出局部轮廓，亮带的端头和连接处难以追踪，看不出完整的弯折路径。"
