"""Trace locally bright ridges and rank image-space return shapes."""

import math

import numpy as np
from numba import njit
from scipy import ndimage as ndi


@njit(nogil=True)
def supports_inward_return(facts, length):
    turn, coherence, chord, contrast, response, saturated, edge = facts[:7]
    parent, reverse, radius_ratio, radius_difference = facts[10:14]
    return (turn >= math.radians(205) and facts[9] >= math.radians(220)
            and coherence >= .8 and chord <= .65 and contrast >= 12 and response >= 4.5
            and saturated < .5 and edge <= .8 and parent >= .65
            and reverse < math.radians(130) and radius_ratio <= .68
            and radius_difference*2 >= 3 and length >= 55)


@njit(nogil=True)
def walk(ridge, tangent, x, y, angle, threshold):
    points = np.empty((43, 2), np.float32)
    points[0] = (x, y)
    count = 1
    h, w = ridge.shape
    for i in range(1, len(points)):
        best = threshold - 0.01
        best_x, best_y, best_angle = x, y, angle
        for offset in (0., -.36, .36, -.68, .68, -1., 1.):
            trial = angle + offset
            xx, yy = x + 1.48 * math.cos(trial), y + 1.48 * math.sin(trial)
            xi, yi = int(xx + .5), int(yy + .5)
            if not (1 <= xi < w - 1 and 1 <= yi < h - 1):
                continue
            intensity = ridge[yi, xi]
            if intensity < threshold:
                continue
            alignment = abs(math.cos(tangent[yi, xi] - trial))
            if alignment < .37:
                continue
            value = intensity * (.67 + .33 * alignment) * (1 - .15 * abs(offset))
            if value > best:
                best, best_x, best_y, best_angle = value, xx, yy, trial
        if best_x == x and best_y == y:
            break
        for j in range(i-7):
            if (points[j, 0]-best_x)**2 + (points[j, 1]-best_y)**2 < 4.5:
                return points[:count]
        x, y = best_x, best_y
        direction = tangent[int(y+.5), int(x+.5)]
        bend = (direction - best_angle + math.pi/2) % math.pi - math.pi/2
        angle = best_angle + .34 * bend
        points[i] = (x, y)
        count += 1
    return points[:count]


@njit(nogil=True)
def inspect_paths(image, ridge, tangent, seeds, threshold, max_steps=34):
    h, w = image.shape
    best_score = -1.
    best_path = np.empty((0, 2), np.float32)
    best_facts = np.zeros(14)
    vortex_score = -1.
    vortex_path = np.empty((0, 2), np.float32)
    vortex_facts = np.zeros(14)
    evaluated, supported = 0, 0
    for seed in seeds:
        y, x = seed
        angle = tangent[y, x]
        a = walk(ridge, tangent, x, y, angle, threshold)
        b = walk(ridge, tangent, x, y, angle+math.pi, threshold)
        path = np.concatenate((b[:0:-1], a))
        if len(path) < 9:
            continue
        # A broad direction estimate limits changes from single-pixel sampling.
        angles = np.empty(len(path)-4)
        for j in range(len(angles)):
            angles[j] = math.atan2(path[j+4,1]-path[j,1], path[j+4,0]-path[j,0])
        for start in range(0, len(path)-8, 3):
            for steps in (8, 12, 16, 22, 28, 34, 44, 56, 68):
                if steps > max_steps:
                    break
                end = start+steps
                if end >= len(path):
                    break
                evaluated += 1
                net, absolute, strength, mean, saturated = 0., 0., 0., 0., 0
                for j in range(start, end-4):
                    ang = (angles[j+1]-angles[j]+math.pi) % (2*math.pi) - math.pi
                    net += ang
                    absolute += abs(ang)
                ax, ay = path[start]
                bx, by = path[end]
                chord = math.hypot(bx-ax, by-ay) / (1.48 * steps)
                coherence = abs(net)/max(absolute, .001)
                winding = abs(net)
                # Image-space inner point. It is used only if the ridge is actually curved.
                mx, my = path[(start+end)//2]
                ix, iy = (.57*(ax+bx)/2 + .43*mx), (.57*(ay+by)/2 + .43*my)
                cx, cy = int(ix+.5), int(iy+.5)
                dark = 0.
                for yy in range(cy-1,cy+2):
                    for xx in range(cx-1,cx+2):
                        dark += image[yy,xx]/9.
                around = 0.
                last_angle = math.atan2(ay-iy, ax-ix)
                for j in range(start, end+1):
                    px, py = path[j]
                    yi, xi = int(py+.5), int(px+.5)
                    value = image[yi,xi]
                    mean += value
                    strength += ridge[yi,xi]
                    if value >= 247.:
                        saturated += 1
                    sample_angle = math.atan2(py-iy, px-ix)
                    around += (sample_angle-last_angle+math.pi) % (2*math.pi)-math.pi
                    last_angle = sample_angle
                count = steps+1
                contrast = mean/count-dark
                thickness_weight = min(1., (steps/17.)**.36)
                rdist = math.hypot(mx-(w-1)/2, my-(h-1)/2)/(min(h,w)/2)
                light = min(1.36, (strength/count / max(2., 2.3*threshold))**.31)
                sat_fraction = saturated/count
                quality = (.22 + min(winding, 4.75)**1.33 * (.32 + .68*coherence))
                quality *= (.87 + .12 * min(1.0, max(0., contrast)/19.))
                quality *= thickness_weight * (.83 + .24 * (1-chord)) * light
                quality *= (1-.48 * sat_fraction) / (1+3.05*(max(0., (rdist-.61)/.37)**1.45))
                quality *= .7 + .3*min(1., max(0., contrast)/16.)
                quality *= .66 + .34*min(1., (len(path)-1)/35.)
                quality *= .75 + .25*min(1., abs(around)/max(1., winding*.8))
                if quality > min(best_score,vortex_score):
                    parent_net, parent_absolute = 0., 0.
                    for j in range(max(0,start-10),min(len(angles)-1,end+6)):
                        delta = (angles[j+1]-angles[j]+math.pi) % (2*math.pi)-math.pi
                        parent_net += delta
                        parent_absolute += abs(delta)
                    # Compare the two ends with the same inner sampling point.
                    ra = math.hypot(ax-ix, ay-iy)
                    rb = math.hypot(bx-ix, by-iy)
                    inner_ratio = min(ra,rb)/max(ra,rb,.1)
                    radius_difference = abs(ra-rb)
                    facts = np.array((winding, coherence, chord, contrast, strength/count,
                                      sat_fraction, rdist, ix, iy, abs(around),
                                      abs(parent_net)/max(parent_absolute,.001),
                                      parent_absolute-abs(parent_net),inner_ratio,radius_difference))
                    if supports_inward_return(facts,2.96*steps):
                        supported += 1
                        if quality > vortex_score:
                            vortex_score = quality
                            vortex_path = path[start:end+1].copy()
                            vortex_facts = facts
                    if quality > best_score:
                        best_score = quality
                        best_path = path[start:end+1].copy()
                        best_facts = facts
    if vortex_score >= 0:
        return vortex_score, vortex_path, vortex_facts, evaluated, supported
    return best_score, best_path, best_facts, evaluated, supported


def field(image, aperture):
    ridge = np.zeros(image.shape, np.float32)
    tangent = np.zeros_like(ridge)
    outer = ndi.gaussian_filter(image, 7)
    for sigma in (1.05, 1.8, 3.1):
        xx = ndi.gaussian_filter(image, sigma, order=(0, 2)) * sigma**2
        yy = ndi.gaussian_filter(image, sigma, order=(2, 0)) * sigma**2
        xy = ndi.gaussian_filter(image, sigma, order=(1, 1)) * sigma**2
        difference = np.hypot(xx-yy, 2*xy)
        strong = np.maximum(0., (difference-xx-yy)/2)
        weak = np.abs((difference+xx+yy)/2)
        strength = strong * (.37 + .63 * np.clip(1-weak/np.maximum(strong, .01), 0, 1))
        positive = ndi.gaussian_filter(image, sigma)-outer
        strength *= .55 + .45*np.clip(positive/14, 0, 1)
        use = (strength > ridge) & aperture
        ridge[use] = strength[use]
        tangent[use] = .5*np.arctan2(2*xy[use], xx[use]-yy[use])
    return ridge, tangent


def find_candidate(image):
    h, w = image.shape
    down = image.reshape(h//2, 2, w//2, 2).mean(axis=(1,3),dtype=np.float32)
    y, x = np.ogrid[:h//2, :w//2]
    disk = ((y-(h//2-1)/2)**2 + (x-(w//2-1)/2)**2) < (min(h,w)*.242)**2
    illuminated = ndi.binary_fill_holes(ndi.binary_closing(down > 2, iterations=2))
    aperture = ndi.distance_transform_edt(disk & illuminated) >= 3.5
    if aperture.sum() < 20:
        aperture = disk
    ridge, tangent = field(down, aperture)
    strongest = float(np.quantile(ridge[aperture], .97))
    floor = max(.55, strongest*.18)
    seeds = []
    for y0 in range(0, ridge.shape[0], 9):
        for x0 in range(0, ridge.shape[1], 9):
            tile = ridge[y0:y0+9, x0:x0+9]
            yy,xx = np.unravel_index(tile.argmax(), tile.shape)
            if tile[yy,xx] >= max(.76, strongest*.33):
                seeds.append((tile[yy,xx], y0+yy, x0+xx))
    seeds.sort(reverse=True)
    positions = np.array([(y,x) for _,y,x in seeds[:165]], dtype=np.int64).reshape((-1, 2))
    score, path, raw, evaluated, supported = inspect_paths(down, ridge, tangent, positions, floor)
    if not len(path):
        y0,x0 = np.unravel_index(ridge.argmax(), ridge.shape)
        if ridge[y0,x0] == 0:
            x0,y0 = w//4,h//4
        center = [int(2*x0),int(2*y0)]
        box = [max(0,center[0]-22), max(0,center[1]-22), min(w,center[0]+22), min(h,center[1]+22)]
        return dict(box=box, trace=[], center=center, features=None)
    (turn, consistency, chord, contrast, strength, saturation, edge, cx, cy, around,
     parent_consistency, reverse, radius_ratio, radius_difference) = raw
    xy = path*2 + .5
    pad = 11 + round(2.5 * min(strength/12, 1.))
    left, top = np.floor(xy.min(axis=0)).astype(int)-pad
    right, bottom = np.ceil(xy.max(axis=0)).astype(int)+pad+1
    bbox = [int(max(0,left)),int(max(0,top)),int(min(w,right)),int(min(h,bottom))]
    trace = np.rint(xy).astype(int).tolist()
    center = [int(round(cx*2+.5)), int(round(cy*2+.5))]
    eigenvalues = np.linalg.eigvalsh(np.cov(xy.T))
    elongation = np.sqrt(eigenvalues[-1]/max(eigenvalues[0],1.))
    return dict(box=bbox, trace=trace, center=center, features=dict(
        turn_deg=round(math.degrees(turn)), around_inner_deg=round(math.degrees(around)),
        same_turn_fraction=round(float(consistency),2),
        chord_ratio=round(float(chord),2), inner_gray_difference=round(float(contrast),1),
        length_px=round(2.96*(len(xy)-1)), ridge_response=round(float(strength),2),
        saturated_fraction=round(float(saturation),2), radial_fraction=round(float(edge),2),
        parent_same_turn_fraction=round(float(parent_consistency),2),
        reverse_turn_deg=round(math.degrees(reverse)),
        endpoint_radius_ratio=round(float(radius_ratio),2),
        endpoint_radius_difference_px=round(float(2*radius_difference),1),
        elongation_ratio=round(float(elongation),2),
        supports_inward_return=bool(supported > 0),
        evaluated_windows=int(evaluated),
        matched_return_windows=int(supported),
        rank_score=round(float(score),3)))
