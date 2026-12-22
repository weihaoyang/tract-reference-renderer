"""Compiled float64 collision kernels; no fast-math or geometry approximation.

The object implementation remains the reference and fallback. Compilation is
cached on disk and warmed by normal VocalTract initialization before readiness.
"""
import math
import os
import numpy as np
try:
    from numba import njit
    AVAILABLE = os.environ.get('VTL_COLLISION_ACCELERATION', 'numba') != 'python'
except ImportError:
    AVAILABLE = False
    def njit(**kwargs):
        return lambda f: f


@njit(cache=True)
def cut_triangles(vertices, triangles, triangle_ids, plane_ids, points, vectors):
    result = np.zeros((len(triangle_ids), 6), dtype=np.float64)
    valid = np.zeros(len(triangle_ids), dtype=np.bool_)
    epsilon = 1e-6
    for row in range(len(triangle_ids)):
        plane = plane_ids[row]
        px, py = points[plane, 0], points[plane, 1]
        vx, vy = vectors[plane, 0], vectors[plane, 1]
        triangle = triangles[triangle_ids[row]]
        cx = np.zeros(3, dtype=np.float64)
        cy = np.zeros(3, dtype=np.float64)
        count = 0
        for edge in range(3):
            p = vertices[triangle[edge]]
            q = vertices[triangle[(edge + 1) % 3]]
            dx, dy, dz = q[0]-p[0], q[1]-p[1], q[2]-p[2]
            ss = (p[0]-px)*vy - (p[1]-py)*vx
            se = (q[0]-px)*vy - (q[1]-py)*vx
            side0 = -1 if ss < -epsilon else (1 if ss > epsilon else 0)
            side1 = -1 if se < -epsilon else (1 if se > epsilon else 0)
            denominator = -dx*vy + dy*vx
            if not ((side0 >= 0 and side1 <= 0) or (side0 <= 0 and side1 >= 0)) or denominator == 0:
                continue
            rx, ry, rz = p[0]-px, p[1]-py, p[2]
            t = (-vx*ry + vy*rx)/denominator
            x = (vx*(dy*rz-dz*ry) + vy*(dz*rx-dx*rz))/denominator
            y = (-dx*ry + dy*rx)/denominator
            if t >= -epsilon and t < 1+epsilon and math.isfinite(x) and math.isfinite(y):
                cx[count], cy[count] = x, y
                count += 1
        if count < 2:
            continue
        left, right = 0, 1
        if count == 3:
            longest = math.sqrt((cx[0]-cx[1])**2 + (cy[0]-cy[1])**2)
            for a,b in ((1,2),(2,0)):
                distance = math.sqrt((cx[a]-cx[b])**2 + (cy[a]-cy[b])**2)
                if distance > longest:
                    left, right, longest = a, b, distance
        p0,p1,p2 = vertices[triangle[0]],vertices[triangle[1]],vertices[triangle[2]]
        e1,e2 = p1-p0,p2-p0
        nx = e1[1]*e2[2]-e1[2]*e2[1]
        ny = e1[2]*e2[0]-e1[0]*e2[2]
        nz = e1[0]*e2[1]-e1[1]*e2[0]
        result[row] = (cx[left],cy[left],cx[right],cy[right],nz,nx*vx+ny*vy)
        valid[row] = True
    return result, valid

COUNT=96
PROFILE_LENGTH=7.0
STEP=0.07291666666666667
MIN_VALUE=-3.0
MAX_VALUE=10.0
EXTREME=1000000.0
INVALID=1000000.0


@njit(cache=True)
def _insert_segment(x0,y0,x1,y1,surface_index,upper,upper_surface,lower,lower_surface,mode):
    if x0==x1:return
    x0 += PROFILE_LENGTH*.5
    x1 += PROFILE_LENGTH*.5
    if x0>x1:x0,x1,y0,y1=x1,x0,y1,y0
    vx,vy=x1-x0,y1-y0
    length=math.sqrt(vx*vx+vy*vy)
    if length>1e-9:vx,vy=vx/length,vy/length
    x0,y0=x0-vx*.01,y0-vy*.01
    x1,y1=x1+vx*.01,y1+vy*.01
    first,last=int(x0/STEP),int(x1/STEP)
    if first==last:return
    dy=(y1-y0)*STEP/(x1-x0)
    y=y0+(((first+1.)*STEP-x0)*dy/STEP)
    for sample in range(first+1,last+1):
        if 0<=sample<COUNT and MIN_VALUE<=y<=MAX_VALUE:
            if mode==0:
                if y<=upper[sample]:upper[sample],upper_surface[sample]=y,surface_index
            else:
                if y>=lower[sample]:lower[sample],lower_surface[sample]=y,surface_index
                if mode==2 and upper[sample]==EXTREME and y<=upper[sample]:upper[sample],upper_surface[sample]=y,surface_index
        y+=dy

@njit(cache=True)
def _insert_upper(x0,y0,x1,y1,surface_index,upper,upper_surface):
    _insert_segment(x0,y0,x1,y1,surface_index,upper,upper_surface,upper,upper_surface,0)

@njit(cache=True)
def _insert_lower(x0,y0,x1,y1,surface_index,lower,lower_surface):
    _insert_segment(x0,y0,x1,y1,surface_index,lower,lower_surface,lower,lower_surface,1)

@njit(cache=True)
def _insert_cover(x0,y0,x1,y1,surface_index,upper,upper_surface,lower,lower_surface):
    _insert_segment(x0,y0,x1,y1,surface_index,upper,upper_surface,lower,lower_surface,2)

@njit(cache=True)
def collision_profile(cuts,normal_x,normal_y):
    min_squared_normal_length=1e-7
    invalid=INVALID
    sample_count=COUNT
    half_sample_count=COUNT//2
    upper_profile=np.full(COUNT,EXTREME,dtype=np.float64)
    lower_profile=np.full(COUNT,-EXTREME,dtype=np.float64)
    upper_profile_surface=np.full(COUNT,-1,dtype=np.int64)
    lower_profile_surface=np.full(COUNT,-1,dtype=np.int64)
    upper_teeth_min_y = 1000000.0
    lower_teeth_max_y = -1000000.0
    upper_teeth_max_y = -1000000.0
    lower_teeth_min_y = 1000000.0
    upper_lip_min_y = 1000000.0
    lower_lip_max_y = -1000000.0

    for row in cuts:
        p0x,p0y,p1x,p1y,nx,ny,global_idx = row
        if global_idx == 0:
            upper_teeth_min_y = min(upper_teeth_min_y, p0y, p1y)
            upper_teeth_max_y = max(upper_teeth_max_y, p0y, p1y)
        elif global_idx == 1:
            lower_teeth_max_y = max(lower_teeth_max_y, p0y, p1y)
            lower_teeth_min_y = min(lower_teeth_min_y, p0y, p1y)
        elif global_idx == 4:
            upper_lip_min_y = min(upper_lip_min_y, p0y, p1y)
        elif global_idx == 5:
            lower_lip_max_y = max(lower_lip_max_y, p0y, p1y)

    both_teeth_cut = upper_teeth_max_y > lower_teeth_min_y
    both_lips_cut = (upper_lip_min_y != 1000000.0) and (lower_lip_max_y != -1000000.0)

    for row in cuts:
        p0x,p0y,p1x,p1y,nx,ny,global_idx = row
        if global_idx in (
            2,
            0,
            4,
            26,
        ):
            if ny < 0.0:
                _insert_upper(p0x,p0y,p1x,p1y, global_idx, upper_profile, upper_profile_surface)
            continue

        if global_idx == 3:
            if ny > 0.0:
                _insert_cover(
                    p0x,p0y,p1x,p1y,
                    global_idx,
                    upper_profile,
                    upper_profile_surface,
                    lower_profile,
                    lower_profile_surface,
                )
            continue

        if global_idx in (
            1,
            5,
            29,
        ):
            if ny > 0.0:
                _insert_lower(p0x,p0y,p1x,p1y, global_idx, lower_profile, lower_profile_surface)
            continue

        right_orientation = not (normal_x < 0.0 and normal_y < 0.0)
        if (nx * nx + ny * ny > min_squared_normal_length) and right_orientation:
            if ny <= 0.0:
                _insert_upper(p0x,p0y,p1x,p1y, global_idx, upper_profile, upper_profile_surface)
            else:
                _insert_lower(p0x,p0y,p1x,p1y, global_idx, lower_profile, lower_profile_surface)

    for sample_idx in range(half_sample_count):
        if upper_profile[sample_idx] == 1000000.0:
            upper_profile[sample_idx] = invalid
        if lower_profile[sample_idx] == -1000000.0:
            lower_profile[sample_idx] = invalid

    upper_limit = 1_000_000.0
    lower_limit = -1_000_000.0
    for sample_idx in range(half_sample_count - 1, -1, -1):
        if upper_profile[sample_idx] != invalid:
            if upper_profile_surface[sample_idx] == 0:
                upper_limit = min(upper_limit, upper_profile[sample_idx])
            if upper_profile[sample_idx] > upper_limit:
                upper_profile[sample_idx] = upper_limit

        if lower_profile[sample_idx] != invalid:
            if lower_profile_surface[sample_idx] == 1:
                lower_limit = max(lower_limit, lower_profile[sample_idx])
            if lower_profile[sample_idx] < lower_limit:
                lower_profile[sample_idx] = lower_limit

    last_value = invalid
    for sample_idx in range(half_sample_count):
        if upper_profile[sample_idx] == invalid:
            upper_profile[sample_idx] = last_value
        else:
            last_value = upper_profile[sample_idx]

    first_upper_valid = -1
    first_lower_valid = -1
    for sample_idx in range(half_sample_count):
        if first_lower_valid == -1 and lower_profile[sample_idx] != invalid:
            first_lower_valid = sample_idx
        if first_upper_valid == -1 and upper_profile[sample_idx] != invalid:
            first_upper_valid = sample_idx

    if first_lower_valid == -1:
        if first_upper_valid == -1:
            first_upper_valid = 0
        for sample_idx in range(first_upper_valid, half_sample_count):
            lower_profile[sample_idx] = -3.0
    else:
        sample_idx = half_sample_count - 1
        while sample_idx > 0 and lower_profile[sample_idx] == invalid:
            lower_profile[sample_idx] = -3.0
            sample_idx -= 1

    left = 0
    right = 0
    for sample_idx in range(half_sample_count):
        if lower_profile[sample_idx] == invalid:
            if sample_idx <= left or sample_idx >= right:
                left = sample_idx
                right = sample_idx
                while left > 0 and lower_profile[left] == invalid:
                    left -= 1
                while right < half_sample_count - 1 and lower_profile[right] == invalid:
                    right += 1

            if left < sample_idx < right:
                if lower_profile[left] != invalid and lower_profile[right] != invalid:
                    lower_profile[sample_idx] = lower_profile[left] + (
                        (sample_idx - left) * (lower_profile[right] - lower_profile[left]) / (right - left)
                    )
                elif lower_profile[left] != invalid:
                    lower_profile[sample_idx] = lower_profile[left]

    for sample_idx in range(half_sample_count):
        if lower_profile[sample_idx] != invalid and upper_profile[sample_idx] != invalid and lower_profile[sample_idx] > upper_profile[sample_idx]:
            lower_profile[sample_idx] = upper_profile[sample_idx]

    upper_left = 0
    while upper_left < half_sample_count - 1 and upper_profile[upper_left] == invalid:
        upper_left += 1

    lower_left = 0
    while lower_left < half_sample_count - 1 and lower_profile[lower_left] == invalid:
        lower_left += 1

    leftmost = half_sample_count - 1
    if upper_profile[upper_left] != invalid and upper_left < leftmost:
        leftmost = upper_left
    if lower_profile[lower_left] != invalid and lower_left < leftmost:
        leftmost = lower_left

    if upper_left < lower_left:
        for sample_idx in range(upper_left, lower_left):
            lower_profile[sample_idx] = upper_profile[sample_idx]
    else:
        for sample_idx in range(lower_left, upper_left):
            upper_profile[sample_idx] = lower_profile[sample_idx]

    if both_lips_cut and (not both_teeth_cut) and upper_profile[half_sample_count - 1] == lower_profile[half_sample_count - 1]:
        for sample_idx in range(half_sample_count):
            if upper_profile[sample_idx] != invalid and lower_profile[sample_idx] != invalid:
                merged_value = 0.5 * (upper_profile[sample_idx] + lower_profile[sample_idx])
                upper_profile[sample_idx] = merged_value
                lower_profile[sample_idx] = merged_value

    for sample_idx in range(half_sample_count + 1):
        mirror_idx = sample_count - 1 - sample_idx
        upper_profile[mirror_idx] = upper_profile[sample_idx]
        lower_profile[mirror_idx] = lower_profile[sample_idx]

    rightmost = sample_count - 1 - leftmost

    open_threshold = 0.1
    cutoff_threshold = 0.01

    sample_idx = half_sample_count - 1
    while sample_idx > 0 and upper_profile[sample_idx] - lower_profile[sample_idx] < open_threshold:
        sample_idx -= 1
    while sample_idx > 0 and upper_profile[sample_idx] - lower_profile[sample_idx] >= cutoff_threshold:
        sample_idx -= 1
    while sample_idx >= 0:
        upper_profile[sample_idx] = invalid
        lower_profile[sample_idx] = invalid
        sample_idx -= 1

    sample_idx = half_sample_count - 1
    while sample_idx < sample_count - 1 and upper_profile[sample_idx] - lower_profile[sample_idx] < open_threshold:
        sample_idx += 1
    while sample_idx < sample_count - 1 and upper_profile[sample_idx] - lower_profile[sample_idx] >= cutoff_threshold:
        sample_idx += 1
    while sample_idx <= sample_count - 1:
        upper_profile[sample_idx] = invalid
        lower_profile[sample_idx] = invalid
        sample_idx += 1

    leftmost = 0
    while leftmost < half_sample_count - 1 and (
        upper_profile[leftmost] == invalid or lower_profile[leftmost] == invalid
    ):
        leftmost += 1
    if upper_profile[leftmost] != invalid and lower_profile[leftmost] != invalid:
        merged_value = 0.5 * (upper_profile[leftmost] + lower_profile[leftmost])
        upper_profile[leftmost] = merged_value
        lower_profile[leftmost] = merged_value

    rightmost = sample_count - 1
    while rightmost > half_sample_count and (
        upper_profile[rightmost] == invalid or lower_profile[rightmost] == invalid
    ):
        rightmost -= 1
    if upper_profile[rightmost] != invalid and lower_profile[rightmost] != invalid:
        merged_value = 0.5 * (upper_profile[rightmost] + lower_profile[rightmost])
        upper_profile[rightmost] = merged_value
        lower_profile[rightmost] = merged_value

    articulator = 4
    has_tongue = False
    has_lower_lip = False
    has_lower_teeth = False

    check_range_cm = 0.5
    num_check_samples = int(check_range_cm / 0.07291666666666667)
    for check_idx in range(1, max(2, num_check_samples)):
        sample_idx = half_sample_count - check_idx
        if sample_idx < 0:
            break
        profile_surface = lower_profile_surface[sample_idx]

        if profile_surface == 16:
            has_tongue = True
        elif profile_surface in (5, 31):
            has_lower_lip = True
        elif profile_surface == 1:
            has_lower_teeth = True

    if has_lower_teeth:
        articulator = 2
    elif has_lower_lip:
        articulator = 3
    elif has_tongue:
        articulator = 1

    return upper_profile, lower_profile, articulator



@njit(cache=True)
def collision_tiles(vertices,triangles,standard_width,standard_height,max_x,max_y):
    left,bottom = np.min(vertices[:,0])-.1,np.min(vertices[:,1])-.1
    right,top = np.max(vertices[:,0])+.1,np.max(vertices[:,1])+.1
    nx=max(1,min(max_x,int((right-left)/standard_width)+1))
    ny=max(1,min(max_y,int((top-bottom)/standard_height)+1))
    width,height=(right-left)/nx,(top-bottom)/ny
    counts=np.zeros((nx,ny),dtype=np.int64)
    tiles=np.empty((nx,ny,len(triangles)),dtype=np.int64)
    for i in range(len(triangles)):
        a,b,c=vertices[triangles[i,0]],vertices[triangles[i,1]],vertices[triangles[i,2]]
        x0=max(0,min(nx-1,int((min(a[0],b[0],c[0])-.1-left)/width)))
        x1=max(0,min(nx-1,int((max(a[0],b[0],c[0])+.1-left)/width)))
        y0=max(0,min(ny-1,int((min(a[1],b[1],c[1])-.1-bottom)/height)))
        y1=max(0,min(ny-1,int((max(a[1],b[1],c[1])+.1-bottom)/height)))
        for x in range(x0,x1+1):
            for y in range(y0,y1+1):
                tiles[x,y,counts[x,y]]=i
                counts[x,y]+=1
    return tiles,counts,left,bottom,width,height


@njit(cache=True)
def _push_tile(entries,x,y,tiles,counts,max_entries):
    if x<0 or x>=counts.shape[0] or y<0 or y>=counts.shape[1]:return True
    n=counts[x,y]
    if len(entries)+n>max_entries:return False
    for i in range(n):entries.append(tiles[x,y,i])
    return True


@njit(cache=True)
def triangle_candidates(point_x,point_y,vector_x,vector_y,tiles,counts,left,bottom,width,height,triangle_count,max_entries):
    entries=[np.int64(x) for x in range(0)]
    nx,ny=counts.shape
    # Rather horizontal line
    if abs(vector_y) <= abs(vector_x) * height / width:
        if vector_x < 0.0:
            vector_x = -vector_x
            vector_y = -vector_y

        if abs(vector_x) < 1.0e-12:
            return list(range(min(triangle_count,max_entries)))

        y_value = point_y + (left - point_x) * vector_y / vector_x
        delta_y = vector_y * width / vector_x
        tile_y = int((y_value - bottom) / height)

        if vector_y > 0.0:
            next_border_y = bottom + float(tile_y + 1) * height
            for tile_x in range(nx):
                if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                    return entries
                if y_value + delta_y > next_border_y:
                    tile_y += 1
                    next_border_y += height
                    if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                        return entries
                y_value += delta_y
        else:
            next_border_y = bottom + float(tile_y) * height
            for tile_x in range(nx):
                if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                    return entries
                if y_value + delta_y < next_border_y:
                    tile_y -= 1
                    next_border_y -= height
                    if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                        return entries
                y_value += delta_y
    # Rather vertical line
    else:
        if vector_y < 0.0:
            vector_x = -vector_x
            vector_y = -vector_y

        if abs(vector_y) < 1.0e-12:
            return list(range(min(triangle_count,max_entries)))

        x_value = point_x + (bottom - point_y) * vector_x / vector_y
        delta_x = vector_x * height / vector_y
        tile_x = int((x_value - left) / width)

        if vector_x > 0.0:
            next_border_x = left + float(tile_x + 1) * width
            for tile_y in range(ny):
                if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                    return entries
                if x_value + delta_x > next_border_x:
                    tile_x += 1
                    next_border_x += width
                    if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                        return entries
                x_value += delta_x
        else:
            next_border_x = left + float(tile_x) * width
            for tile_y in range(ny):
                if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                    return entries
                if x_value + delta_x < next_border_x:
                    tile_x -= 1
                    next_border_x -= width
                    if not _push_tile(entries,tile_x,tile_y,tiles,counts,max_entries):
                        return entries
                x_value += delta_x

    return entries



@njit(cache=True)
def build_tongue_mesh(ribs,upper_profiles,lower_profiles,num_points):
    num_tongue_ribs=len(ribs)
    invalid=INVALID
    standard_half_width=1.75
    min_half_width=.75
    min_half_width_samples=int(min_half_width/STEP)
    half_profile=COUNT//2
    a2_left=np.zeros(num_tongue_ribs)
    a3_left=np.zeros(num_tongue_ribs)
    a2_right=np.zeros(num_tongue_ribs)
    a3_right=np.zeros(num_tongue_ribs)
    result=np.zeros((num_tongue_ribs,num_points,3))
    for rib_idx in range(1, num_tongue_ribs):
        upper_profile, lower_profile = upper_profiles[rib_idx], lower_profiles[rib_idx]
        upper_profiles[rib_idx] = upper_profile
        lower_profiles[rib_idx] = lower_profile

        left_x,left_y = -standard_half_width,ribs[rib_idx,4]
        a2_left[rib_idx] = 3.0 * left_y / max(left_x * left_x, 1.0e-9)
        a3_left[rib_idx] = -2.0 * left_y / max(left_x * left_x * left_x, 1.0e-9)
        ribs[rib_idx,6] = -min_half_width
        last_inside = False
        for sample_idx in range(0, half_profile - min_half_width_samples):
            x_value = -0.5 * PROFILE_LENGTH + float(sample_idx) * STEP
            is_inside = False
            if (
                upper_profile[sample_idx] != invalid
                and lower_profile[sample_idx] != invalid
                and x_value >= left_x
            ):
                y_value = a2_left[rib_idx] * x_value * x_value + a3_left[rib_idx] * x_value * x_value * x_value
                if lower_profile[sample_idx] <= y_value <= upper_profile[sample_idx]:
                    is_inside = True
            if (not last_inside) and is_inside:
                ribs[rib_idx,6] = x_value
            last_inside = is_inside

        right_x,right_y = standard_half_width,ribs[rib_idx,5]
        a2_right[rib_idx] = 3.0 * right_y / max(right_x * right_x, 1.0e-9)
        a3_right[rib_idx] = -2.0 * right_y / max(right_x * right_x * right_x, 1.0e-9)
        ribs[rib_idx,7] = min_half_width
        last_inside = False
        for sample_idx in range(COUNT - 1, half_profile + min_half_width_samples, -1):
            x_value = float(sample_idx) * STEP - 0.5 * PROFILE_LENGTH
            is_inside = False
            if (
                upper_profile[sample_idx] != invalid
                and lower_profile[sample_idx] != invalid
                and x_value <= right_x
            ):
                y_value = a2_right[rib_idx] * x_value * x_value + a3_right[rib_idx] * x_value * x_value * x_value
                if lower_profile[sample_idx] <= y_value <= upper_profile[sample_idx]:
                    is_inside = True
            if (not last_inside) and is_inside:
                ribs[rib_idx,7] = x_value
            last_inside = is_inside

        if ribs[rib_idx,7] < min_half_width:
            ribs[rib_idx,7] = min_half_width
        if ribs[rib_idx,6] > -min_half_width:
            ribs[rib_idx,6] = -min_half_width

    lowpass_coeff = 0.5
    for rib_idx in range(1, num_tongue_ribs):
        z_value = ribs[rib_idx - 1,7] + lowpass_coeff * (
            ribs[rib_idx,7] - ribs[rib_idx - 1,7]
        )
        if z_value <= ribs[rib_idx,7]:
            ribs[rib_idx,7] = z_value

        z_value = ribs[rib_idx - 1,6] + lowpass_coeff * (
            ribs[rib_idx,6] - ribs[rib_idx - 1,6]
        )
        if z_value >= ribs[rib_idx,6]:
            ribs[rib_idx,6] = z_value

    for rib_idx in range(num_tongue_ribs - 2, -1, -1):
        z_value = ribs[rib_idx + 1,7] + lowpass_coeff * (
            ribs[rib_idx,7] - ribs[rib_idx + 1,7]
        )
        if z_value <= ribs[rib_idx,7]:
            ribs[rib_idx,7] = z_value

        z_value = ribs[rib_idx + 1,6] + lowpass_coeff * (
            ribs[rib_idx,6] - ribs[rib_idx + 1,6]
        )
        if z_value >= ribs[rib_idx,6]:
            ribs[rib_idx,6] = z_value

    safety_margin_cm = 0.02
    for rib_idx in range(1, num_tongue_ribs):
        for point_idx in range(num_points):
            z_value = ribs[rib_idx,6] + (
                (ribs[rib_idx,7] - ribs[rib_idx,6])
                * float(point_idx)
                / float(num_points - 1)
            )
            if point_idx < num_points // 2:
                offset_t = a2_left[rib_idx] * z_value * z_value + a3_left[rib_idx] * z_value * z_value * z_value
            else:
                offset_t = a2_right[rib_idx] * z_value * z_value + a3_right[rib_idx] * z_value * z_value * z_value

            sample_index = int((z_value + 0.5 * PROFILE_LENGTH) / STEP)
            ratio = (
                z_value
                + 0.5 * PROFILE_LENGTH
                - float(sample_index) * STEP
            ) / STEP
            if sample_index < 0:
                sample_index = 0
                ratio = 0.0
            if sample_index > COUNT - 2:
                sample_index = COUNT - 2
                ratio = 1.0

            if (
                upper_profiles[rib_idx][sample_index] != invalid
                and upper_profiles[rib_idx][sample_index + 1] != invalid
            ):
                y_upper = upper_profiles[rib_idx][sample_index] + ratio * (
                    upper_profiles[rib_idx][sample_index + 1] - upper_profiles[rib_idx][sample_index]
                ) - safety_margin_cm
                if offset_t > y_upper:
                    offset_t = y_upper

            if rib_idx < num_tongue_ribs - 1:
                if (
                    lower_profiles[rib_idx][sample_index] != invalid
                    and lower_profiles[rib_idx][sample_index + 1] != invalid
                ):
                    y_lower = lower_profiles[rib_idx][sample_index] + ratio * (
                        lower_profiles[rib_idx][sample_index + 1] - lower_profiles[rib_idx][sample_index]
                    ) + safety_margin_cm
                    if offset_t < y_lower:
                        offset_t = y_lower

            result[rib_idx,point_idx,0]=ribs[rib_idx,0]+ribs[rib_idx,2]*offset_t
            result[rib_idx,point_idx,1]=ribs[rib_idx,1]+ribs[rib_idx,3]*offset_t
            result[rib_idx,point_idx,2]=z_value
    return result
