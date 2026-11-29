"""
Functions that build the masks BAM-Net needs, starting from a human-parsing map.

All masks are numpy arrays of shape (H, W) with values 0 or 1.
All pixel sizes (margins, kernels) are given at the full VITON-HD size 1024 x 768.

PLACEHOLDER NOTE
    For now everything is built from VITON-HD's own "image-parse-v3" maps.
    Later we swap in the official files:
        M0     -> data/derived/<split>/automasker_M0/   (CatVTON AutoMasker, from Person 2)
        P, M*  -> built from SCHP + DensePose            (Person 3)
    Only the loading code changes; the formulas below stay the same.
"""

import cv2
import numpy as np


# ---------------------------------------------------------------
# Label ids in VITON-HD image-parse-v3 (same ids as the LIP dataset)
# ---------------------------------------------------------------
BACKGROUND = 0
HAT = 1
HAIR = 2
GLOVE = 3
SUNGLASSES = 4
UPPER_CLOTHES = 5
DRESS = 6
COAT = 7
SOCKS = 8
PANTS = 9
NECK = 10          # in VITON-HD, label 10 is the neck
SCARF = 11
SKIRT = 12
FACE = 13
LEFT_ARM = 14
RIGHT_ARM = 15
LEFT_LEG = 16
RIGHT_LEG = 17
LEFT_SHOE = 18
RIGHT_SHOE = 19

# Groups of labels
CURRENT_GARMENT_LABELS = [UPPER_CLOTHES, DRESS, COAT]           # C_src
UPPER_BODY_LABELS = [UPPER_CLOTHES, DRESS, COAT, NECK,
                     LEFT_ARM, RIGHT_ARM]                         # B_upper
PROTECTED_LABELS = [HAT, HAIR, SUNGLASSES, FACE,
                    PANTS, SKIRT, LEFT_LEG, RIGHT_LEG,
                    LEFT_SHOE, RIGHT_SHOE, SOCKS]                 # P (hands are added separately, see make_hand_mask)


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def labels_to_mask(parse_map, label_list):
    """Return a 0/1 mask that is 1 wherever parse_map has one of the labels."""
    mask = np.isin(parse_map, label_list)
    return mask.astype(np.uint8)


def dilate(mask, radius):
    """Grow a 0/1 mask outward by `radius` pixels (round kernel)."""
    if radius <= 0:
        return mask.copy()
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask, kernel)


def erode(mask, radius):
    """Shrink a 0/1 mask inward by `radius` pixels (round kernel)."""
    if radius <= 0:
        return mask.copy()
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.erode(mask, kernel)


# ---------------------------------------------------------------
# The masks
# ---------------------------------------------------------------
def make_hand_mask(hands, parse_map, min_confidence=0.2, grow=15):
    """
    Mask of the hands, built from OpenPose hand keypoints.

    hands: list of arrays, one per hand, each of shape (21, 3) = (x, y, confidence)

    For each hand:
      1. keep the keypoints the pose model is confident about
      2. draw the smallest shape that encloses them (convex hull)
      3. grow it by `grow` pixels so it covers the whole hand, not just the joints
      4. keep only pixels labelled as arm, because in image-parse-v3 the hands are
         part of the arm label. This stops the hand mask spilling onto clothes.

    PLACEHOLDER: later, hands come directly from DensePose (Person 3).
    """
    height, width = parse_map.shape
    hand_mask = np.zeros((height, width), dtype=np.uint8)

    for hand in hands:
        confident_points = hand[hand[:, 2] > min_confidence]
        if len(confident_points) < 3:
            continue                                  # hand not detected well, skip it

        points = confident_points[:, :2].astype(np.int32)
        hull = cv2.convexHull(points)
        cv2.fillConvexPoly(hand_mask, hull, 1)

    hand_mask = dilate(hand_mask, grow)

    arms = labels_to_mask(parse_map, [LEFT_ARM, RIGHT_ARM])
    hand_mask = hand_mask * arms
    return hand_mask


def make_protected_mask(parse_map, hand_mask=None):
    """
    P = regions the try-on must NOT change: face, hair, lower body, hands.

    hand_mask is optional: pass the output of make_hand_mask() to also protect hands.
    """
    protected = labels_to_mask(parse_map, PROTECTED_LABELS)
    if hand_mask is not None:
        protected = np.maximum(protected, hand_mask)  # union
    return protected


def make_initial_mask_placeholder(parse_map, protected_mask, radius=30):
    """
    M0 placeholder = a big, coarse editable region, similar to CatVTON's AutoMasker:
    the current garment + arms + neck, grown by `radius` pixels,
    with face/hair/lower body cut out.

    Later this is replaced by the real AutoMasker mask loaded from disk.
    """
    upper_body = labels_to_mask(parse_map, UPPER_BODY_LABELS)
    m0 = dilate(upper_body, radius)
    m0 = m0 * (1 - protected_mask)
    return m0


def garment_aspect_ratio(cloth_mask):
    """
    Width / length of the garment, measured from its bounding box.
    Wide garments (e.g. loose tops) get a bigger ratio than narrow ones.
    """
    rows, cols = np.nonzero(cloth_mask)
    if len(rows) == 0:
        return 0.0
    width = cols.max() - cols.min() + 1
    length = rows.max() - rows.min() + 1
    return width / length


def garment_margin(aspect, aspect_low, aspect_high, margin_min=5, margin_max=25):
    """
    Map the garment aspect ratio to a dilation margin d(g) in pixels.
        aspect <= aspect_low   ->  margin_min  (narrow garment, tight mask)
        aspect >= aspect_high  ->  margin_max  (wide garment, more room)
    aspect_low / aspect_high come from the TRAINING garments only
    (see scripts/garment_aspect_stats.py).
    """
    z = (aspect - aspect_low) / (aspect_high - aspect_low)
    z = min(max(z, 0.0), 1.0)                 # clip to [0, 1]
    margin = margin_min + z * (margin_max - margin_min)
    return int(round(margin))


# ---------------------------------------------------------------
# Sleeve-aware arms
#
# Idea: visible arm skin should only be editable where the NEW garment
# has sleeves. Example: person in a T-shirt, new garment is also a T-shirt
# -> the bare forearms should stay untouched.
#
# We describe sleeve length as a "sleeve fraction" along the arm:
#     0.0  = sleeveless
#     0.25 = short sleeve (half of upper arm)
#     0.5  = down to the elbow
#     0.75 = three-quarter (half of forearm)
#     1.0  = long sleeve (down to the wrist)
# ---------------------------------------------------------------

# OpenPose BODY_25 keypoint ids for each arm: (shoulder, elbow, wrist)
ARMS = [(2, 3, 4),     # right arm
        (5, 6, 7)]     # left arm

SLEEVE_STEPS = [0.25, 0.5, 0.75, 1.0]


def point_along_arm(shoulder, elbow, wrist, fraction):
    """
    Point at `fraction` of the way from shoulder to wrist.
    0.0 = shoulder, 0.5 = elbow, 1.0 = wrist.
    """
    if fraction <= 0.5:
        t = fraction / 0.5                      # 0..1 along the upper arm
        return shoulder + t * (elbow - shoulder)
    else:
        t = (fraction - 0.5) / 0.5              # 0..1 along the forearm
        return elbow + t * (wrist - elbow)


def arm_is_detected(pose, arm, min_confidence=0.2):
    """True if shoulder, elbow and wrist of this arm all have good confidence."""
    for keypoint_id in arm:
        if pose[keypoint_id, 2] < min_confidence:
            return False
    return True


def is_clothes_at(parse_map, point, patch_radius=4):
    """True if most pixels in a small square around `point` are clothes."""
    height, width = parse_map.shape
    x = int(round(point[0]))
    y = int(round(point[1]))
    if x < 0 or y < 0 or x >= width or y >= height:
        return False

    patch = parse_map[max(0, y - patch_radius): y + patch_radius + 1,
                      max(0, x - patch_radius): x + patch_radius + 1]
    clothes_fraction = np.isin(patch, CURRENT_GARMENT_LABELS).mean()
    return clothes_fraction > 0.5


def measure_sleeve_fraction(parse_map, pose):
    """
    How far down the arm does the garment go? Measured on a photo of someone
    WEARING the garment. In VITON-HD every garment has such a photo (same id).

    Returns a value from SLEEVE_STEPS (or 0.0), or None if no arm was detected.
    """
    best = None
    for arm in ARMS:
        if not arm_is_detected(pose, arm):
            continue

        shoulder = pose[arm[0], :2]
        elbow = pose[arm[1], :2]
        wrist = pose[arm[2], :2]

        # Walk down the arm from the shoulder. The sleeve ends at the FIRST point
        # that is not clothes. (We must stop there: a hand resting on the shirt
        # would otherwise make a T-shirt look like a long sleeve.)
        sleeve = 0.0
        for fraction in SLEEVE_STEPS:
            point = point_along_arm(shoulder, elbow, wrist, fraction)
            if is_clothes_at(parse_map, point):
                sleeve = fraction                # clothes reach at least this far
            else:
                break                            # sleeve ended

        # Use the LONGER of the two arms. Checked on real data (2026-11-20):
        # when the arms disagree (~10% of garments), the longer arm is right for
        # long sleeves and the shorter is right for tanks/T-shirts, about 50/50.
        # Over-estimating is the SAFE mistake (it just falls back toward the
        # report's whole-arm rule); under-estimating would stop CatVTON from
        # drawing sleeves the garment really has.
        if best is None or sleeve > best:
            best = sleeve

    return best


def arm_pixels_on_side(arms, pose, arm, min_confidence=0.2):
    """
    Arm pixels on the same side of the body as this arm's shoulder.
    Used when an arm is not fully detected, so we can still make just THAT arm
    fully editable (instead of both arms).
    If the neck or shoulder is missing too, return all arm pixels (safest choice).
    """
    neck = pose[1]
    shoulder = pose[arm[0]]
    if neck[2] < min_confidence or shoulder[2] < min_confidence:
        return arms

    width = arms.shape[1]
    columns = np.arange(width)
    if shoulder[0] < neck[0]:
        this_side = columns < neck[0]            # shoulder is left of the neck in the image
    else:
        this_side = columns >= neck[0]
    return arms * this_side[np.newaxis, :].astype(np.uint8)


def make_editable_arms(parse_map, pose, sleeve_fraction, arm_radius=40):
    """
    Arm pixels that the NEW garment needs (its sleeves).

    For each arm we draw a thick line from the shoulder down to where the new
    sleeve ends, and keep only the arm pixels under that line.

    Safe fallbacks (fall back to the report's original rule = whole arm editable):
      - sleeve_fraction is None (sleeve length unknown) -> both arms
      - one arm of the person is not detected            -> only that arm
    """
    arms = labels_to_mask(parse_map, [LEFT_ARM, RIGHT_ARM])

    if sleeve_fraction is None:
        return arms

    path = np.zeros_like(arms)
    fallback = np.zeros_like(arms)
    for arm in ARMS:
        if not arm_is_detected(pose, arm):
            # can't trust the pose of this arm -> make this whole arm editable
            fallback = np.maximum(fallback, arm_pixels_on_side(arms, pose, arm))
            continue

        if sleeve_fraction <= 0:
            continue                             # sleeveless: no arm needed

        shoulder = pose[arm[0], :2]
        elbow = pose[arm[1], :2]
        wrist = pose[arm[2], :2]

        # Points along the arm from the shoulder to the end of the sleeve
        points = [shoulder]
        if sleeve_fraction > 0.5:
            points.append(elbow)
        points.append(point_along_arm(shoulder, elbow, wrist, sleeve_fraction))

        for start, end in zip(points[:-1], points[1:]):
            start_xy = (int(start[0]), int(start[1]))
            end_xy = (int(end[0]), int(end[1]))
            cv2.line(path, start_xy, end_xy, 1, thickness=2 * arm_radius)

    editable = path * arms
    editable = np.maximum(editable, fallback)
    return editable


def make_target_mask(parse_map, initial_mask, protected_mask, margin, editable_arms=None):
    """
    BAM-Net training target (Eq. 3 in the report):

        M* = ( C_src  ∪  dilate(B_upper, margin) )  ∩  M0  ∩  (1 - P)

    C_src   = garment the person is wearing now (must be editable so it can be replaced)
    B_upper = current garment + neck + arms, grown by the garment-dependent margin

    editable_arms (optional): output of make_editable_arms(). If given, only those
    arm pixels go into B_upper (sleeve-aware version). If None, all arm pixels are
    used (the report's original version).
    """
    current_garment = labels_to_mask(parse_map, CURRENT_GARMENT_LABELS)

    if editable_arms is None:
        upper_body = labels_to_mask(parse_map, UPPER_BODY_LABELS)
    else:
        torso = labels_to_mask(parse_map, CURRENT_GARMENT_LABELS + [NECK])
        upper_body = np.maximum(torso, editable_arms)

    grown_upper_body = dilate(upper_body, margin)

    target = np.maximum(current_garment, grown_upper_body)   # union
    target = target * initial_mask                            # keep inside M0
    target = target * (1 - protected_mask)                    # remove protected parts
    return target


def make_boundary_weight(target_mask, parse_map, band_radius=10):
    """
    Weight map for the boundary loss: 1 in a thin band around the edge of M*
    near the arms/torso, 0 elsewhere.
    """
    # Band around the edge of the target mask
    edge_band = dilate(target_mask, band_radius) - erode(target_mask, band_radius)

    # Keep only the part of the band that is close to the arms / torso
    upper_body = labels_to_mask(parse_map, UPPER_BODY_LABELS)
    near_upper_body = dilate(upper_body, band_radius * 2)

    weight = edge_band * near_upper_body
    return weight
