"""Build a 5-channel training stack: R, G, B, wall mask, instance labels.

This is the layout the training code reads (``stack[0:3]`` image,
``stack[3]`` wall mask, ``stack[4]`` labels). Pure numpy/tifffile, no Qt.
"""

import numpy as np

MAX_EXACT_FLOAT_LABEL = 2**24  # float32 stores integers exactly up to here


def as_rgb_hwc(image):
    """Return the image as (H, W, 3). Greyscale is repeated into 3 channels."""
    img = np.asarray(image)
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=-1)
    if img.ndim == 3 and img.shape[-1] in (3, 4):
        return img[..., :3]
    if img.ndim == 3 and img.shape[0] in (3, 4):
        return np.moveaxis(img[:3], 0, -1)
    if img.ndim == 3 and img.shape[-1] == 1:
        return np.repeat(img, 3, axis=-1)
    raise ValueError(
        f'Image of shape {img.shape} is not a greyscale or RGB image.'
    )


def wall_mask(semantic, threshold=0.5):
    """Binary wall mask (uint8, 0/1) from a prediction, mask or labels array."""
    sem = np.squeeze(np.asarray(semantic))
    if sem.ndim != 2:
        raise ValueError(f'Semantic layer must be 2D, got shape {sem.shape}.')
    if sem.dtype.kind == 'f':
        return (sem > threshold).astype(np.uint8)
    return (sem > 0).astype(np.uint8)


def split_shared_label(labels, value):
    """Give each connected region of `labels == value` its own new id."""
    from skimage.measure import label as cc_label

    regions, n = cc_label(labels == value, connectivity=1, return_num=True)
    if n == 0:
        return labels
    out = labels.astype(np.int64)
    out[labels == value] = regions[labels == value] + int(labels.max())
    return out


def build_training_stack(
    image,
    semantic,
    labels,
    threshold=0.5,
    mask_labels=False,
    split_label=0,
    wall_label=0,
    remove_labels=(),
    thin_wall=False,
):
    """Stack image (3 ch), wall mask and labels into a (5, H, W) array.

    wall_label: take the wall mask from the labels themselves: every pixel
    with this label value is wall (1), and `semantic` is not used (it may be
    None). 0 = off, the wall comes from `semantic`.
    remove_labels: label values to delete from the labels channel (set to 0),
    for example the value that was only used to draw the walls. Applied after
    the wall mask is taken and before the other label steps.
    thin_wall: reduce the wall channel to a one-pixel skeleton. It is done
    last, so mask_labels still cuts out the full-thickness wall.

    split_label: a label value shared by many cells (for example 1 for
    'not curated yet'); every separate region of it gets its own id, so the
    training targets do not call distant cells the same cell. 0 = off.
    mask_labels: use the wall mask to cut the walls out of the labels, so wall
    pixels become 0 (cells keep their ids, background keeps its label).
    """
    rgb = as_rgb_hwc(image)
    lab = np.squeeze(np.asarray(labels))
    if lab.ndim != 2:
        raise ValueError(f'Labels layer must be 2D, got shape {lab.shape}.')
    if lab.min() < 0:
        raise ValueError('Labels contain negative values.')
    if wall_label:
        wall = (lab == wall_label).astype(np.uint8)
        if not wall.any():
            raise ValueError(
                f'No pixel has label {wall_label}, so there is no wall.'
            )
    else:
        if semantic is None:
            raise ValueError('Pick a semantic (wall) layer.')
        wall = wall_mask(semantic, threshold)
    remove = [int(v) for v in remove_labels or () if int(v) != 0]
    if remove:
        lab = np.where(np.isin(lab, remove), 0, lab)
    shapes = {rgb.shape[:2], wall.shape, lab.shape}
    if len(shapes) != 1:
        raise ValueError(
            'Image, semantic and labels must have the same size, got '
            f'{rgb.shape[:2]}, {wall.shape} and {lab.shape}. Crop them together.'
        )
    if mask_labels:
        lab = np.where(wall > 0, 0, lab)
    if split_label:
        lab = split_shared_label(lab, split_label)
    if thin_wall and wall.any():
        from skimage.morphology import skeletonize

        wall = skeletonize(wall > 0).astype(np.uint8)
    top = int(lab.max())
    if rgb.dtype.kind == 'f':
        if top >= MAX_EXACT_FLOAT_LABEL:
            raise ValueError('Too many labels to store next to a float image.')
        dtype = np.float32
    else:
        dtype = np.result_type(rgb.dtype, np.min_scalar_type(top), np.uint8)
    stack = np.empty((5, *wall.shape), dtype=dtype)
    stack[0:3] = np.moveaxis(rgb, -1, 0)
    stack[3] = wall
    stack[4] = lab
    return stack


def save_training_stack(path, stack):
    """Write the stack uncompressed, so training can memory-map it."""
    import tifffile

    tifffile.imwrite(path, stack, photometric='minisblack')
