"""Rebuild the historical v4 L4 outer mask, without rerendering teachers.

Reconstructed from generate_layered_l456_teacher_preview_sdf.py and its
historical fixes: sigma=1 mm and the +0.155 mm half-voxel SDF offset.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


LAYER_NAMES = ['L0_left_ventricle', 'L1_right_ventricle', 'L2_left_atrium',
               'L3_right_atrium', 'L4_myocardium', 'L5_great_vessels',
               'L6_coronary_arteries']


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks', type=Path, default=root / 'data/ct/masks')
    parser.add_argument('--output', type=Path,
                        default=root / 'data/ct/masks/teacher_geometry_v4/L4_teacher_outer_iso.nii.gz')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    paths = [args.masks / 'layers' / (name + '.nii.gz') for name in LAYER_NAMES]
    paths.append(args.masks / 'total_free/heart.nii.gz')
    masks = [sitk.Cast(sitk.ReadImage(str(path)) > 0, sitk.sitkUInt8) for path in paths]
    source = masks[-1]
    for image in masks:
        if (image.GetSize(), image.GetSpacing(), image.GetOrigin(), image.GetDirection()) != (
                source.GetSize(), source.GetSpacing(), source.GetOrigin(), source.GetDirection()):
            raise ValueError('Source masks do not share the same physical grid')
    union = sitk.GetArrayFromImage(source) > 0
    for mask in masks[:-1]:
        union |= sitk.GetArrayViewFromImage(mask) > 0
    points = np.argwhere(union)
    margin = np.ceil(8.0 / np.asarray(source.GetSpacing()[::-1])).astype(int)
    start = np.maximum(points.min(0) - margin, 0)
    stop = np.minimum(points.max(0) + margin + 1, union.shape)

    def crop(image):
        return sitk.RegionOfInterest(image, [int(v) for v in (stop - start)[::-1]],
                                     [int(v) for v in start[::-1]])

    cropped = crop(source)
    extent = np.maximum(np.asarray(cropped.GetSize()) - 1, 1) * cropped.GetSpacing()
    size = np.maximum(np.rint(extent / 0.31).astype(int) + 1, 2)
    reference = sitk.Image([int(v) for v in size], sitk.sitkFloat32)
    reference.SetOrigin(cropped.GetOrigin())
    reference.SetDirection(cropped.GetDirection())
    reference.SetSpacing((0.31, 0.31, 0.31))

    def sdf(index):
        native = sitk.SignedMaurerDistanceMap(crop(masks[index]), insideIsPositive=True,
                                              squaredDistance=False, useImageSpacing=True)
        result = sitk.Resample(sitk.Cast(native, sitk.sitkFloat32), reference,
                               sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear,
                               -1000.0, sitk.sitkFloat32)
        return result + 0.31 * 0.5

    chamber = sdf(0)
    for index in (1, 2, 3):
        chamber = sitk.Maximum(chamber, sdf(index))
    print('Chamber distance fields rebuilt', flush=True)
    envelope = sitk.Maximum(sitk.Maximum(sdf(7), sdf(4)), chamber + 2.0)
    nonroot_vessels = sitk.Minimum(sdf(5), -chamber - 2.0)
    outer = sitk.SmoothingRecursiveGaussian(sitk.Minimum(envelope, -nonroot_vessels), 1.0)
    labels = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.Cast(outer > 0, sitk.sitkUInt8)),
                                   sortByObjectSize=True)
    result = sitk.Cast(labels == 1, sitk.sitkUInt8)
    voxels = int(np.count_nonzero(sitk.GetArrayViewFromImage(result)))
    if voxels == 0:
        raise ValueError('Rebuilt mask is empty')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(result, str(args.output), True)
    reread = sitk.ReadImage(str(args.output))
    if not np.array_equal(sitk.GetArrayFromImage(result), sitk.GetArrayFromImage(reread)):
        raise ValueError('NIfTI round-trip mismatch')
    report = {
        'output': str(args.output), 'source_masks': [str(path) for path in paths],
        'historical_output': 'output/analysis/layered_l456_teacher_preview_sdf/L4_teacher_outer_iso.nii.gz',
        'method': 'Historical v4 reconstruction, not recovery of the original file bytes',
        'meaning': 'Filled outer teacher silhouette including chamber interiors; not myocardium-only tissue',
        'roi_margin_mm': 8.0, 'chamber_wall_mm': 2.0, 'vessel_root_mm': 2.0,
        'sdf_half_voxel_offset_mm': 0.155, 'l4_sdf_sigma_mm': 1.0,
        'size_xyz': list(result.GetSize()), 'spacing_xyz_mm': list(result.GetSpacing()),
        'origin_xyz_mm': list(result.GetOrigin()), 'direction': list(result.GetDirection()),
        'voxel_count': voxels, 'filled_volume_ml': voxels * 0.31**3 / 1000,
        'values': [0, 1], 'connected_components': 1,
        'teacher_mesh_note': 'v4 subsequently recomputes SDF from this mask and smooths it at sigma=1 mm before mesh extraction.'
    }
    args.output.with_name('L4_teacher_outer_generation.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
