import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

import numpy as np
from PIL import Image


def load_records(path):
    records = []
    with open(path, 'r', encoding='utf-8') as source:
        for line in source:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def workload_key(record):
    return json.dumps(record['workload'], ensure_ascii=True, sort_keys=True, separators=(',', ':'))


def summarize(records):
    completed = [record for record in records if record.get('status') == 'complete']
    times = [record['total_seconds'] for record in completed]
    peaks = [record['peak_vram_mb'] for record in completed if 'peak_vram_mb' in record]
    ram = [record['peak_rss_mb'] for record in completed if 'peak_rss_mb' in record]
    return {
        'runs': len(completed),
        'median_seconds': statistics.median(times) if times else None,
        'median_peak_vram_mb': statistics.median(peaks) if peaks else None,
        'median_peak_rss_mb': statistics.median(ram) if ram else None,
    }


def launcher_blocks(records):
    """Contiguous records with one label were written by one launcher start."""
    blocks = []
    for record in records:
        if blocks and blocks[-1][0] == record.get('label'):
            blocks[-1][1].append(record)
        else:
            blocks.append((record.get('label'), [record]))
    return blocks


def split_cold_warm(records):
    """The first order after each launcher start is cold; later orders are warm."""
    cold, warm = [], []
    for _, block in launcher_blocks(records):
        for position, record in enumerate(block):
            (cold if position == 0 else warm).append(record)
    return cold, warm


def stage_medians(runs):
    """Median recorded seconds per stage over complete runs, e.g. sd_cpp_sample."""
    values = defaultdict(list)
    for run in runs:
        if run.get('status') != 'complete':
            continue
        for stage, seconds in (run.get('stages') or {}).items():
            if isinstance(seconds, (int, float)) and seconds >= 0:
                values[stage].append(float(seconds))
    return {stage: statistics.median(times) for stage, times in sorted(values.items())}


FAIRNESS_KEYS = ('model', 'refiner', 'steps', 'sampler', 'scheduler', 'cfg',
                 'resolution', 'images', 'vae', 'loras')


def fairness_warnings(labels_runs):
    """Compare fixed workload fields within each label and across the compared labels."""
    warnings = []
    for key in FAIRNESS_KEYS:
        across = {}
        mixed = []
        for label, runs in labels_runs.items():
            values = sorted({json.dumps(run.get('workload', {}).get(key), sort_keys=True)
                             for run in runs
                             if run.get('status') == 'complete' and run.get('workload')})
            if len(values) > 1:
                mixed.append(str(label))
            if values:
                across[label] = values
        if mixed:
            warnings.append(f'{", ".join(mixed)}: {key} varies within the label')
        distinct = {tuple(values) for values in across.values()}
        if len(across) > 1 and len(distinct) > 1:
            summary = ', '.join(f'{label}={"|".join(values)}' for label, values in sorted(across.items()))
            warnings.append(f'{key} differs across labels: {summary}')
    return warnings


def repeat_notes(runs):
    """Repeating one workload should reproduce identical images within the label."""
    notes = []
    groups = defaultdict(list)
    for run in runs:
        if run.get('status') == 'complete' and run.get('workload'):
            groups[workload_key(run)].append(run)
    for group in groups.values():
        if len(group) < 2:
            continue
        seeds = sorted({str(run['workload'].get('seed')) for run in group})
        digests = {tuple(image.get('sha256') for image in run.get('images', []))
                   for run in group}
        state = 'identical images' if len(digests) == 1 else 'IMAGES DIFFER'
        notes.append(f'seed {"|".join(seeds)}: {len(group)} orders, {state}')
    return sorted(notes)


def compare_images(reference_path, candidate_path):
    if not os.path.isfile(reference_path) or not os.path.isfile(candidate_path):
        return None
    try:
        with Image.open(reference_path) as reference, Image.open(candidate_path) as candidate:
            if reference.size != candidate.size:
                return None
            width, height = reference.size
            # Bound temporary arrays to about half a megapixel, even for wide panoramas.
            rows = max(1, (512 * 1024) // width)
            absolute_error = squared_error = 0
            for top in range(0, height, rows):
                box = (0, top, width, min(height, top + rows))
                delta = np.array(reference.crop(box).convert('RGB'), dtype=np.int32)
                delta -= np.asarray(candidate.crop(box).convert('RGB'))
                np.abs(delta, out=delta)
                absolute_error += int(delta.sum(dtype=np.int64))
                np.square(delta, out=delta)
                squared_error += int(delta.sum(dtype=np.int64))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        print(f'Skipping image comparison for {reference_path} and {candidate_path}: {exc}', file=sys.stderr)
        return None
    count = width * height * 3
    mse = squared_error / count
    return {
        'mae': absolute_error / count,
        'psnr': float('inf') if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse)),
    }


def compare(records, baseline_label, candidate_label):
    baseline = [record for record in records if record.get('label') == baseline_label]
    candidate = [record for record in records if record.get('label') == candidate_label]

    def pairs(runs):
        return {run['comparison_id']: run for run in runs
                if run.get('comparison_id') and run.get('status') == 'complete' and run.get('workload')}

    # A stopped second pass must not be matched with another run of the same seed.
    before_pairs, after_pairs = pairs(baseline), pairs(candidate)
    matched = {key for key in before_pairs.keys() & after_pairs.keys()
               if workload_key(before_pairs[key]) == workload_key(after_pairs[key])}
    baseline = [r for r in baseline if not r.get('comparison_id') or r['comparison_id'] in matched]
    candidate = [r for r in candidate if not r.get('comparison_id') or r['comparison_id'] in matched]
    baseline_summary = summarize(baseline)
    candidate_summary = summarize(candidate)

    def completed_by_workload(runs):
        groups = defaultdict(list)
        for run in runs:
            if run.get('status') == 'complete' and run.get('workload'):
                groups[workload_key(run)].append(run)
        return groups

    baseline_groups = completed_by_workload(baseline)
    candidate_groups = completed_by_workload(candidate)
    speedups = []
    image_scores = []
    for key in baseline_groups.keys() & candidate_groups.keys():
        references, candidates = baseline_groups[key], candidate_groups[key]
        before = statistics.median(run['total_seconds'] for run in references)
        after = statistics.median(run['total_seconds'] for run in candidates)
        if before > 0 and after > 0:
            speedups.append(before / after)

    for record in candidate:
        if record.get('status') != 'complete' or not record.get('workload'):
            continue
        references = ([before_pairs[record['comparison_id']]] if record.get('comparison_id')
                      else baseline_groups.get(workload_key(record)))
        if references:
            for reference_image, candidate_image in zip(references[-1].get('images', []), record.get('images', [])):
                score = compare_images(reference_image['path'], candidate_image['path'])
                if score is not None:
                    image_scores.append(score)

    speedup = statistics.median(speedups) if speedups else None
    return baseline_summary, candidate_summary, speedup, image_scores


def main():
    parser = argparse.ArgumentParser(description='Compare Fooocus performance benchmark runs.')
    parser.add_argument('log', help='JSONL file written by --performance-log.')
    parser.add_argument('--baseline', required=True, help='Baseline run label.')
    parser.add_argument('--candidate', required=True, help='Candidate run label.')
    args = parser.parse_args()

    records = load_records(args.log)
    labels = {
        args.baseline: [record for record in records if record.get('label') == args.baseline],
        args.candidate: [record for record in records if record.get('label') == args.candidate],
    }
    for label, runs in labels.items():
        if not runs:
            raise SystemExit(f'No records for label {label!r} in {args.log}.')

    baseline, candidate, speedup, image_scores = compare(
        records, args.baseline, args.candidate)
    print(f'Baseline:  {baseline}')
    print(f'Candidate: {candidate}')
    print(f'Speedup:   {speedup:.3f}x (median across matched workloads)' if speedup is not None
          else 'Speedup:   unavailable (no matched workloads with positive timings)')
    if image_scores:
        print(f'Image MAE: {statistics.median(score["mae"] for score in image_scores):.4f}')
        print(f'Image PSNR: {statistics.median(score["psnr"] for score in image_scores):.2f} dB')

    # Launcher starts write contiguous blocks: the first order loads the model,
    # later orders reuse it. Report both separately.
    warm_all = []
    for label, runs in labels.items():
        cold, warm = split_cold_warm(runs)
        warm_all.extend(warm)
        print(f'--- {label} ---')
        print(f'cold: {summarize(cold)}')
        warm_summary = summarize(warm)
        warm_summary['stage_medians'] = stage_medians(warm)
        print(f'warm: {warm_summary}')
        for note in repeat_notes(runs):
            print(f'repeat: {note}')
    _, _, warm_speedup, _ = compare(warm_all, args.baseline, args.candidate)
    print(f'Speedup warm: {warm_speedup:.3f}x' if warm_speedup is not None
          else 'Speedup warm: unavailable (no matched warm workloads)')
    for warning in fairness_warnings(labels):
        print(f'WARNING fairness: {warning}')


if __name__ == '__main__':
    main()
