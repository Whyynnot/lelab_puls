#!/usr/bin/env python3
"""Restore this bundle's V4L2 controls. Default action is a read-only plan."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def run(device, *args):
    result = subprocess.run(
        ['v4l2-ctl', '--device', str(device), *args],
        text=True, capture_output=True, timeout=10,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def parse_controls(text):
    controls = {}
    for line in text.splitlines():
        match = re.match(r'\s*(\w+)\s+0x[\da-f]+\s+\(([^)]+)\)\s*:\s*(.*)', line)
        if not match:
            continue
        name, kind, detail = match.groups()
        numbers = {k: int(v) for k, v in re.findall(r'(min|max|step|value)=(-?\d+)', detail)}
        controls[name] = dict(numbers, kind=kind, inactive='inactive' in detail,
                              read_only='read-only' in detail)
    return controls


def set_control(device, name, value):
    run(device, f'--set-ctrl={name}={value}')


def validate_values(camera, actual):
    for name, value in camera['controls'].items():
        if name not in actual:
            raise ValueError(f'Unsupported control: {name}')
        entry = actual[name]
        if entry['read_only']:
            raise ValueError(f'Read-only control: {name}')
        if 'min' in entry and not entry['min'] <= value <= entry['max']:
            raise ValueError(f'{name}={value} outside device range')
        step = entry.get('step', 0)
        if step > 0 and (value - entry.get('min', 0)) % step:
            raise ValueError(f'{name}={value} incompatible with device step={step}')


def write_controls(device, controls):
    # Dependent cached values must be written while their automatic mode is off.
    try:
        set_control(device, 'auto_exposure', 1)
        set_control(device, 'white_balance_automatic', 0)
        for name, value in controls.items():
            if name not in ('auto_exposure', 'white_balance_automatic'):
                set_control(device, name, value)
    finally:
        failures = []
        for name in ('white_balance_automatic', 'auto_exposure'):
            try:
                set_control(device, name, controls[name])
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                failures.append(f'{name}: {exc}')
        if failures:
            raise RuntimeError('Automatic mode restoration failed: ' + '; '.join(failures))


def verify_controls(expected, actual):
    mismatches, automatic_values = {}, {}
    for name, value in expected.items():
        entry = actual.get(name, {})
        automatic = (name == 'exposure_time_absolute' and expected['auto_exposure'] != 1
                     or name == 'white_balance_temperature' and expected['white_balance_automatic'] == 1)
        if automatic:
            automatic_values[name] = entry.get('value')
        elif entry.get('value') != value:
            mismatches[name] = {'expected': value, 'actual': entry.get('value')}
    return mismatches, automatic_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('camera_config.json'))
    parser.add_argument('--head', type=Path, help='Override head node; matching camera card required')
    parser.add_argument('--wrist', type=Path, help='Override wrist node; matching camera card required')
    parser.add_argument('--apply', action='store_true', help='Write controls and verify; stop camera users first')
    parser.add_argument('--set-stream', action='store_true', help='Also set/verify MJPG resolution and FPS (requires --apply)')
    parser.add_argument('--report', type=Path, default=Path('camera_restore_report.json'))
    args = parser.parse_args()
    if args.set_stream and not args.apply:
        parser.error('--set-stream requires --apply')
    if not shutil.which('v4l2-ctl'):
        parser.error('v4l2-ctl not found; install v4l-utils in Linux/WSL')
    config = json.loads(args.config.read_text())
    report = {'started_at': datetime.now(timezone.utc).isoformat(),
              'mode': 'apply' if args.apply else 'plan', 'cameras': {}, 'success': False}
    plans = []
    try:
        # Preflight both cameras before changing either one.
        resolved = set()
        for role, camera in config['cameras'].items():
            device = getattr(args, role) or Path(camera['device'])
            if not device.exists():
                raise ValueError(f'{role}: {device} absent; check USB forwarding and --{role}')
            real = device.resolve()
            if real in resolved:
                raise ValueError('head and wrist must be different physical capture nodes')
            resolved.add(real)
            info = run(device, '--info')
            if camera['expected_card'].lower() not in info.lower():
                raise ValueError(f'{role}: camera identity differs; expected {camera["expected_card"]}')
            before = run(device, '--list-ctrls-menus')
            validate_values(camera, parse_controls(before))
            # Permissions are checked by the ioctl itself; do not infer from group names.
            entry = {'device': str(device), 'resolved': str(real), 'info': info,
                     'before_controls': before, 'before_stream': run(device, '--get-fmt-video', '--get-parm'),
                     'target_controls': camera['controls'], 'target_capture': camera['capture']}
            report['cameras'][role] = entry
            plans.append((role, device, camera, entry))
        if args.apply:
            args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
            for role, device, camera, entry in plans:
                if args.set_stream:
                    stream = camera['capture']
                    run(device, f'--set-fmt-video=width={stream["width"]},height={stream["height"]},pixelformat={stream["fourcc"]}')
                    run(device, f'--set-parm={stream["fps"]}')
                write_controls(device, camera['controls'])
                entry['after_controls'] = run(device, '--list-ctrls-menus')
                mismatch, automatic = verify_controls(camera['controls'], parse_controls(entry['after_controls']))
                entry['mismatches'], entry['automatic_values'] = mismatch, automatic
                entry['after_stream'] = run(device, '--get-fmt-video', '--get-parm')
                if args.set_stream:
                    stream = camera['capture']
                    output = entry['after_stream']
                    size = re.search(r'Width/Height\s*:\s*(\d+)/(\d+)', output)
                    fps = re.search(r'Frames per second:\s*([\d.]+)', output)
                    if (not size or tuple(map(int, size.groups())) != (stream['width'], stream['height'])
                            or not fps or abs(float(fps[1]) - stream['fps']) > .1
                            or f"'{stream['fourcc']}'" not in output):
                        raise RuntimeError(f'{role}: capture mode readback differs from target')
                if mismatch:
                    raise RuntimeError(f'{role}: control verification failed: {mismatch}')
        report['success'] = True
        print('Verified camera controls.' if args.apply else 'Read-only plan ready; add --apply to restore.')
        for role, device, *_ in plans:
            print(f'{role}: {device}')
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report['error'] = str(exc)
        print(f'ERROR: {exc}', file=sys.stderr)
        if args.apply:
            print('Some settings may already have changed. Inspect the report before retrying.', file=sys.stderr)
    finally:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        print(f'Report: {args.report}')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
