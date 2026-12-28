"""Errors inside a training run must be visible (Logbook #393, #394, #402, #405).

Every case is a short real run of train_baby in its own process with one part made to fail on
purpose. The runs work in a temporary copy of creatures/bittle, so no brain.pt, run folder or
log of this repository is touched.

    py -3.11 tests/test_train_baby_errors.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 394
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, 'scripts', 'train_baby.py')
BASE = ['--creature-name', 'bittle', '--neural-cpg', '--hardware-sensors', '--fresh',
        '--snn-substeps', '1', '--log-every', '50']
FLAT = BASE + ['--scene', 'flat', '--steps', '260']
WALL = BASE + ['--scene', 'walk to the wall', '--steps', '640']


def child(case, args):
    """Runs in the child process: break one part, then start the trainer."""
    sys.path[:0] = [ROOT, os.path.join(ROOT, 'scripts')]
    import train_baby
    from src.behavior.drive_motor_bridge import DriveMotorBridge
    from src.body.mujoco_world import MuJoCoWorld
    from src.brain.creature_store import TrainingRecorder
    from src.brain.synaptogenesis import Synaptogenesis

    def fail(*a, **k):
        raise RuntimeError('broken on purpose')

    stats = []
    write_stats = TrainingRecorder.record_training_stats
    TrainingRecorder.record_training_stats = lambda self, data: (stats.append(
        data.get('flog_creature_errors', 0)), write_stats(self, data))[1]

    if case == 'drives':
        DriveMotorBridge.__init__ = fail
    elif case == 'body_frame':
        write_frame, calls = TrainingRecorder.record_creature, [0]

        def late_failure(self, *a, **k):
            calls[0] += 1
            return fail() if calls[0] > 15 else write_frame(self, *a, **k)     # after step 100
        TrainingRecorder.record_creature = late_failure
    if case.startswith('wall'):
        MuJoCoWorld._read_rangefinder = lambda self, max_range=4.0: 0.05       # wall in front
        consolidate, seen = Synaptogenesis.consolidate, []

        def watched(self):
            # CognitiveBrain.process calls it too; only the trainer's own call is meant here
            if os.path.basename(sys._getframe(1).f_code.co_filename) == 'train_baby.py':
                seen.append(1)
                if case == 'wall_broken':
                    fail()
            return consolidate(self)
        Synaptogenesis.consolidate = watched
    sys.argv = ['train_baby.py'] + args
    train_baby.main()
    result = {'errors': stats}
    if case == 'wall':
        result['from_trainer'] = len(seen)
    print('RESULT ' + json.dumps(result))


def run(case, args):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(ROOT, 'creatures', 'bittle')
        dst = os.path.join(d, 'creatures', 'bittle')
        os.makedirs(dst)
        for name in os.listdir(src):
            p = os.path.join(src, name)
            if name in ('assets', 'meshes', 'meshes_obj'):
                shutil.copytree(p, os.path.join(dst, name))
            elif os.path.isfile(p) and name.endswith(('.xml', '.json')) and not name.startswith('_'):
                shutil.copy2(p, dst)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        r = subprocess.run([sys.executable, os.path.abspath(__file__), '--child', case] + args, cwd=d, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
    result = [json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
    return r.returncode, r.stdout, (result or [None])[0]


def test_fault_drive_loop_ends_the_run():
    code, out, _ = run('drives', FLAT)
    assert 'broken on purpose' in out, out[-400:]
    assert code != 0, 'the run went on without drives'


def test_normal_no_drives_is_still_possible():
    code, out, _ = run('drives', FLAT + ['--no-drives'])
    assert code == 0, out[-400:]
    assert 'Drive Loop: DISABLED' in out


def test_fault_body_frame_is_counted_after_step_100():
    code, out, result = run('body_frame', FLAT)
    assert code == 0, out[-400:]
    assert out.count('FLOG creature frame failed') == 1, 'the error was not reported once'
    assert result['errors'][-1] > 1, result


def test_normal_run_has_no_error_field():
    code, out, result = run('normal', FLAT)
    assert code == 0, out[-400:]
    assert len(result['errors']) > 2 and not any(result['errors']), result


def test_fault_consolidation_after_wall_hit():
    code, out, _ = run('wall_broken', WALL + ['--no-drives'])
    assert 'WALL HIT' in out, out[-400:]
    assert code != 0 and 'broken on purpose' in out, 'the error was swallowed'


def test_normal_consolidation_after_wall_hit():
    code, out, result = run('wall', WALL)
    assert code == 0, out[-400:]
    assert 'WALL HIT' in out
    assert result['from_trainer'] >= 1, result


def test_fault_no_dream_step_and_no_guarded_consolidation():
    """Covers the ball episode too, which a short run does not reach."""
    with open(TRAINER, encoding='utf-8') as f:
        tree = ast.parse(f.read())

    def calls(node, name):
        return [n.lineno for n in ast.walk(node)
                if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == name]

    assert not calls(tree, 'dream_step'), f'dream_step called in lines {calls(tree, "dream_step")}'
    assert len(calls(tree, 'consolidate')) == 2
    guarded = [line for t in ast.walk(tree) if isinstance(t, ast.Try) for line in calls(t, 'consolidate')]
    assert not guarded, f'consolidate() inside a try in lines {guarded}'


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_')]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
        except Exception as e:
            failed += 1
            print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'{len(tests) - failed} of {len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(main())
