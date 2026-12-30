"""The notices for the work of others are all there (Logbook #490).

    py -3.11 tests/test_licences.py        (also works with pytest)
"""

__version__ = "1.0"
__logbook__ = 490
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BITTLE = 'creatures/bittle/'
OPENCAT = ('src/body/opencat_balance.py', 'src/body/opencat_controller.py', 'src/body/opencat_data.py', 'src/brain/opencat_gait.py')


def read(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return ' '.join(f.read().split())


def test_the_mit_texts_are_complete():
    for path, owner in ((BITTLE + 'LICENSE_OPENCAT.txt', '2021 Rongzhong Li'), (BITTLE + 'LICENSE_BITTLE_URDF.txt', '2018 Toshinori Kitamura')):
        text = read(path)
        for part in ('MIT License', f'Copyright (c) {owner}', 'Permission is hereby granted, free of charge',
                     'The above copyright notice and this permission notice shall be included in all copies',
                     'THE SOFTWARE IS PROVIDED "AS IS"'):
            assert part in text, (path, part)


def test_every_file_with_opencat_parts_names_its_owner():
    listed = read(BITTLE + 'LICENSE_OPENCAT.txt')
    found = [f'{d}/{f}' for d in ('src/body', 'src/brain') for f in sorted(os.listdir(os.path.join(ROOT, d))) if 'opencat' in f and f.endswith('.py')]
    assert found == list(OPENCAT), found
    for path in found:
        text = read(path)
        assert path in listed, path
        assert 'Copyright (c) 2021 Rongzhong Li' in text and 'LICENSE_OPENCAT.txt' in text, path


def test_the_model_names_its_sources_and_the_number_of_meshes():
    text = read(BITTLE + 'LICENSE_BITTLE.txt')
    for source in ('PetoiCamp/ros_opencat', 'gravesreid/mujoco_mpc_bittle', 'PetoiCamp/OpenCatEsp32'):
        assert f'https://github.com/{source}' in text, source
    meshes = [f for f in os.listdir(os.path.join(ROOT, BITTLE, 'meshes_obj')) if f.endswith('.obj')]
    assert int(re.search(r'All (\d+) meshes', text)[1]) == len(meshes), len(meshes)
    assert 'LICENSE_BITTLE.txt' in read(BITTLE + 'bittle.xml')


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_')]
    for n, f in tests:
        f()
        print('ok', n)
    print(f'{len(tests)} of {len(tests)} passed')
