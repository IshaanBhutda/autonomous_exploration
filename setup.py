from setuptools import setup
import os
from glob import glob

package_name = 'autonomous_exploration'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
        (os.path.join('share', package_name, 'scenarios'), glob('scenarios/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ishaan',
    maintainer_email='ishaan@example.com',
    description='Autonomous frontier-based exploration for a differential-drive rover.',
    license='MIT',
    entry_points={'console_scripts': [
        'explore = autonomous_exploration.explore_node:main',
        'dynamics = autonomous_exploration.dynamics_node:main',
        'map_cleaner = autonomous_exploration.map_cleaner_node:main',
        'warmup_spin = autonomous_exploration.warmup_spin:main',
    ]},
)
