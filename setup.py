from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'drone_tracker'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Drone Tracker',
    maintainer_email='drone-tracker@example.com',
    description='Drone object detection and tracking pipeline using YOLO and ROS2',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detection_node = drone_tracker.nodes.detection_node:main',
            'tracking_node = drone_tracker.nodes.tracking_node:main',
            'visualization_node = drone_tracker.nodes.visualization_node:main',
        ],
    },
)
