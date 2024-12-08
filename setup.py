from setuptools import find_packages
from distutils.core import setup

setup(
    name='rl2_legged_gym',
    version='0.4',
    author='Liyun Yan',
    packages=find_packages(),
    author_email='rudinn@ethz.ch',
    description='Isaac Gym environments for Legged Robots',
    install_requires=['isaacgym',
                      'matplotlib',
                      'PrettyTable']
)