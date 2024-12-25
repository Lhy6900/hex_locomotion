from setuptools import find_packages
from distutils.core import setup

setup(
    name='rl2_legged_gym',
    version='0.4',
    author='Liyun Yan',
    packages=find_packages(),
    author_email='ylyem9x233@163.com',
    description='Isaac Gym environments for Legged Robots',
    install_requires=['matplotlib',
                      'PrettyTable',
                      "opencv-python"]
)
